"""Check implementation locations in npm CLI 11.12.1 without executing JavaScript."""

import argparse
import hashlib
import json
import tempfile
import time
from pathlib import Path

from repomemory.indexer import RepoIndexer


# Target an implementation line, which can be many windows past the declaration.
DEV = [
    ("commands/run", 36, "RunScript.completion", "Where are script descriptions shortened to 30 characters for fish?"),
    ("commands/run", 127, "RunScript.#run", "How are positional arguments kept away from pre and post scripts?"),
    ("commands/doctor", 189, "Doctor.getBinPath", "Where does the doctor check the global bin directory against the system path?"),
    ("commands/view", 165, "View.#getData", "Where are invalid versions ignored before sorting?"),
    ("commands/help-search", 133, "HelpSearch.searchFiles", "How are search results sorted by total hits and matching lines?"),
    ("commands/ls", 257, "getProblems", "Where are missing invalid and extraneous packages reported together?"),
    ("commands/pack", 70, "Pack.exec", "Where are slashes replaced in the printed tarball filename?"),
    ("utils/validate-lockfile", 17, "validateLockfile", "Where is a missing entry in the lock file reported?"),
    ("utils/timers", 61, "Timers.#writeFile", "What saves unfinished timers with relative start and end times?"),
    ("utils/log-file", 221, "LogFiles.#cleanLogs", "How many old log files get deleted when the maximum is exceeded?"),
    ("utils/display", 94, "getArrayOrObject", "Where are objects with numbered keys merged into an array?"),
    ("utils/get-workspaces", 33, "getWorkspaces", "How are relative path filters matched against workspaces?"),
]

RESERVED = [
    ("commands/doctor", 178, "Doctor.getLatestNodejsVersion", "Where is the recommended version chosen between current and LTS releases?"),
    ("commands/repo", 50, "unknownHostedUrl", "Where is the git suffix removed from a repository pathname?"),
    ("commands/outdated", 163, "Outdated.#getOutdatedInfo", "How are optional peer and dev dependencies classified?"),
    ("commands/ci", 93, "CI.exec", "Where are installed modules removed after validating the lockfile?"),
    ("utils/did-you-mean", 30, "didYouMean", "Where are command suggestions limited to the three best matches?"),
    ("utils/format-bytes", 17, "formatBytes", "Where are bytes divided by 1000 for display in kB?"),
]


def evaluate(store, case):
    module, line, name, question = case
    path = module + ".js"
    start = time.perf_counter()
    first = store.search(question, 1, "code", False)
    ms = 1000 * (time.perf_counter() - start)
    three = store.search(question, 3, "code", False)
    hits = store.search(question, 20, "code", False)

    def correct(hit):
        return (hit["file_path"] == path and hit["symbol_name"] == name
                and hit["start_line"] <= line <= hit["end_line"])

    return dict(target=name, question=question, ms=ms, first=any(map(correct, first)),
                top3=any(map(correct, three)), consistent=first == hits[:1] and three == hits[:3],
                best=first[0]["symbol_name"] if first else None,
                rank=next((i for i, hit in enumerate(hits, 1) if correct(hit)), 0))


def digest(values):
    return hashlib.sha256(json.dumps(values).encode()).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("npm", type=Path, help="npm package directory containing lib/ and package.json")
    parser.add_argument("output", type=Path)
    parser.add_argument("--reserved", action="store_true")
    args = parser.parse_args()
    package = json.loads((args.npm / "package.json").read_text(encoding="utf8"))
    if (package["name"], package["version"]) != ("npm", "11.12.1"):
        parser.error("Use npm 11.12.1 for these source locations.")
    cases = RESERVED if args.reserved else DEV
    with tempfile.TemporaryDirectory() as tmp:
        index = RepoIndexer(args.npm / "lib", tmp)
        stats = index.index_repo()
        with index.store.connect() as db:
            sources = [key[10:] for key, in db.execute(
                "SELECT source FROM sources WHERE source LIKE 'code:file:%' ORDER BY source")]
            corpus = digest([(p, hashlib.sha256(index.read_file(p).encode()).hexdigest()) for p in sources])
            for module, line, name, _ in cases:
                chunks = [json.loads(r[0]) for r in db.execute(
                    "SELECT metadata FROM chunks WHERE source=?", ("code:file:" + module + ".js",))]
                if not any(d[0] == name for c in chunks for d in c.get("declarations", ())):
                    raise ValueError(f"Missing declaration {name}")
                if not any(c["start_line"] <= line <= c["end_line"] for c in chunks):
                    raise ValueError(f"Missing line {module}:{line}")
        rows = [evaluate(index.store, case) for case in cases]
    counts = {key: sum(r[key] for r in rows) for key in ("first", "top3", "consistent")}
    with args.output.open("x", encoding="utf8") as out:
        json.dump(dict(corpus=corpus, tasks=digest(cases), index=stats, rows=rows, counts=counts), out, indent=2)
    print(counts)


if __name__ == "__main__":
    main()
