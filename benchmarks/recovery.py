"""Measure location replies and simulated verification reads on node-gyp 12.2.0."""

import argparse
import asyncio
import hashlib
import json
import re
import sqlite3
import sys
import tempfile
from pathlib import Path


GYP = "gyp/pylib/gyp/"
# Relative path, evidence line, targeted literal, natural-language request.
DEV = [
    ("lib/build.js", 207, "symlink", "Where is the Python symlink created for a build?"),
    ("lib/configure.js", 58, "homedir", "Expand home directory"),
    ("lib/create-config-gypi.js", 131, "boolean", "Where are boolean settings converted to strings?"),
    ("lib/list.js", 14, "current", "Filter current version"),
    ("lib/clean.js", 11, "maxRetries", "Where is the build directory removed recursively?"),
    ("lib/install.js", 206, "mkdtemp", "Where is a temporary directory created for extracting the tarball?"),
    ("lib/find-python.js", 242, "unsupported Python", "Reject unsupported Python versions"),
    ("lib/build.js", 95, "Makefile", "Where is the error for a missing solution file or Makefile raised?"),
    (GYP + "common.py", 60, "rsplit", "Split qualified targets"),
    (GYP + "easy_xml.py", 87, "sorted", "Where are XML attributes sorted before writing?"),
    (GYP + "ninja_syntax.py", 135, "rfind", "Where are long output lines wrapped at unescaped spaces?"),
    (GYP + "input.py", 636, "multiprocessing.Pool", "Create worker pool"),
    (GYP + "common.py", 372, "filecmp", "How are temporary files compared before overwriting the original?"),
    (GYP + "input.py", 2726, "duplicate", "Reject duplicate rules"),
    (GYP + "common.py", 28, "cache", "Cache function results"),
    (GYP + "easy_xml.py", 123, "replace", "Where are Windows line endings added to XML?"),
]
RESERVED = [
    ("lib/configure.js", 292, "no-parallel", "Disable parallel generation"),
    ("lib/find-visualstudio.js", 327, "versionYear", "Where are newer Visual Studio versions sorted first?"),
    ("lib/create-config-gypi.js", 35, "process.config", "Where is the process configuration used as a fallback for invalid headers?"),
    ("lib/build.js", 181, "availableParallelism", "How is the maximum number of parallel jobs determined?"),
    (GYP + "common.py", 120, "os.environ", "Environment variable fallback"),
    (GYP + "ninja_syntax.py", 16, "replace", "Escape path spaces"),
    (GYP + "input.py", 1975, "dependency graph", "Where are cycles in the target dependency graph reported?"),
    (GYP + "common.py", 432, "CC_target", "Where is the target compiler chosen from environment variables?"),
]


def references(reply):
    if reply == "No matching code.":
        return []
    spans = []
    for ref in reply.splitlines():
        match = re.fullmatch(r"(.+?):(\d+)-(\d+)(?: .*)?", ref)
        if not match:
            raise ValueError(f"Unexpected MCP reply {ref!r}")
        path, start, end = match.groups()
        spans.append((path, int(start), int(end)))
    return spans


def score(case, one, three, files, count):
    """Count outputs only. An oracle recognizes a correct range on inspection."""
    target, line, literal, question = case
    contents = files[target]
    if literal.lower() not in contents[line - 1].lower():
        raise ValueError(f"Check source version at {target}:{line}")
    verify = count("\n".join(contents[max(0, line - 11):line + 10]))
    # First ten literal hits in path order, plus one ideal refinement on a miss.
    matches = []
    found = False
    for path in sorted(files):
        for n, text in enumerate(files[path], 1):
            if literal.lower() in text.lower():
                matches.append(f"{path}:{n}:{text}")
                found |= (path, n) == (target, line)
                if len(matches) == 10:
                    break
        if len(matches) == 10:
            break
    text_cost = count("\n".join(matches))
    if not found:
        text_cost += count(f"{target}:{line}:{contents[line - 1]}")

    def workflow(*replies):
        seen = set()
        reply_tokens = wrong = 0
        for reply in replies:
            reply_tokens += count(reply)
            for path, start, end in references(reply):
                if not 1 <= start <= end <= len(files[path]):
                    raise ValueError(f"Invalid range {path}:{start}-{end}")
                if path == target and start <= line <= end:
                    return dict(reply=reply_tokens, wrong=wrong, fallback=0,
                                total=reply_tokens + wrong + verify, hit=True)
                if (path, start, end) not in seen:
                    wrong += count("\n".join(files[path][start - 1:end]))
                    seen.add((path, start, end))
        return dict(reply=reply_tokens, wrong=wrong, fallback=text_cost,
                    total=reply_tokens + wrong + verify + text_cost, hit=False)

    return dict(question=question, one=one, three=three, verify=verify, text=text_cost + verify,
                text_hit=found, single=workflow(one), retry=workflow(one, three), direct=workflow(three))


async def collect(root, server_python, cases, count):
    from mcp import ClientSession, StdioServerParameters
    from mcp.client.stdio import stdio_client

    with tempfile.TemporaryDirectory() as tmp:
        server = StdioServerParameters(command=str(server_python.absolute()), cwd=tmp,
                                       args=["-I", "-m", "repomemory.mcp_server",
                                             "--repo", str(root), "--db", tmp])
        async with stdio_client(server) as streams, ClientSession(*streams) as client:
            await client.initialize()

            async def call(name, **args):
                result = await client.call_tool(name, args)
                if result.isError:
                    raise RuntimeError(result.content)
                return "\n".join(item.text for item in result.content)

            await call("index_repository")
            from contextlib import closing
            with closing(sqlite3.connect((Path(tmp) / "search.sqlite3").as_uri() + "?mode=ro", uri=True)) as db:
                records = list(db.execute("SELECT source, digest FROM sources WHERE source LIKE 'code:file:%' ORDER BY source"))
            files = {}
            for key, digest in records:
                path = key.removeprefix("code:file:")
                source = (root / path).resolve()
                if not source.is_relative_to(root):
                    raise ValueError("Source outside benchmark root")
                body = source.read_text(encoding="utf-8-sig", errors="replace")
                if hashlib.sha256(body.encode()).hexdigest() != digest.split(":")[-1]:
                    raise ValueError(f"Source changed during indexing: {path}")
                files[path] = body.splitlines()
            rows = []
            for case in cases:
                one = await call("ask_repository", question=case[3])
                three = await call("search_code", query=case[3])
                rows.append(score(case, one, three, files, count))
            return records, rows


def main():
    import tiktoken

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("repo", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--server-python", type=Path, default=Path(sys.executable))
    parser.add_argument("--reserved", action="store_true")
    args = parser.parse_args()
    root = args.repo.resolve()
    package = json.loads((root / "package.json").read_text(encoding="utf8"))
    if (package["name"], package["version"]) != ("node-gyp", "12.2.0"):
        parser.error("Use the node-gyp 12.2.0 package.")
    if args.output.exists():
        parser.error("Choose a new output path.")
    cases = RESERVED if args.reserved else DEV
    enc = tiktoken.get_encoding("o200k_base")
    records, rows = asyncio.run(collect(root, args.server_python, cases, lambda s: len(enc.encode_ordinary(s))))
    totals = {k: sum(row[k] for row in rows) for k in ("verify", "text", "text_hit")}
    for mode in ("single", "retry", "direct"):
        totals[mode] = {k: sum(row[mode][k] for row in rows) for k in rows[0][mode]}
    with args.output.open("x", encoding="utf8") as f:
        json.dump(dict(corpus=hashlib.sha256(json.dumps(records).encode()).hexdigest(),
                       tasks=hashlib.sha256(json.dumps(cases).encode()).hexdigest(),
                       files=len(records), totals=totals, rows=rows), f, indent=2)
    print(totals)


if __name__ == "__main__":
    main()
