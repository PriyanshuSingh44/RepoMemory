"""Check natural-language retrieval against the installed Requests 2.34.2 sources."""

import argparse
import hashlib
import json
import tempfile
import time
from importlib.metadata import distribution
from pathlib import Path
from unittest.mock import patch

from repomemory import storage
from repomemory.indexer import RepoIndexer


# Each target is the line that demonstrates the behavior, even in a long method.
DEV = [
    ("sessions", 389, "SessionRedirectMixin.rebuild_method", "Why does a POST turn into a GET after a 301 redirect?"),
    ("models", 246, "RequestEncodingMixin._encode_files", "Where are filenames added to multipart uploads?"),
    ("sessions", 894, "Session.mount", "How are adapters sorted by prefix length?"),
    ("utils", 589, "get_encoding_from_headers", "Where is UTF-8 assumed for JSON without a charset?"),
    ("models", 1158, "Response.raise_for_status", "Where is the client error message built for a 404?"),
    ("models", 1016, "Response.iter_lines", "How do streamed lines get split on a custom delimiter?"),
    ("adapters", 684, "HTTPAdapter.send", "Where is a timeout tuple split into connect and read values?"),
    ("cookies", 444, "RequestsCookieJar._find_no_duplicates", "Where is a conflict raised if two cookies have the same name?"),
    ("sessions", 788, "Session.send", "Where is elapsed time recorded for a request?"),
    ("models", 937, "Response.iter_content", "Where are raw response chunks decoded during streaming?"),
    ("utils", 335, "atomic_open", "Where does a temporary file replace the original filename?"),
    ("sessions", 217, "SessionRedirectMixin.resolve_redirects", "What stops a request after too many redirects?"),
    ("adapters", 561, "HTTPAdapter.close", "Where are connection pools cleared on shutdown?"),
    ("models", 269, "RequestHooksMixin.register_hook", "How are non-callable hooks filtered out?"),
    ("utils", 319, "extract_zipped_paths", "Where is a member of a zip archive copied to disk?"),
    ("sessions", 101, "merge_setting", "Where are keys set to None removed from merged settings?"),
]

RESERVED = [
    ("models", 1180, "Response.close", "How does closing a response release its connection?"),
    ("utils", 1149, "rewind_body", "Where is the original file position restored before resending a request body?"),
    ("cookies", 182, "remove_cookie_by_name", "How can one cookie be cleared for a specific domain and path?"),
    ("sessions", 877, "Session.get_adapter", "Where does URL prefix matching ignore case when choosing an adapter?"),
    ("models", 277, "RequestHooksMixin.deregister_hook", "Where is a callback removed from the list of hooks for an event?"),
    ("utils", 608, "stream_decode_response_unicode", "Where is the incremental decoder flushed after the last chunk?"),
    ("adapters", 594, "HTTPAdapter.request_url", "When does the proxy receive the complete URL instead of just the path?"),
    ("models", 1037, "Response.content", "Where is an error raised if the response body was already consumed?"),
]


def evaluate(store, task):
    module, line, symbol, question = task

    def hit(row):
        return (row["file_path"] == module + ".py" and row["symbol_name"] == symbol
                and row["start_line"] <= line <= row["end_line"])

    candidate = storage.candidate
    seen = []

    def trace(meta, *args, **kwargs):
        seen.append(hit(meta))
        return candidate(meta, *args, **kwargs)

    with patch.object(storage, "candidate", trace):
        one = store.search(question, 1, "code", False)
    three = store.search(question, 3, "code", False)
    start = time.perf_counter()
    results = store.search(question, 20, "code", False)
    ms = (time.perf_counter() - start) * 1000
    rank = next((i for i, row in enumerate(results, 1) if hit(row)), 0)
    return dict(question=question, target=symbol, candidate=any(seen), count=len(seen),
                first=bool(one and hit(one[0])), top3=any(map(hit, three)), rank=rank,
                consistent=one == results[:1] and three == results[:3], ms=ms,
                names=[row["symbol_name"] for row in results])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--reserved", action="store_true")
    args = parser.parse_args()
    package = distribution("requests")
    if package.version != "2.34.2":
        parser.error("Use requests==2.34.2 for these source locations.")
    cases = RESERVED if args.reserved else DEV
    with tempfile.TemporaryDirectory() as tmp:
        idx = RepoIndexer(package.locate_file("requests"), tmp)
        stats = idx.index_repo()
        with idx.store.connect() as db:
            sources = list(db.execute("SELECT source, digest FROM sources ORDER BY source"))
            targets = [json.loads(r[0]) for r in db.execute("SELECT metadata FROM chunks WHERE kind='code'")]
        for module, line, symbol, _ in cases:
            if not any(t["file_path"] == module + ".py" and t["symbol_name"] == symbol
                       and t["start_line"] <= line <= t["end_line"] for t in targets):
                raise ValueError(f"Missing target {module}:{line} {symbol}")
        rows = [evaluate(idx.store, task) for task in cases]
    counts = {k: sum(r[k] for r in rows) for k in ("candidate", "first", "top3", "consistent")}
    def digest(items):
        return hashlib.sha256(json.dumps(items).encode()).hexdigest()
    with args.output.open("x", encoding="utf8") as out:
        json.dump(dict(corpus=digest(sources), tasks=digest(cases), index=stats,
                       counts=counts, rows=rows), out, indent=2)
    print(counts)


if __name__ == "__main__":
    main()
