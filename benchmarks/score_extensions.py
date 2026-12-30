"""Score run.json with o200k_base. Only read paths inside the supplied VS Code root."""
import argparse
import csv
import json
import re
from functools import lru_cache
from pathlib import Path
from statistics import median

import tiktoken


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("repo", type=Path)
    parser.add_argument("run", type=Path)
    args = parser.parse_args()
    root = args.repo.resolve()
    data = json.loads((args.run / "run.json").read_text(encoding="utf8"))
    enc = tiktoken.get_encoding("o200k_base")

    def count(text):
        return len(enc.encode_ordinary(text))

    @lru_cache(None)
    def lines(path):
        source = (root / path).resolve()
        if not source.is_relative_to(root):
            raise ValueError(path)
        return source.read_text(encoding="utf-8-sig").splitlines()

    def parse(ref):
        path, a, b = re.fullmatch(r"(.+):(\d+)-(\d+)(?: .*)?", ref).groups()
        return path, int(a), int(b)

    def tokens(path, a, b):
        return count("\n".join(lines(path)[a - 1:b]))

    scores = []
    print("Set, method, N, top 1/3/20, median ms, reply tokens, wrong reads, total tokens")
    for group in ("dev", "holdout"):
        for method in ("keyword", "hybrid"):
            rows = []
            for case in data["rows"]:
                if case["set"] != group or method not in case:
                    continue
                path, n = case["path"], case["line"]
                refs = case[method]
                spans = [parse(ref) for ref in refs]
                rank = next((i for i, (p, a, b) in enumerate(spans, 1) if p == path and a <= n <= b), 0)
                label = int(rank == 1 and refs[0].endswith(" " + case["symbol"]))
                reply = count(refs[0] if refs else "No matching code.")
                wasted = tokens(*spans[0]) if spans and rank != 1 else 0
                recovery = count(f"{path}:{n}:{lines(path)[n-1]}") if rank != 1 else 0
                start = 1 + (n - 1) // 40 * 40
                # Identical final evidence across rankers even in overlapping windows.
                correct = tokens(path, start, start + 49)
                rows.append(dict(group=group, method=method, target=case["symbol"], rank=rank, exact_label=label,
                                 query_ms=round(case[method + "_ms"], 2), reply=reply, wrong=wasted,
                                 recovery=recovery, correct=correct, total=reply+wasted+recovery+correct))
            if rows:
                scores.extend(rows)
                print(group, method, len(rows), [sum(0 < r["rank"] <= k for r in rows) for k in (1,3,20)],
                      round(median(r["query_ms"] for r in rows), 1),
                      *(sum(r[key] for r in rows) for key in ("reply", "wrong", "total")))
    with (args.run / "scores.csv").open("w", newline="", encoding="utf8") as stream:
        writer = csv.DictWriter(stream, fieldnames=scores[0].keys())
        writer.writeheader()
        writer.writerows(scores)


if __name__ == "__main__":
    main()
