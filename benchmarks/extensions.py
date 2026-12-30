"""Evaluate keyword search on a bounded VS Code extension corpus, with optional offline reranking."""
import argparse
import csv
import hashlib
import json
import os
import re
import tempfile
import time
from pathlib import Path

from repomemory.indexer import RepoIndexer
from repomemory.storage import words


TASKS = Path(__file__).with_suffix(".tsv")


def reference(hit):
    return (f"{hit['file_path']}:{hit['start_line']}-{hit['end_line']} "
            f"{hit['symbol_name']}").rstrip()


def read_cases(root):
    with TASKS.open(encoding="utf8") as stream:
        cases = list(csv.DictReader(stream, delimiter="\t"))
    for case in cases:
        case["path"] = "extensions/" + case["path"]
        case["line"] = int(case["line"])
        source = (root / case["path"]).read_text(encoding="utf-8-sig").splitlines()
        declaration = source[case["line"] - 1]
        if not re.search(r"\bclass\s+" + re.escape(case["symbol"]) + r"\b", declaration):
            raise ValueError(f"Unexpected declaration for {case['symbol']}. Check the VS Code revision.")
    return cases


def corpus(root, tmp, cases):
    """Use the normal ignore and size rules within each extension's src directory."""
    files = []
    for folder in sorted({"/".join(t["path"].split("/")[:3]) for t in cases}):
        scanner = RepoIndexer(root / folder, tmp)
        files.extend(f"{folder}/{p}" for p in scanner.walk_repo_files() if p.endswith((".ts", ".tsx")))
    if not {t["path"] for t in cases}.issubset(files):
        raise ValueError("A target is outside the corpus")
    return sorted(files)


def semantic_model():
    os.environ["HF_HUB_OFFLINE"] = "1"
    import torch
    from sentence_transformers import SentenceTransformer
    torch.set_num_threads(min(4, torch.get_num_threads()))
    return SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2",
                               device="cpu", local_files_only=True)


def hybrid_order(model, question, hits):
    """Experiment only. Reorder a fixed pool without persisting embeddings."""
    if not hits:
        return []
    labels = [" ".join(words(h["symbol_name"])) + " in " + " ".join(words(h["file_path"]))
              for h in hits]
    vectors = model.encode([question, *labels], normalize_embeddings=True, show_progress_bar=False)
    similarities = vectors[1:] @ vectors[0]
    # Retain a prior for highly ranked lexical hits.
    order = sorted(range(len(hits)), key=lambda i: 0.7 * similarities[i] + 0.3 / (1 + i * 0.3),
                   reverse=True)
    return [hits[i] for i in order]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("repo", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--holdout", action="store_true", help="Include the ten reserved questions")
    parser.add_argument("--semantic", action="store_true", help="Use the locally cached MiniLM model")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    root = args.repo.resolve()
    cases = read_cases(root)
    meta = {"tasks_sha256": hashlib.sha256(TASKS.read_bytes()).hexdigest()}
    with tempfile.TemporaryDirectory(prefix="repomemory-eval-") as tmp:
        files = corpus(root, tmp, cases)
        tick = time.perf_counter()
        idx = RepoIndexer(root, tmp)
        idx.walk_repo_files = lambda **kwargs: files
        idx.git_commits = lambda: []
        meta["index"] = idx.index_repo()
        meta["index_s"] = time.perf_counter() - tick
        meta["index_bytes"] = (Path(tmp) / "search.sqlite3").stat().st_size
        with idx.store.connect() as db:
            records = db.execute("SELECT source, digest FROM sources ORDER BY source").fetchall()
            meta["corpus_sha256"] = hashlib.sha256(json.dumps(records).encode()).hexdigest()
        rows = []
        for case in cases:
            if case["set"] == "holdout" and not args.holdout:
                continue
            q = case["question"]
            start = time.perf_counter()
            hits = idx.store.search(q, 20, "code", False)
            elapsed = (time.perf_counter() - start) * 1000
            refs = [reference(h) for h in hits]
            row = dict(case, keyword=refs, keyword_ms=elapsed)
            rows.append(row)
        print("Indexed", meta["index"], flush=True)
        def save():
            (args.output / "run.json").write_text(json.dumps(dict(meta=meta, rows=rows), indent=2),
                                                  encoding="utf8")
        save()
        if args.semantic:
            start = time.perf_counter()
            model = semantic_model()
            meta["model_load_s"] = time.perf_counter() - start
            for row in rows:
                start = time.perf_counter()
                hits = idx.store.search(row["question"], 20, "code", False)
                assert [reference(h) for h in hits] == row["keyword"]
                ranked = hybrid_order(model, row["question"], hits)
                row["hybrid_ms"] = (time.perf_counter() - start) * 1000
                row["hybrid"] = [reference(h) for h in ranked]
            save()


if __name__ == "__main__":
    main()
