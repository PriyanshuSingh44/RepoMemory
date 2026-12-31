"""Profile fresh keyword indexes without touching the project's existing cache."""

import argparse
import ctypes
import hashlib
import json
import os
import tempfile
import time
from collections import defaultdict
from pathlib import Path

from repomemory.indexer import RepoIndexer


def awake_seconds():
    """Windows unbiased interrupt time excludes sleep and hibernation."""
    if os.name != "nt":
        return None
    ticks = ctypes.c_uint64()
    if not ctypes.windll.kernel32.QueryUnbiasedInterruptTime(ctypes.byref(ticks)):
        return None
    return ticks.value / 10_000_000


def elapsed(start, end):
    wall, cpu = end[0] - start[0], end[1] - start[1]
    awake = suspended = None
    if start[2] is not None and end[2] is not None:
        # Ignore sub-tick noise when comparing the two clock sources.
        gap = wall - (end[2] - start[2])
        suspended = gap if gap > 0.05 else 0.0
        awake = wall - suspended
    return dict(elapsed_s=wall, cpu_s=cpu, awake_s=awake, suspended_s=suspended)


def snapshot():
    return time.perf_counter(), time.process_time(), awake_seconds()


class ProfiledIndexer(RepoIndexer):
    def __init__(self, root, cache, sample, workers):
        super().__init__(root, cache, workers=workers)
        self.sample = sample
        self.stages = defaultdict(float)
        self.available = 0
        self.prepared_files = 0
        self.store.rows = self.measured("normalize", self.store.rows)
        self.store.insert = self.measured("write", self.store.insert)
        self.entries = self.measured("parse", self.entries)
        self.git_commits = self.measured("git", self.git_commits)

    def measured(self, label, func):
        def wrapper(*args, **kwargs):
            start = time.perf_counter()
            result = func(*args, **kwargs)
            self.stages[label] += time.perf_counter() - start
            return result
        return wrapper

    def walk_repo_files(self, **kwargs):
        files = self.measured("walk", super().walk_repo_files)(**kwargs)
        self.available = len(files)
        if 0 < self.sample < len(files):
            return [files[i * len(files) // self.sample] for i in range(self.sample)]
        return files

    def _read_sources(self, keys, sources, *, refresh=False):
        # Measure consumer wait, not the sum of overlapping worker times.
        iterator = super()._read_sources(keys, sources, refresh=refresh)
        while True:
            start = time.perf_counter()
            item = next(iterator, None)
            self.stages["read_wait"] += time.perf_counter() - start
            if item is None:
                return
            yield item

    def _prepared_sources(self, keys, sources):
        iterator = super()._prepared_sources(keys, sources)
        while True:
            reads = self.stages["read_wait"]
            start = time.perf_counter()
            item = next(iterator, None)
            waiting = time.perf_counter() - start
            self.stages["prepare_wait"] += waiting - (self.stages["read_wait"] - reads)
            if item is None:
                return
            if item[2] is not None:
                self.prepared_files += 1
            yield item


def profile(root, sample=0, workers=None):
    with tempfile.TemporaryDirectory(prefix="repomemory-timing-") as directory:
        index = ProfiledIndexer(root, directory, sample, workers)
        start = snapshot()
        stats = index.index_repo()
        times = elapsed(start, snapshot())
        index.stages["other"] = times["elapsed_s"] - sum(index.stages.values())
        # Check identical inputs across repeats without reporting paths or code.
        digest = hashlib.sha256()
        records = hashlib.sha256()
        with index.store.connect() as db:
            for row in db.execute("SELECT source, digest FROM sources ORDER BY source"):
                digest.update(json.dumps(row).encode())
            # Include row order, normalized FTS columns, metadata and source text.
            # Streaming keeps the check outside the timed build and bounds memory.
            for row in db.execute("SELECT rowid, * FROM chunks ORDER BY rowid"):
                records.update(json.dumps(row).encode())
        return dict(**times, stages_s=dict(index.stages), available=index.available,
                    indexed=stats, corpus=digest.hexdigest(),
                    records=records.hexdigest(), workers=index.workers,
                    parallel_files=index.prepared_files,
                    index_bytes=(Path(directory) / "search.sqlite3").stat().st_size)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("repo", type=Path)
    parser.add_argument("--sample", type=int, default=0, help="Evenly spaced files, 0 for all")
    parser.add_argument("--runs", type=int, default=1)
    parser.add_argument("--workers", type=int, choices=range(1, 5), help="1 disables process workers")
    parser.add_argument("--output", type=Path, required=True, help="New JSON lines file")
    args = parser.parse_args()
    if args.runs < 1 or args.sample < 0 or not args.repo.is_dir():
        parser.error("Provide an existing directory, positive run count and nonnegative sample size.")
    with args.output.open("x", encoding="utf8") as stream:
        first = None
        for i in range(args.runs):
            result = profile(args.repo, args.sample, args.workers)
            json.dump(result, stream)
            stream.write("\n")
            stream.flush()
            print(f"Run {i+1}", result, flush=True)
            hashes = result["corpus"], result["records"]
            if first is None:
                first = hashes
            elif first != hashes:
                raise SystemExit("Inputs or index records changed. Do not compare these runs.")


if __name__ == "__main__":
    main()
