"""Walk a project, extract locations and refresh a persistent search index."""

import argparse
import ast
import hashlib
import multiprocessing
import os
import stat
import subprocess
from collections import deque
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from concurrent.futures.process import BrokenProcessPool
from contextlib import ExitStack
from pathlib import Path
from typing import Any, Dict, List

from pathspec import GitIgnoreSpec

from .storage import IndexStore, SemanticStore
from . import symbols

DEFAULT_IGNORE_DIRS = {
    ".git", "node_modules", "venv", ".venv", "__pycache__", "build", "dist",
    ".idea", ".vscode", ".mypy_cache", ".pytest_cache", ".eggs", "site-packages",
    "env", ".repomemory_db", ".chroma"
}

DEFAULT_IGNORE_EXTS = {
    ".exe", ".dll", ".so", ".dylib", ".bin", ".pyc", ".pyd", ".obj", ".o",
    ".a", ".lib", ".iso", ".tar", ".gz", ".zip", ".7z", ".rar", ".png",
    ".jpg", ".jpeg", ".gif", ".svg", ".ico", ".webp", ".bmp", ".mp4",
    ".mp3", ".wav", ".pdf", ".docx", ".xlsx", ".parquet", ".db", ".sqlite",
    ".sqlite3", ".csv", ".json", ".pem", ".key", ".p12", ".pfx"
}

DEFAULT_IGNORE_FILES = {
    "uv.lock", "package-lock.json", "poetry.lock", "yarn.lock", "Cargo.lock",
    "Pipfile.lock", "pnpm-lock.yaml", "repomemory_manifest.json", "results.csv", "id_rsa", "id_ed25519"
}


def is_binary_file(file_path: str) -> bool:
    """Check if file is binary by looking for null bytes in initial chunk."""
    try:
        with open(file_path, "rb") as f:
            chunk = f.read(1024)
            return b"\x00" in chunk
    except OSError:
        return True


def compute_sha256(text: str) -> str:
    """Compute SHA-256 hash of text."""
    return hashlib.sha256(text.encode("utf-8", errors="ignore")).hexdigest()


def chunk_python_ast(content: str, rel_path: str) -> List[Dict[str, Any]]:
    """
    Chunk Python code by top-level functions and classes using ast.
    Falls back to line windowing if parsing fails.
    """
    lines = content.splitlines()
    if not lines:
        return []

    try:
        tree = ast.parse(content)
    except (SyntaxError, ValueError, RecursionError):
        return chunk_by_line_window(content, rel_path)

    chunks = []

    def add_range(start, end, kind="lines", name=""):
        if start > end:
            return
        block = "\n".join(lines[start - 1:end])
        for chunk in chunk_by_line_window(block, rel_path):
            chunk["start_line"] += start - 1
            chunk["end_line"] += start - 1
            chunk.update(chunk_type=kind, symbol_name=name)
            chunks.append(chunk)

    def start_of(node):
        return node.decorator_list[0].lineno if node.decorator_list else node.lineno

    # Retain module statements between definitions and after the last one.
    cursor = 1
    functions = (ast.FunctionDef, ast.AsyncFunctionDef)
    for node in tree.body:
        if not isinstance(node, (*functions, ast.ClassDef)):
            continue
        start = start_of(node)
        add_range(cursor, start - 1)
        if isinstance(node, ast.ClassDef):
            for method in node.body:
                if isinstance(method, functions):
                    add_range(start, start_of(method) - 1, "class", node.name)
                    add_range(start_of(method), method.end_lineno, "method", f"{node.name}.{method.name}")
                    start = method.end_lineno + 1
            add_range(start, node.end_lineno, "class", node.name)
        else:
            add_range(start, node.end_lineno, "function", node.name)
        cursor = node.end_lineno + 1
    add_range(cursor, len(lines))
    return chunks


def chunk_by_line_window(
    content: str, rel_path: str, window_size: int = 50, overlap: int = 10
) -> List[Dict[str, Any]]:
    """Fixed-size line window chunking with overlap for non-Python or fallback files."""
    lines = content.splitlines()
    if not lines:
        return []

    chunks = []
    step = max(1, window_size - overlap)
    total_lines = len(lines)

    for i in range(0, total_lines, step):
        start_line = i + 1
        end_line = min(total_lines, i + window_size)
        window_lines = lines[i:end_line]
        chunk_text = "\n".join(window_lines).strip()
        if chunk_text:
            chunks.append({
                "text": chunk_text,
                "file_path": rel_path,
                "start_line": start_line,
                "end_line": end_line,
                "chunk_type": "lines",
                "symbol_name": ""
            })
        if end_line >= total_lines:
            break

    return chunks


def chunk_markdown(content: str, rel_path: str) -> List[Dict[str, Any]]:
    """Split Markdown at headings outside fenced code blocks."""
    lines = content.splitlines()
    if not lines:
        return []

    chunks = []
    current_lines = []
    current_heading = "Overview"
    start_line = 1
    fence = None

    for idx, line in enumerate(lines, start=1):
        marker = line.lstrip()[:3]
        if marker in {"```", "~~~"}:
            if fence is None:
                fence = marker
            elif marker == fence:
                fence = None
        if fence is None and line.startswith("#") and line.lstrip("#").startswith((" ", "\t")):
            if current_lines:
                chunk_text = "\n".join(current_lines).strip()
                if chunk_text:
                    chunks.append({
                        "text": chunk_text,
                        "file_path": rel_path,
                        "start_line": start_line,
                        "end_line": idx - 1,
                        "chunk_type": "decision_note",
                        "symbol_name": current_heading
                    })
                current_lines = []
            current_heading = line.strip("# ").strip()
            start_line = idx
        current_lines.append(line)

    if current_lines:
        chunk_text = "\n".join(current_lines).strip()
        if chunk_text:
            chunks.append({
                "text": chunk_text,
                "file_path": rel_path,
                "start_line": start_line,
                "end_line": len(lines),
                "chunk_type": "decision_note",
                "symbol_name": current_heading
            })

    return chunks


DOCUMENTS = {"decisions.md", "notes.md", "architecture.md", "readme.md"}
MAX_BYTES = 500 * 1024
PARALLEL_MIN_FILES = 512


def _code_rows(source, path, content):
    """Workers receive only checked text. The parent retains all file and DB access."""
    return IndexStore.rows(source, "code", RepoIndexer.entries(path, content))


def linked(path):
    """Check symlinks and Windows junctions with a single metadata lookup."""
    try:
        info = path.lstat()
    except FileNotFoundError:
        return False
    return stat.S_ISLNK(info.st_mode) or (
        os.name == "nt" and getattr(info, "st_reparse_tag", 0) == stat.IO_REPARSE_TAG_MOUNT_POINT
    )


def ignore_spec(path):
    if not linked(path) and path.is_file():
        return GitIgnoreSpec.from_lines(path.read_text(encoding="utf-8-sig", errors="replace").splitlines())
    return GitIgnoreSpec.from_lines([])


class RepoIndexer:
    """Index one trusted directory into a dedicated, disposable local cache."""

    def __init__(self, repo_path=".", db_path=None, model_name="all-MiniLM-L6-v2", *,
                 backend="keyword", workers=1):
        # Only guarded CLI entry points opt in to spawning by default.
        if workers is None:
            workers = min(3, max(1, (getattr(os, "process_cpu_count", os.cpu_count)() or 1) - 1))
        if workers not in range(1, 5):
            raise ValueError("Choose between 1 and 4 workers.")
        self.workers = workers
        root = Path(repo_path).resolve()
        if not root.is_dir():
            raise NotADirectoryError(f"Repository directory does not exist: {root}")
        db = Path(db_path) if db_path else root / ".repomemory_db"
        if linked(db) or db.resolve() == root:
            raise ValueError("Choose a separate, unlinked index directory.")
        self.repo_path = str(root)
        self.db_path = str(db.resolve())
        self.backend = backend
        if backend == "keyword":
            self.store = IndexStore(self.db_path, self.repo_path)
        elif backend == "semantic":
            self.store = SemanticStore(self.db_path, self.repo_path, model_name)
        else:
            raise ValueError(f"Unknown backend: {backend}")
        self.ready = False

    def walk_repo_files(self, *, check_binary=True) -> List[str]:
        """Apply nested Git ignore rules and root .repomemoryignore exclusions."""
        root = Path(self.repo_path)
        exclusions = ignore_spec(root / ".repomemoryignore")
        files = []

        def visit(folder, rules):
            local = folder / ".gitignore"
            if local.is_file():
                rules = [*rules, (folder, ignore_spec(local))]
            # DirEntry reuses directory metadata on Windows. Close the handle
            # before descending so deep trees don't exhaust open descriptors.
            with os.scandir(folder) as scan:
                children = list(scan)
            for child in children:
                if child.name.startswith(".") or child.is_symlink():
                    continue
                path = folder / child.name
                if path == Path(self.db_path):
                    continue
                info = child.stat(follow_symlinks=False)
                if os.name == "nt" and info.st_reparse_tag == stat.IO_REPARSE_TAG_MOUNT_POINT:
                    continue
                is_dir = stat.S_ISDIR(info.st_mode)
                suffix = "/" if is_dir else ""
                relative = path.relative_to(root).as_posix()
                if exclusions.match_file(relative + suffix):
                    continue
                for base, spec in reversed(rules):
                    match = spec.check_file(path.relative_to(base).as_posix() + suffix).include
                    if match is not None:
                        break
                else:
                    match = False
                if match:
                    continue
                if is_dir:
                    if path.name not in DEFAULT_IGNORE_DIRS:
                        visit(path, rules)
                    continue
                if path.name in DEFAULT_IGNORE_FILES or path.suffix.lower() in DEFAULT_IGNORE_EXTS:
                    continue
                if path.suffix.lower() in {".md", ".txt"} and relative.lower() not in DOCUMENTS:
                    continue
                if (stat.S_ISREG(info.st_mode) and info.st_size <= MAX_BYTES
                        and (not check_binary or not is_binary_file(path))):
                    files.append(relative)

        visit(root, [])
        return sorted(files)

    def git_commits(self, max_count=100):
        """Read recent history without sharing the MCP client's stdin."""
        if not os.path.exists(os.path.join(self.repo_path, ".git")):
            return []
        try:
            result = subprocess.run(
                ["git", "-C", self.repo_path, "log", f"-n{max_count}", "-z",
                 "--format=%H%x00%an%x00%aI%x00%s%x00%b"],
                stdin=subprocess.DEVNULL, timeout=30, capture_output=True,
                text=True, check=True, encoding="utf-8", errors="replace",
            )
        except (OSError, subprocess.SubprocessError):
            return []
        fields = result.stdout.split("\0")
        entries = []
        for i in range(0, len(fields) - 4, 5):
            sha, author, date, subject, body = fields[i:i + 5]
            meta = dict(source_type="commit", commit_hash=sha, author=author, date=date, subject=subject)
            text = f"Commit {sha[:12]}: {subject}\nAuthor: {author}\nDate: {date}\n\n{body}".strip()
            entries.append((meta, text))
        return entries

    @staticmethod
    def entries(path, content, *, declarations=True):
        if path.lower() in DOCUMENTS:
            return [
                (dict(source_type="doc", file_name=path, title=c["symbol_name"],
                      start_line=c["start_line"], end_line=c["end_line"]), c["text"])
                for c in chunk_markdown(content, path)
            ]
        chunker = chunk_python_ast if path.lower().endswith(".py") else chunk_by_line_window
        chunks = chunker(content, path)
        if declarations and path.lower().endswith(symbols.SUFFIXES):
            symbols.annotate(chunks, content, path)
        entries = []
        for chunk in chunks:
            body = chunk.pop("text")
            entries.append((chunk, body))
        return entries

    def index_repo(self, force=False) -> Dict[str, int]:
        """Incremental re-indexing tracks file changes by digest and skips unchanged files."""
        self.ready = False
        # Sniff binary data during the full read instead of opening every file twice.
        files = self.walk_repo_files(check_binary=False)
        commits = self.git_commits()
        pending = self.store.folder / "semantic.pending"
        stats = dict(files_scanned=len(files), files_indexed=0, files_skipped=0,
                     chunks_added=0, notes_indexed=0, commits_indexed=0)
        with self.store.connect() as db:
            old = dict(db.execute("SELECT source, digest FROM sources"))
            sources = {}
            for path in files:
                kind = "knowledge" if path.lower() in DOCUMENTS else "code"
                source = f"{kind}:file:{path}"
                sources[source] = (path, None)
            for meta, body in commits:
                sources["knowledge:git:" + meta["commit_hash"]] = (None, (meta, body))

            # Group invalidations for one database scan without retaining all file bodies.
            existing = [] if force else [s for s in sources if s in old]
            unchanged = set()
            for source, content in self._read_sources(existing, sources, refresh=True):
                path = sources[source][0]
                if content is None or old[source] != self.digest(path, content):
                    continue
                unchanged.add(source)
                if path:
                    stats["files_skipped"] += 1

            changed = [s for s in sources if s not in unchanged]
            obsolete = old.keys() - unchanged
            if self.backend == "semantic" and (obsolete or changed):
                pending.touch()
            if obsolete:
                self.store.remove(db, obsolete)
                db.executemany("DELETE FROM sources WHERE source = ?", ((s,) for s in obsolete))
            for source, content, rows in self._prepared_sources(changed, sources):
                path, entry = sources[source]
                kind = source.split(":", 1)[0]
                if content is None:
                    stats["files_scanned"] -= 1
                    continue
                if rows is not None:
                    self.store.insert(db, rows)
                    count = len(rows)
                else:
                    entries = (self.entries(path, content, declarations=self.backend == "keyword")
                               if path else [entry])
                    self.store.add(db, source, kind, entries)
                    count = len(entries)
                if path:
                    stats["files_indexed"] += 1
                    stats["notes_indexed" if kind == "knowledge" else "chunks_added"] += count
                else:
                    stats["commits_indexed"] += 1
                digest = self.digest(path, content)
                db.execute("INSERT INTO sources VALUES (?, ?)", (source, digest))
        if self.backend == "semantic":
            pending.unlink(missing_ok=True)
        self.ready = True
        return stats

    def _prepared_sources(self, keys, sources):
        """Pipeline CPU work with one ordered writer, bounding queued file bodies."""
        inputs = self._read_sources(keys, sources)
        if (self.backend != "keyword" or self.workers == 1 or
                sum(key.startswith("code:") for key in keys) < PARALLEL_MIN_FILES):
            for key, content in inputs:
                yield key, content, None
            return

        # Spawn avoids inheriting an active SQLite connection or MCP reader threads.
        # Keep inputs until delivery so an unavailable pool can fall back in order.
        pending = deque()
        with ExitStack() as stack:
            try:
                pool = stack.enter_context(ProcessPoolExecutor(
                    max_workers=self.workers, mp_context=multiprocessing.get_context("spawn")))
            except (OSError, NotImplementedError):
                pool = None
            while True:
                while len(pending) < 4 * self.workers:
                    item = next(inputs, None)
                    if item is None:
                        break
                    key, content = item
                    future = None
                    if pool and content is not None and key.startswith("code:"):
                        try:
                            future = pool.submit(_code_rows, key, sources[key][0], content)
                        except (OSError, BrokenProcessPool):
                            pool = None
                    pending.append((key, content, future))
                if not pending:
                    return
                key, content, future = pending.popleft()
                try:
                    rows = future.result() if future else None
                except BrokenProcessPool:
                    pool = rows = None
                yield key, content, rows

    def _read_sources(self, keys, sources, *, refresh=False):
        """Overlap file reads only. Preserve source order and bound queued bodies."""
        def read(key):
            path, entry = sources[key]
            return key, self._read_indexable(path) if path else entry[1]

        if len(keys) < 64:
            yield from map(read, keys)
            return
        # Large Windows refreshes spend most of their time waiting for reads.
        # Keep the smaller queue when parsers also hold copies of source text.
        large_refresh = refresh and os.name == "nt" and len(keys) >= 1000
        readers, batch = (8, 64) if large_refresh else (4, 16)
        with ThreadPoolExecutor(max_workers=readers) as pool:
            for start in range(0, len(keys), batch):
                yield from pool.map(read, keys[start:start + batch])

    def _read_indexable(self, path):
        try:
            text = self.read_file(path)
        except (FileNotFoundError, PermissionError, IsADirectoryError):
            # The file may have vanished or become unreadable since the walk.
            return None
        return None if "\x00" in text[:1024] else text

    def digest(self, path, content):
        digest = compute_sha256(content)
        # Refresh pre-declaration keyword caches without rebuilding unrelated files.
        if self.backend == "keyword" and path and path.lower().endswith(symbols.SUFFIXES):
            return "symbols-v2:" + digest
        return digest

    def read_file(self, relative):
        path = Path(self.repo_path, relative)
        if linked(path) or not path.resolve().is_relative_to(self.repo_path):
            raise ValueError(f"File moved outside the repository: {relative}")
        return path.read_text(encoding="utf-8-sig", errors="replace")


def add_index_arguments(parser, *, required=False):
    parser.add_argument("--repo", required=required, default=".", help="Target project directory")
    parser.add_argument("--db", help="Dedicated cache directory (default: <repo>/.repomemory_db)")
    parser.add_argument("--workers", type=int, choices=range(1, 5),
                        help="Large keyword builds only. Default up to 3 processes, 1 disables them.")
    parser.add_argument("--backend", choices=["keyword", "semantic"], default="keyword",
                        help="SQLite full-text search (default) or optional MiniLM + Chroma")


def main():
    parser = argparse.ArgumentParser(description="Build or refresh a RepoMemory index")
    add_index_arguments(parser)
    parser.add_argument("--force", action="store_true", help="Rebuild all entries for this backend")
    args = parser.parse_args()
    indexer = RepoIndexer(args.repo, args.db, backend=args.backend, workers=args.workers)
    print(f"Indexing {indexer.repo_path} with {args.backend} search")
    for key, count in indexer.index_repo(force=args.force).items():
        print(f"{key}: {count}")


if __name__ == "__main__":
    main()
