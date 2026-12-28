"""Storage engines for the same code, decision and Git records."""

import json
import os
import re
import sqlite3
from contextlib import closing, contextmanager
from pathlib import Path


def words(text):
    """Split snake_case and camelCase, keeping Unicode letters and digits."""
    text = re.sub(r"(?<=[a-z0-9])(?=[A-Z])|(?<=[A-Z])(?=[A-Z][a-z])", " ", text)
    return re.findall(r"[^\W_]+", text.lower())


STOP_WORDS = set("""
    a an and are as at be by can did do does for from how i in is it of on or
    our that the this to was we what when where which who why with you
""".split())


class IndexStore:
    """Keep per-source hashes and repository ownership in a local SQLite file."""

    def __init__(self, folder, repo, model=None):
        self.folder = Path(folder)
        self.repo = os.path.normcase(repo)
        self.model = model

    @contextmanager
    def connect(self):
        self.folder.mkdir(parents=True, exist_ok=True)
        path = self.folder / ("semantic.sqlite3" if self.model else "search.sqlite3")
        if path.is_symlink():
            raise ValueError("Refusing to open a linked index file.")
        with closing(sqlite3.connect(path, timeout=30)) as db, db:
            db.execute("BEGIN IMMEDIATE")
            db.execute("CREATE TABLE IF NOT EXISTS owner (root TEXT, model TEXT)")
            owner = db.execute("SELECT root, model FROM owner").fetchone()
            if owner is None:
                db.execute("INSERT INTO owner VALUES (?, ?)", (self.repo, self.model))
            elif owner != (self.repo, self.model):
                raise ValueError("This index belongs to another repository or model. Choose a different --db.")
            db.execute("CREATE TABLE IF NOT EXISTS sources (source TEXT PRIMARY KEY, digest TEXT)")
            self.prepare(db)
            yield db

    def prepare(self, db):
        try:
            db.execute("""
                CREATE VIRTUAL TABLE IF NOT EXISTS chunks USING fts5(
                    symbol, path, terms, leaf UNINDEXED, body UNINDEXED, metadata UNINDEXED, kind UNINDEXED, source UNINDEXED,
                    tokenize='porter unicode61'
                )
            """)
        except sqlite3.OperationalError as exc:
            if "no such module: fts5" in str(exc):
                raise RuntimeError("Use a Python build with SQLite FTS5 support or choose --backend semantic.") from exc
            raise

    def remove(self, db, sources):
        # Delete changed and vanished sources together in a single scan.
        db.execute("CREATE TEMP TABLE obsolete (source TEXT PRIMARY KEY)")
        db.executemany("INSERT INTO obsolete VALUES (?)", ((s,) for s in sources))
        db.execute("DELETE FROM chunks WHERE source IN obsolete")

    def add(self, db, source, kind, entries):
        for meta, body in entries:
            symbol = meta.get("symbol_name") or meta.get("title") or meta.get("subject", "")
            path = meta.get("file_path") or meta.get("file_name", "")
            db.execute("INSERT INTO chunks VALUES (?, ?, ?, ?, ?, ?, ?, ?)", (
                " ".join(words(symbol)), " ".join(words(path)), " ".join(words(body)),
                " ".join(words(symbol.split(".")[-1])), body,
                json.dumps(meta), kind, source,
            ))

    def search(self, query, k, kind, detailed):
        tokens = list(dict.fromkeys(words(query)))
        if not tokens:
            return []
        terms = [t for t in tokens if t not in STOP_WORDS] or tokens
        # Only word tokens enter the FTS grammar. SQL values are bound separately.
        expression = " OR ".join(f'"{term}"' for term in terms[:32])
        columns = "metadata, body, rank" if detailed else "metadata"
        with self.connect() as db:
            rows = db.execute(f"""
                SELECT {columns} FROM chunks
                WHERE chunks MATCH ? AND kind = ? AND rank MATCH 'bm25(10, 3, 1)'
                ORDER BY symbol = ? DESC,
                    (instr(leaf, ' ') > 0 AND instr(?, ' ' || leaf || ' ') > 0) DESC,
                    rank, rowid LIMIT ?
            """, (expression, kind, " ".join(terms), " " + " ".join(words(query)) + " ", k))
            return [
                dict(json.loads(row[0]), text=row[1], score=-row[2]) if detailed else json.loads(row[0])
                for row in rows
            ]


def import_semantic():
    try:
        import chromadb
        from sentence_transformers import SentenceTransformer
    except ImportError as exc:
        raise RuntimeError("Install semantic search with uv sync --extra semantic or pip install '.[semantic]'.") from exc
    return chromadb, SentenceTransformer


class SemanticStore(IndexStore):
    """Use Chroma for vectors and keep the same incremental indexing contract."""

    collections = None

    def prepare(self, db):
        if self.collections is None:
            self.load_model()
        # Chroma writes are outside SQLite's transaction. Recover interrupted builds.
        if (self.folder / "semantic.pending").exists():
            db.execute("DELETE FROM sources")
            for collection in self.collections.values():
                collection.delete(where={"source": {"$ne": ""}})

    def load_model(self):
        """Initialize Chroma collections using the cosine distance metric."""
        chromadb, transformer = import_semantic()
        try:
            self.encoder = transformer(self.model, local_files_only=True)
        except OSError:
            self.encoder = transformer(self.model)
        self.client = chromadb.PersistentClient(path=str(self.folder / "vectors"))
        self.collections = {
            kind: self.client.get_or_create_collection(name=name, metadata={"hnsw:space": "cosine"})
            for kind, name in (("code", "repo_code"), ("knowledge", "team_knowledge"))
        }

    def remove(self, db, sources):
        for kind, collection in self.collections.items():
            keys = [s for s in sources if s.startswith(kind + ":")]
            for i in range(0, len(keys), 500):
                collection.delete(where={"source": {"$in": keys[i:i + 500]}})

    def encode(self, texts):
        return self.encoder.encode(texts, normalize_embeddings=True, show_progress_bar=False).tolist()

    def add(self, db, source, kind, entries):
        for i in range(0, len(entries), 128):
            batch = entries[i:i + 128]
            texts = [body for _, body in batch]
            self.collections[kind].upsert(
                ids=[f"{source}:{i + n}" for n in range(len(batch))],
                embeddings=self.encode(texts), documents=texts,
                metadatas=[dict(meta, source=source) for meta, _ in batch],
            )

    def search(self, query, k, kind, detailed):
        collection = self.collections[kind]
        limit = min(k, collection.count())
        if not limit:
            return []
        result = collection.query(
            query_embeddings=self.encode([query]), n_results=limit,
            include=["metadatas", "documents", "distances"] if detailed else ["metadatas"],
        )
        matches = result["metadatas"][0]
        for i, meta in enumerate(matches):
            meta.pop("source", None)
            if detailed:
                meta.update(text=result["documents"][0][i], score=round(1 - result["distances"][0][i], 4))
        return matches
