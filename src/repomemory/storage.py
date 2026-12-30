"""Storage engines for the same code, decision and Git records."""

import json
import os
import re
import sqlite3
from contextlib import closing, contextmanager
from functools import lru_cache
from pathlib import Path


# Only an uppercase letter can begin a camelCase or acronym boundary. Reject
# everything else before testing the neighbors in a large source window.
_BOUNDARY = re.compile(r"(?=[A-Z])(?:(?<=[a-z0-9])|(?<=[A-Z])(?=.[a-z]))")
_WORD = re.compile(r"[^\W_]+")


def words(text):
    """Split snake_case and camelCase, keeping Unicode letters and digits."""
    return _WORD.findall(_BOUNDARY.sub(" ", text).lower())


STOP_WORDS = set("""
    a an and are as at be by can did do does for from how i in is it of on or
    our that the this to was we what when where which who why with you
""".split())

QUESTION_WORDS = set("""
    class defined definition defines implementation implemented implements
    locate show me method function
""".split())


def source_distance(path):
    """Prefer a source tree near the repository root over nested package copies."""
    folders = path.lower().split("/")[:-1]
    root = next((i for i, part in enumerate(folders) if part in {"src", "lib", "source"}), len(folders))
    return root, len(folders)


@lru_cache(maxsize=4096)
def word_forms(word):
    """Light English variants for ranking only. Keep the original for exact matches."""
    forms = {word}
    if len(word) > 4 and word.endswith("s") and not word.endswith("ss"):
        forms.add(word[:-1])
        if word.endswith(("ches", "shes", "xes", "sses")):
            forms.add(word[:-2])
        if word.endswith("ies"):
            forms.add(word[:-3] + "y")
    for suffix in ("ing", "ed", "er", "ion"):
        if word.endswith(suffix) and len(word) >= len(suffix) + 3:
            stem = word[:-len(suffix)]
            forms.update((stem, stem + "e"))
            if stem[-1] == stem[-2]:
                forms.add(stem[:-1])
    return frozenset(forms)


def question_terms(terms):
    useful = set(terms) - QUESTION_WORDS or set(terms)
    return set().union(*(word_forms(t) for t in useful))


def explicit_symbol(query):
    """Separate named lookups from capitalized words in a question."""
    names = re.findall(r"\b\w+(?:\.\w+)*\b", query)
    for name in names:
        if "." in name or "_" in name or re.search(r"[a-z0-9][A-Z]", name):
            return name
    for i, name in enumerate(names):
        if not (name.istitle() or name.isupper()) or name.lower() in STOP_WORDS | QUESTION_WORDS | {"find"}:
            continue
        # "Queue in north" and "Where is Queue defined?" name a symbol.
        # In "How does Queue schedule work?" the subject can be a subsystem.
        if i == len(names) - 1 or names[i+1].lower() in {"in", "from", "defined", "implemented"}:
            return name
    return None


NO_DECLARATION = (0, 0, -1, 0, 0, 0)
TEST_PATH = re.compile(r"(^|[./_])(tests?|spec|fixtures?|mocks?|__tests__)([./_]|$)")
TEST_TERMS = {"test", "tests", "spec", "mock", "fixture"}


def candidate(meta, query, terms, explicit, spelling, compounds=(), literal_terms=None):
    """Choose the best declaration in a window. A usage alone has no symbol."""
    path = meta["file_path"].lower()
    base = path.rsplit("/", 1)[-1].rsplit(".", 1)[0]
    penalty = 0 if terms & TEST_TERMS else 5 * bool(TEST_PATH.search(path))
    if path.endswith((".d.ts", ".d.mts", ".d.cts")):
        penalty += 4
    context = set(words(meta["file_path"]))
    root, depth = source_distance(path)
    names = meta.pop("declarations", None)
    if names is None:
        names = [(meta["symbol_name"], meta["chunk_type"], meta["start_line"])]
    best = NO_DECLARATION
    for name, kind, _ in names:
        if not name:
            continue
        leaf = name.split(".")[-1]
        parts = words(leaf)
        overlap = {part for part in parts if not terms.isdisjoint(word_forms(part))}
        full = " ".join(words(name))
        phrase = " ".join(parts)
        exact = explicit in (phrase, full)
        # Match a compound such as "WebSocket" to "Websocket" without
        # treating every declaration starting with "Web" as an exact fit.
        for compound, split in compounds:
            overlap.difference_update(split)
            if compound in parts or f" {' '.join(split)} " in f" {phrase} ":
                overlap.add(compound)
        if not overlap and not exact:
            continue
        # When *both* sides need a suffix stripped ("managed"/"manages"),
        # count that as a weak hint rather than an independent keyword.
        weak = sum(part.endswith(("ed", "ing")) and part not in terms
                   and word_forms(part).isdisjoint(literal_terms)
                   for part in overlap) if literal_terms is not None else 0
        # Weak matches add one point and do not count toward name coverage.
        strong = len(overlap) - weak
        score = 4 * strong + weak + 3 * strong / max(1, len(parts))
        score += len(terms & context) - penalty
        if len(parts) > 1 and f" {phrase} " in query:
            score += 7 if len(parts) >= 3 else 3
        elif any(f" {a} {b} " in query for a, b in zip(parts, parts[1:])):
            score += 2
        if leaf.lower() == base:
            score += 2
        if kind in ("class", "function"):
            score += 2
        elif not exact and kind in ("enum", "interface", "type") and len(terms) > 1:
            # A configuration enum can share most of an implementation's name.
            # A split compound such as TypeScript does not request a type alias.
            requested = kind in terms and (kind != "type" or "alias" in terms)
            score += 6 if requested else -3
        # A requested package outweighs filename similarity. Ignore the name
        # itself here, so an extension named after the symbol gets no bonus.
        if exact:
            scope = len((terms - set(explicit.split())) & context)
            match = 2 if spelling in (name, leaf) else 1
            key = (match, scope, -penalty, -root, score, -depth)
        else:
            key = (0, 0, score, -root, 0, -depth)
        if key > best:
            best = key
            meta.update(symbol_name=name, chunk_type=kind)
    return best


def implementation_match(db, terms):
    """Bound both the number of rows ranked by FTS and the text examined here."""
    match = "terms : (" + " OR ".join(f'"{t}"' for t in terms) + ")"
    if db.execute("SELECT rowid FROM chunks WHERE chunks MATCH ? LIMIT 1 OFFSET 2000",
                  (match,)).fetchone():
        return
    rows = db.execute("""
        SELECT rowid, metadata, rank, substr(terms, 1, 4096) FROM chunks
        WHERE chunks MATCH ? AND kind = 'code'
        ORDER BY rank LIMIT 12
    """, (match,))
    for rowid, data, rank, text in rows:
        meta = json.loads(data)
        path = meta["file_path"].lower()
        if path.endswith((".d.ts", ".d.mts", ".d.cts")) or (
                TEST_PATH.search(path) and TEST_TERMS.isdisjoint(terms)):
            continue
        # Distinguish co-occurrence from many repetitions of just one word.
        tokens = set(text.split())
        if sum(not word_forms(t).isdisjoint(tokens) for t in terms) < 2:
            continue
        # Trust only a window explicitly owned by one function. A declaration
        # elsewhere in an overlapping line window may be unrelated to the text.
        if meta["chunk_type"] in ("function", "method"):
            return rowid, meta, -rank
        return None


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

    @staticmethod
    def rows(source, kind, entries):
        """Prepare one source independently of the SQLite connection."""
        path_words = None
        rows = []
        for meta, body in entries:
            symbol = meta.get("symbol_name") or meta.get("title") or meta.get("subject", "")
            path = meta.get("file_path") or meta.get("file_name", "")
            if path_words is None:
                path_words = " ".join(words(path))
            names = [s for s, _, _ in meta.get("declarations", ())] or [symbol]
            normalized = [" ".join(words(s)) for s in names]
            leaves = [" ".join(words(s.rsplit(".", 1)[1])) if "." in s else full
                      for s, full in zip(names, normalized)]
            rows.append((
                " ".join(normalized), path_words, " ".join(words(body)),
                "|".join(dict.fromkeys(leaves + normalized)), body,
                json.dumps(meta), kind, source,
            ))
        return rows

    def insert(self, db, rows):
        db.executemany("INSERT INTO chunks VALUES (?, ?, ?, ?, ?, ?, ?, ?)", rows)

    def add(self, db, source, kind, entries):
        self.insert(db, self.rows(source, kind, entries))

    def search(self, query, k, kind, detailed):
        raw = words(query)
        tokens = list(dict.fromkeys(raw))
        if not tokens:
            return []
        terms = [t for t in tokens if t not in STOP_WORDS] or tokens
        # Only word tokens enter the FTS grammar. SQL values are bound separately.
        terms = terms[:32]
        expression = " OR ".join(f'"{term}"' for term in terms)
        columns = "metadata, body, rank" if detailed else "metadata"
        with self.connect() as db:
            if kind == "code":
                return self.search_code(db, query, raw, terms, expression, k, detailed)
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

    @staticmethod
    def search_code(db, query, raw, terms, expression, k, detailed):
        # Search declarations before bodies. The unindexed leaf check prevents
        # matching a prefix, or words from two different names in one window.
        phrase = " ".join(raw[:32])
        identifier = re.fullmatch(r"[\w$.]+", query.strip())
        embedded = None if identifier else explicit_symbol(query)
        spelling = query.strip() if identifier else embedded
        explicit = phrase if identifier or not embedded else " ".join(words(embedded)[:32])
        literal = set(terms)
        meaningful = literal if identifier else question_terms(terms)
        compounds = []
        if not identifier:
            for token in re.findall(r"\b[^\W_]+\b", query)[:32]:
                parts = words(token)
                if len(parts) > 1:
                    compounds.append((token.lower(), parts))
                    meaningful.add(token.lower())
        normalized = f" {phrase} "
        results = {}

        def find(match, exact=False):
            condition = "AND instr('|' || leaf || '|', ?) > 0" if exact else ""
            params = (match, f"|{explicit}|") if exact else (match,)
            rows = db.execute(f"""
                SELECT rowid, metadata, rank FROM chunks
                WHERE chunks MATCH ? AND kind = 'code' {condition}
                  AND rank MATCH 'bm25(10, 3, 1)'
                ORDER BY rank LIMIT 150
            """, params)
            for rowid, data, rank in rows:
                if rowid in results:
                    continue
                meta = json.loads(data)
                weight = candidate(meta, normalized, meaningful, explicit, spelling, compounds, literal)
                results[rowid] = (weight, -rank, meta)

        if explicit:
            find(f'symbol : "{explicit}"', exact=True)
        if len(results) < k:
            if identifier or (embedded and results):
                find(f'"{explicit}"')
            else:
                # Bound the broad BM25 pool separately from phrase matches.
                # Common owner names on methods can otherwise crowd out classes.
                pairs = [f'"{a} {b}"' for a, b in zip(raw[:31], raw[1:32])
                         if a in meaningful and b in meaningful]
                if pairs:
                    find("symbol : (" + " OR ".join(pairs) + ")")
                lookup = [t for t in terms if t in meaningful] + [t for t, _ in compounds]
                symbols = " OR ".join(f'"{term}"' for term in lookup[:32])
                find(f"symbol : ({symbols})")
        promoted = None
        if not identifier and not embedded:
            keywords = [t for t in terms if t not in QUESTION_WORDS]
            best = max((v[0][2] for v in results.values()), default=0)
            # A word in a name contributes about four points. Only reconsider
            # weak matches on descriptive questions, never explicit lookups.
            if 3 <= len(keywords) <= 10 and best < min(16, 3 * len(keywords)):
                implementation = implementation_match(db, keywords)
                if implementation:
                    promoted, meta, score = implementation
                    if promoted not in results:
                        weight = candidate(meta, normalized, meaningful, explicit, spelling, compounds, literal)
                        results[promoted] = (weight, score, meta)
        # Keep the same leading results if a larger k needs more fallback rows.
        primary = set(results) if promoted is not None else ()
        # A multi-part identifier must at least occur as a phrase. A match on
        # one common word can point at unrelated files after a rename.
        if not (identifier and len(raw) > 1) and (
            len(results) < k or (not primary and all(v[0] == NO_DECLARATION for v in results.values()))
        ):
            find(expression)
        ordered = sorted(results, key=lambda i: (i == promoted, i in primary, results[i][:2]), reverse=True)
        matches = []
        for rowid in ordered[:k]:
            _, score, meta = results[rowid]
            if detailed:
                body = db.execute("SELECT body FROM chunks WHERE rowid = ?", (rowid,)).fetchone()[0]
                meta.update(text=body, score=score)
            matches.append(meta)
        return matches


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
