# RepoMemory design decisions

These are the current decisions for version 0.2. Older checkouts used Chroma for every search. Keeping this file in Git lets a team review the reasons for changes and lets RepoMemory retrieve them.

## Return a location before sending code

A coding agent usually has an editor tool that can open a file. Returning `billing.py:1-2 calculate_tax` lets the agent choose which lines to read. Loading every matching body into the conversation spends context on false positives. MCP therefore returns compact references, while the Python API and human CLI can show source text. An agent without filesystem access will need another way to read the code.

## Local MCP over stdio

One client starts one process with a fixed repository path. The official Python SDK handles discovery, schemas, protocol messages and errors. The server exposes tools because indexing and search are parameterized actions. We have no need for a prompt catalog or general file server. A local subprocess avoids operating a public endpoint. It requires a client that can start commands on the machine containing the project.

## Keyword search by default

A full ML installation made first use slow, especially on Windows. SQLite FTS5 is bundled with many Python installations and supports persistent full-text search, stemming and BM25 ranking. We split identifiers into words, boost symbol and path matches and favor an exact named definition. A query with no shared vocabulary can still miss the implementation. Semantic search is a separate install for that case.

## Vector store selection for semantic search

ChromaDB persists vectors and supports cosine distance, HNSW indexing and metadata-only results. The optional backend keeps implementation chunks in `repo_code` and documentation and Git messages in `team_knowledge`. This prevents an explanatory paragraph from displacing a source location. The trade-offs are extra disk space, native dependencies, and model startup time. We keep its data separate from keyword search and from the old 0.1 cache.

## Embedding model selection

The semantic backend uses `sentence-transformers/all-MiniLM-L6-v2`. The original choice aimed for CPU inference on a developer laptop with a compact general-purpose model. It can rank related language but has a limited input length and may miss code identifiers. Cache the weights before working offline. Vector similarity does not prove a match.

## Syntax and line windows

Python's built-in AST gives locations for decorated functions, async functions, classes and methods without executing repository code. Gaps retain imports, constants and module-level statements. Long spans, unsupported languages and Python syntax errors use windows of 50 lines with a 10-line overlap. That overlap helps when logic crosses a boundary and can produce nearby duplicate hits.

## Locating TypeScript and JavaScript definitions

In the VS Code benchmark the original keyword search often sent readers to references or tests. Tree-sitter now attaches named declarations to one covering window each. The TypeScript and TSX grammars also handle common JavaScript and JSX syntax. This adds two native dependencies and some parsing time. Keeping the original windows preserves searchable content between definitions and when syntax is incomplete. The semantic backend keeps its previous text and metadata format.

The keyword index stores both qualified names and method names. An exact declaration gets priority. For questions, the ranker considers words in names and paths and favors implementation files unless the query asks for tests. A matching name cannot prove which implementation a caller wants. Return compact locations and let the reader verify them. The versioned digest refreshes only affected keyword files in old caches. New files skip the preliminary content hash pass.

### Duplicate declarations and questions

When two packages declare the same identifier, a short copy can score higher in BM25 than the main implementation. For exact matches, use additional words from the request to rank package paths first. Then consider test and declaration-file penalties, the distance to a source directory such as `src`, name relevance and path depth. Repository structure is a heuristic. A nested package can be the desired implementation, so callers can name it explicitly. No project-specific directory or class list is required.

English questions can lose multiword names when common words appear in many methods. Reserve a separate pool of matches for adjacent word pairs and allow common inflections in the final name comparison. This adds a query for some requests and requires no new model or index rebuild.

### Bounded file reads and parallel keyword indexing

For batches of at least 64 sources, four threads read up to 16 files at a time. Path checks and reads stay in the parent process. When at least 512 code files need indexing, the CLI and MCP server can send the checked text to local processes to parse declarations, split identifiers and prepare keyword rows. The threshold keeps process startup off the path for small edits. It is a heuristic. Many tiny files may cost less to process serially.

The [Python process pool](https://docs.python.org/3.11/library/concurrent.futures.html#processpoolexecutor) uses spawn to avoid inheriting the SQLite connection and MCP threads. We queue at most four inputs per worker. Keeping those inputs until their results arrive allows serial recovery if the pool is unavailable. Reading the results in source order preserves row IDs and ranking ties. The cost is extra memory and occasional waits behind a large file.

One writer submits each source's rows with [executemany](https://docs.python.org/3.11/library/sqlite3.html#sqlite3.Cursor.executemany) inside the existing refresh transaction. This keeps deletions, chunks and digests together on failure. [FTS5 automatic merges](https://www.sqlite.org/fts5.html#the_automerge_configuration_option) and SQLite durability settings are unchanged. The main speedup in the VS Code sample came from overlapping preparation and writing. The one-worker build had similar elapsed time to the original.

### Natural-language ranking

The keyword ranker compares common word forms on both sides of a query. This allows verbs like `cloning` and names like `CloneManager` to share evidence. Compounds count as one concept so a partial match on a common word gets less weight. Behavior questions favor executable definitions over supporting types. Explicitly named declarations retain priority. The index format is unchanged.

### Evidence inside a function

A short method name such as `send` gives little indication that it measures elapsed time. For descriptive questions with weak name matches, search the existing normalized implementation words using an [FTS5 column filter](https://sqlite.org/fts5.html#fts5_column_filters). Skip this step for explicit names. Limit it to 3–10 question terms and skip ranking if more than 2,000 windows match. Inspect up to 12 ranked code windows and at most 4,096 normalized characters per window. These limits bound the extra work and can miss large or very common matches.

Require evidence for at least two question words. Promote a result only if the leading qualifying window belongs to a specific function or method. Python AST chunks provide this association. TypeScript and JavaScript windows can contain several declarations, so the extra words could belong to a neighbor. A trial promoting those declarations lost two correct first choices on the extension benchmark. The conservative rule leaves them alone. The client still receives only compact locations from MCP code searches.

An offline experiment reranked up to 20 keyword results using MiniLM on the symbol and path. Across the ten reserved extension questions, the final keyword and hybrid rankers both reached five first-place hits and seven top-three hits. Since reranking added latency, it remains an experiment. The separate semantic backend remains optional. These observations cover only this small sample and this particular blend.

## Decisions and source history

Root decision files, the README and recent Git messages answer different questions from code search. Markdown headings provide readable references. A limit of 100 commits keeps initial history processing bounded. Older context should be recorded in a durable document. Git runs with a separate closed input stream so it cannot consume the MCP connection.

## Incremental refresh and ownership

A SHA-256 digest detects content changes even when file timestamps are misleading. SQLite stores the current source list and digests. Checking the first query of each session avoids silently using yesterday's checkout. This still reads eligible files, so refresh is not free. A manual refresh during a session avoids a filesystem watcher and its continuous overhead. Each cache records its repository path so a mistaken database argument fails instead of returning another project's results.

## Note writes require explicit permission

A note changes a file people may commit. The MCP server only registers `save_note` when launched with `--allow-notes`. The CLI's Ollama loop can only search. A note goes into Markdown first, then the normal indexer runs. This keeps the human-readable record authoritative and avoids a second copy with a different ID. A failed refresh after the append must be retried by reindexing.

## Human CLI and comparison mode

The human CLI retains comparison mode for experiments. Its local fallback shows retrieved evidence. The baseline combines eligible files up to a character limit. Local token counts use a character heuristic and keyword hits are a rough diagnostic. Reporting those as model accuracy or guaranteed savings would be misleading. Review actual locations and task outcomes before making performance claims.
