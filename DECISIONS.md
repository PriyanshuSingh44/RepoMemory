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

## Python syntax and line windows

Python's built-in AST gives locations for decorated functions, async functions, classes and methods without executing repository code. Gaps retain imports, constants and module-level statements. Long spans, unsupported languages and Python syntax errors use windows of 50 lines with a 10-line overlap. That overlap helps when logic crosses a boundary and can produce nearby duplicate hits. Other languages receive line ranges without guaranteed symbol names.

## Decisions and source history

Root decision files, the README and recent Git messages answer different questions from code search. Markdown headings provide readable references. A limit of 100 commits keeps initial history processing bounded. Older context should be recorded in a durable document. Git runs with a separate closed input stream so it cannot consume the MCP connection.

## Incremental refresh and ownership

A SHA-256 digest detects content changes even when file timestamps are misleading. SQLite stores the current source list and digests. Checking the first query of each session avoids silently using yesterday's checkout. This still reads eligible files, so refresh is not free. A manual refresh during a session avoids a filesystem watcher and its continuous overhead. Each cache records its repository path so a mistaken database argument fails instead of returning another project's results.

## Note writes require explicit permission

A note changes a file people may commit. The MCP server only registers `save_note` when launched with `--allow-notes`. The CLI's Ollama loop can only search. A note goes into Markdown first, then the normal indexer runs. This keeps the human-readable record authoritative and avoids a second copy with a different ID. A failed refresh after the append must be retried by reindexing.

## Human CLI and comparison mode

The human CLI retains comparison mode for experiments. Its local fallback shows retrieved evidence. The baseline combines eligible files up to a character limit. Local token counts use a character heuristic and keyword hits are a rough diagnostic. Reporting those as model accuracy or guaranteed savings would be misleading. Review actual locations and task outcomes before making performance claims.
