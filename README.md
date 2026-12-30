# RepoMemory

<!-- mcp-name: io.github.PriyanshuSingh44/repomemory -->

[![Tests](https://github.com/PriyanshuSingh44/RepoMemory/actions/workflows/tests.yml/badge.svg?branch=main)](https://github.com/PriyanshuSingh44/RepoMemory/actions/workflows/tests.yml)
[![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-blue)](https://www.python.org/downloads/)
[![MIT license](https://img.shields.io/badge/license-MIT-green)](https://github.com/PriyanshuSingh44/RepoMemory/blob/main/LICENSE)

RepoMemory helps a coding agent answer two questions about a local project.

- **Where is this implemented?** Get a file, a line range and a symbol.
- **Why did we build it this way?** Find a decision heading or a Git commit and request the explanation when needed.

For example, give an agent a project containing this file named `billing.py`.

```python
def calculate_tax(price):
    return price * 0.2
```

Calling `ask_repository` with `{"question":"How is tax calculated?"}` returns one line.

```text
billing.py:1-2 calculate_tax
```

The agent can open just those lines with its editor tools. RepoMemory runs locally over MCP stdio. The default search works offline after installation with no model, API key, GPU, Ollama or database service.

**[Read the complete guide](https://github.com/PriyanshuSingh44/RepoMemory/blob/main/GUIDE.md)** for a walkthrough of MCP, client setup, indexing, search, privacy, testing, upgrades and distribution. [Design decisions](https://github.com/PriyanshuSingh44/RepoMemory/blob/main/DECISIONS.md) records why each major choice was made.

## Install a release

Use a dedicated Python 3.11+ virtual environment. The distribution is **repo-recall-mcp**. The plain `repomemory` name on PyPI belongs to another project. Keep them in separate environments because they share an import name and a command.

Install [repo-recall-mcp](https://pypi.org/project/repo-recall-mcp/) and print your client configuration. Replace the project path with your own.

```sh
python -m pip install repo-recall-mcp==0.2.1
repo-recall-mcp --repo "/absolute/path/to/project" --print-config codex
```

You can also download the wheel from [GitHub Releases](https://github.com/PriyanshuSingh44/RepoMemory/releases/tag/v0.2.1) and install it with `python -m pip install ./repo_recall_mcp-0.2.1-py3-none-any.whl`.

For a client that launches the server directly, use `uvx repo-recall-mcp@0.2.1 --repo "/absolute/path/to/project"`. Use a persistent installation for `--print-config`. The earlier `repomemory-mcp` command remains available as a compatibility alias.

## Install from a checkout

Use Python 3.11+ with SQLite FTS5. Git is optional for projects you search. Run these commands from the folder containing this version of RepoMemory. The folder you want to **search** can be anywhere.

### Windows PowerShell

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install .
.\.venv\Scripts\repo-recall-mcp.exe --repo . --print-config codex
```

### macOS or Linux

```sh
python3 -m venv .venv
.venv/bin/python -m pip install .
.venv/bin/repo-recall-mcp --repo . --print-config codex
```

### With uv on any platform

```sh
uv sync --locked
uv run --locked repo-recall-mcp --repo . --print-config codex
```

For the wheel installation walkthrough see [installing a shared copy](https://github.com/PriyanshuSingh44/RepoMemory/blob/main/GUIDE.md#installing-a-shared-copy).

## Connect your agent

1. Try the commands above on RepoMemory itself. For another project, replace `--repo .` with its quoted absolute path, such as `--repo "C:/work/my app"`.
2. Pick a client in the table. The command prints configuration with absolute paths and exits. Merge the entry into the client's existing configuration. Keep your other servers.
3. Restart or reload the client, enable RepoMemory, and open the same project in the editor. Only approve a local command and project you trust.
4. On RepoMemory itself, ask **“Use RepoMemory's ask_repository to find chunk_python_ast. Show me the location only.”** Expect `src/repomemory/indexer.py` and the symbol `chunk_python_ast`. On another project, substitute a known identifier.

| Client | Generator option | Destination |
| --- | --- | --- |
| Codex | `--print-config codex` | Trusted project's `.codex/config.toml` or user `~/.codex/config.toml` |
| Cursor | `--print-config cursor` | Project `.cursor/mcp.json` |
| Claude Desktop | `--print-config claude` | `claude_desktop_config.json` through Settings → Developer |
| Claude Code | `--print-config claude` | Project `.mcp.json` or [use the CLI](https://github.com/PriyanshuSingh44/RepoMemory/blob/main/GUIDE.md#claude-code) |
| VS Code | `--print-config vscode` | Workspace `.vscode/mcp.json` for clients using the `servers` format, or use **MCP: Add Server** |

Keep the installation directory in place. The client starts the server itself. Running `repo-recall-mcp --repo .` by hand waits for protocol messages.

## What the agent can call

| Tool | Default result |
| --- | --- |
| `ask_repository(question, k=1)` | One likely location |
| `search_code(query, k=3)` | Three ranked locations |
| `recall_decisions(query, k=2, include_text=false)` | Headings or commit subjects. Set `include_text` for bodies |
| `index_repository()` | Refresh counts after edits or branch switches |
| `save_note(text, title?)` | Available only with `--allow-notes`. Appends to the project's `DECISIONS.md` |

The first search in each server process checks for changes. Refresh after edits during a session. Search accepts `k` from 1 to 20. Paths are relative to the configured project and lines are one-based and inclusive.

**Development checkout after v0.2.1** adds TypeScript and JavaScript declaration lookup to keyword search. Try a class name or a qualified method like `AccountStore.updateBalance`. Run `uv sync --locked` after updating. Large projects can be indexed ahead of time with `repomemory-index --repo "/path/to/project"` using the same cache as the server.

## Local commands

These examples assume an activated environment. You can also prefix commands with `uv run --locked` for the default install.

```sh
repomemory-index --repo .
repomemory --repo . --mode repomemory --no-ollama "Where is AST chunking implemented?"
repomemory --repo . --mode compare --no-ollama "How are files indexed?"
python -m unittest -v
```

For optional MiniLM and Chroma semantic retrieval, install `python -m pip install ".[semantic]"` from the checkout and pass `--backend semantic` to the indexer, server and CLI. The first run may download weights. The human CLI can separately use a local Ollama model. MCP search never calls Ollama.

## Before indexing a private project

The cache contains source text and history. Add `.repomemory_db/` to the target project's `.gitignore` or use a dedicated private `--db` directory outside the project. Exclude sensitive files in `.repomemoryignore`. The ignore rules do not remove text from commit messages. Tool results may be forwarded to a model by the connected client. [Review data handling and limitations](https://github.com/PriyanshuSingh44/RepoMemory/blob/main/GUIDE.md#data-and-permissions).
