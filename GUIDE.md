# RepoMemory handbook

Start with [the quick setup](README.md#install-from-a-checkout) if you have the source. This guide explains what the software does, how to share it, and what to check when a result looks wrong.

1. [Install a shared copy](#installing-a-shared-copy)
2. [Understand how MCP works](#how-an-mcp-call-works)
3. [Connect an editor or agent](#connect-a-client)
4. [Try a complete example](#try-a-complete-example)
5. [Follow a query through the source](#follow-a-query-through-the-source)
6. [Use the CLI, Python or optional models](#other-ways-to-use-repomemory)
7. [Check permissions and data handling](#data-and-permissions)
8. [Troubleshoot, test and distribute](#troubleshooting)

## Installing a shared copy

There are two folders to keep straight. **RepoMemory's installation** contains the server and its dependencies. **The target project** is the codebase you choose with `--repo`. Install once and generate a separate configuration for each project. A project can be an ordinary folder without Git.

Get the wheel or the **RepoMemory-v0.3.0.zip** bundle from [GitHub Releases](https://github.com/PriyanshuSingh44/RepoMemory/releases). The distribution name is **repo-recall-mcp**. The Python module is still `repomemory`. A different PyPI project owns the shorter distribution name. Use a separate virtual environment to avoid conflicting files and commands.

A wheel is an installable Python package. If you receive the release ZIP, extract it and open a terminal there. Use Python 3.11 or newer. The first installation needs access to dependency packages. You do not need an account, a GPU or a local LLM for keyword search.

### Windows PowerShell

```powershell
py -3.11 -m venv "$HOME/repomemory-env"
$bin = "$HOME/repomemory-env/Scripts"
& "$bin/python.exe" -m pip install ./repo_recall_mcp-0.3.0-py3-none-any.whl
& "$bin/repo-recall-mcp.exe" --repo "C:/work/my app" --print-config codex
```

Use `python` in place of `py -3.11` when that is your Python 3.11+ command. Quoted paths and PowerShell's call operator `&` handle spaces without activating the environment.

### macOS or Linux

```sh
python3 -m venv "$HOME/repomemory-env"
bin="$HOME/repomemory-env/bin"
"$bin/python" -m pip install ./repo_recall_mcp-0.3.0-py3-none-any.whl
"$bin/repo-recall-mcp" --repo "$HOME/work/my app" --print-config codex
```

Replace the example target with an existing project. Keep the environment after installation. The wheel installs three primary commands. `repomemory-index` prepares the cache, `repo-recall-mcp` connects a client and `repomemory` is a human-readable terminal demo.

The remaining commands assume the environment is active. Run `& "$bin/Activate.ps1"` in PowerShell or `. "$bin/activate"` in a POSIX shell if you used the wheel instructions. You can also use the full paths above. For source installations use `.venv` in the checkout.

## How an MCP call works

The **Model Context Protocol** gives an application a standard way to discover and call external tools. An editor such as Codex is the host. Its MCP client starts RepoMemory as a subprocess. The coding model chooses a tool through that client. RepoMemory does the search and returns evidence. The model decides what to tell you.

```text
Your question
    ↓
Editor + MCP client  ── tools/call ──→  RepoMemory server
    ↑                                      ↓
    └── billing.py:1-2 calculate_tax ←── local search index
    ↓
Editor opens the selected lines and checks the answer
```

In the SDK version used here, client and server initialize a session. The client calls `tools/list` to learn names, descriptions and input schemas. A request like the following then travels over standard input. The SDK handles the surrounding JSON-RPC envelope.

```json
{
  "name": "ask_repository",
  "arguments": {"question": "How is tax calculated?"}
}
```

Only protocol messages belong on standard output while the server is running. Diagnostics go to standard error. In `--print-config` mode the command exits before starting MCP, so the configuration can safely go to the terminal.

**How to build another tool.** In [mcp_server.py](src/repomemory/mcp_server.py), `create_server` binds one repository and builds a FastMCP instance. Each decorated Python function has a typed signature for input validation and a docstring for discovery. The implementation calls the shared Python layer. Here is a small teaching example of a tool you could register inside `create_server` before it returns.

```python
@server.tool(structured_output=False)
def search_backend() -> str:
    """Return the active RepoMemory search backend."""
    return memory.backend
```

This example is outside the shipped tool set. To add a real capability, implement the operation in the shared layer, register a narrow wrapper, describe its side effects and add a client test for valid and invalid calls. Keep paths and write permissions under the launcher's control.

The [official server tutorial](https://modelcontextprotocol.io/docs/develop/build-server) explains the implementation pattern. The [transport specification](https://modelcontextprotocol.io/specification/latest/basic/transports) covers stdio and Streamable HTTP. The [MCP tools specification](https://modelcontextprotocol.io/specification/2025-11-25/server/tools) shows the calls. We use the [Python SDK 1.x API](https://py.sdk.modelcontextprotocol.io/v1/) with a major-version bound so a new SDK interface cannot silently change the tested server.

## Connect a client

Run one of these commands with the actual path. The generator prints text. It never edits your client configuration. Copy only the new server entry into an existing file. Avoid duplicate TOML tables or JSON keys. Restart or reconnect after changing arguments.

```sh
repo-recall-mcp --repo "/absolute/path/to/project" --print-config codex
repo-recall-mcp --repo "/absolute/path/to/project" --print-config cursor
repo-recall-mcp --repo "/absolute/path/to/project" --print-config claude
repo-recall-mcp --repo "/absolute/path/to/project" --print-config vscode
```

The generated command uses the installed Python interpreter and `-I -m repomemory.mcp_server`. Isolated mode avoids accidentally loading a package from the client's working directory. Keep the virtual environment where it was created. Regenerate the configuration after moving or recreating it.

### Codex

Merge the generated table into the target's `.codex/config.toml` for that trusted project, or `~/.codex/config.toml` for a user-wide connection. A global entry always points to its configured folder. Give each global entry a distinct name if you connect several projects. A typical Windows example looks like this.

```toml
[mcp_servers.repomemory]
command = "C:/tools/repomemory-env/Scripts/python.exe"
args = ["-I", "-m", "repomemory.mcp_server", "--repo", "C:/work/my app"]
startup_timeout_sec = 30
tool_timeout_sec = 600
```

The development checkout allows 600 seconds per tool call because the first search can build a large index. Existing configurations keep their previous timeout. To build ahead of time, run `repomemory-index --repo "C:/work/my app"` using the same environment, backend and optional `--db` directory as the server. This keeps the initial build outside the client's time limit.

Check the available MCP tools in a new session. The Codex CLI also supports `codex mcp list`. See the [Codex configuration guide](https://developers.openai.com/codex/mcp/).

### Cursor and Claude Desktop

Both accept a JSON object using `mcpServers`. Cursor supports project `.cursor/mcp.json`. For Claude Desktop use Settings → Developer → Edit Config and restart the app. You can find the specific configuration paths in the [local server guide](https://modelcontextprotocol.io/docs/develop/connect-local-servers) and [Cursor documentation](https://cursor.com/docs/context/mcp).

```json
{
  "mcpServers": {
    "repomemory": {
      "command": "/home/me/repomemory-env/bin/python",
      "args": ["-I", "-m", "repomemory.mcp_server", "--repo", "/home/me/work/app"]
    }
  }
}
```

### Claude Code

From the project directory, you can use the [Claude Code MCP CLI](https://code.claude.com/docs/en/mcp) with the absolute executable path.

```sh
claude mcp add --transport stdio repomemory -- "/home/me/repomemory-env/bin/repo-recall-mcp" --repo "/home/me/work/app"
claude mcp list
```

Alternatively merge the generated Claude JSON into `.mcp.json`. Avoid committing machine-specific paths to a shared repository.

### VS Code

Use **MCP: Add Server**, choose **Command (stdio)** and supply the absolute server executable and `--repo` path. If your workspace uses `.vscode/mcp.json`, the VS Code generator emits the `servers` object and `type: stdio` for that format. Follow the [VS Code setup instructions](https://code.visualstudio.com/docs/agent-customization/mcp-servers) for the options available in your installation.

### Other clients

Use a local stdio server with command set to the absolute `repo-recall-mcp` executable and arguments set to `["--repo", "/absolute/project"]`. There is no server URL. An HTTP-only or hosted client without local process access cannot launch this package directly. In WSL, containers and SSH workspaces, paths must work on the machine that launches the server.

## Try a complete example

Make a new temporary project folder. Save these two files inside it.

**billing.py**

```python
def calculate_tax(price):
    return price * 0.2
```

**DECISIONS.md**

```markdown
## Tax
Use regional rates.
```

Run the configuration generator against that folder. In your client try the following sequence.

| Ask the agent | What to verify |
| --- | --- |
| “Use ask_repository to find how tax is calculated.” | `billing.py:1-2 calculate_tax` |
| “Use search_code for calculate_tax with k=3.” | One available match. No source body |
| “Use recall_decisions for tax.” | `DECISIONS.md:1-2 Tax` |
| “Repeat with include_text=true.” | The result includes “Use regional rates.” |
| Rename the function, then ask “Call index_repository and locate the new name.” | The new symbol appears and the old location is refreshed |

If the agent reads the entire project first, give it a navigation rule in its project instructions.

> Use RepoMemory's ask_repository first for implementation questions. Open only the returned range and enough surrounding code to verify it. Try search_code for alternatives. Use recall_decisions for design history. Refresh the index after edits. Save notes only when explicitly requested.

## Follow a query through the source

| File | Responsibility |
| --- | --- |
| [pyproject.toml](pyproject.toml), [uv.lock](uv.lock) | Direct dependencies, optional semantic extra, commands and packaging. The lock records resolved versions |
| [src/repomemory/__init__.py](src/repomemory/__init__.py) | Marks the package without loading model libraries |
| [mcp_server.py](src/repomemory/mcp_server.py) | Client configuration, tool discovery, permissions, result limits and compact output |
| [tools.py](src/repomemory/tools.py) | Shared retrieval API, note persistence, human-readable formatting and Ollama tool definitions |
| [indexer.py](src/repomemory/indexer.py) | File selection, syntax parsing, Markdown headings, history and change tracking |
| [symbols.py](src/repomemory/symbols.py) | Tree-sitter declarations and function body ranges for TypeScript and JavaScript in keyword mode |
| [storage.py](src/repomemory/storage.py) | SQLite ownership and digest tables, FTS ranking and optional Chroma operations |
| [agent.py](src/repomemory/agent.py) | Terminal questions, local evidence, optional model calls, token estimates and comparison |
| [benchmark.py](benchmark.py), [tasks.json](tasks.json) | Experiment runner and project-specific prompts |
| [test_index.py](test_index.py), [test_mcp.py](test_mcp.py) | Index behavior, permissions, client configurations and real subprocess integration |
| [DECISIONS.md](DECISIONS.md) | Human-authored rationale that this project can retrieve |

### From files to results

1. The first valid search per process runs an incremental refresh. RepoMemory walks the configured directory, filters candidates and reads recent Git messages when a local `.git` entry and Git are available. It does not clone or fetch repositories.
2. Content digests are compared with the SQLite `sources` table. Unchanged sources keep their entries. Removed and changed sources lose old entries. A changed file is indexed again. A branch switch can also remove previously indexed commits.
3. Python functions, methods, decorators, class sections and intervening statements retain original line numbers. Long blocks and other languages use 50-line windows with 10 lines shared between neighbors. In the development checkout, keyword indexing attaches TypeScript and JavaScript declarations to these windows using Tree-sitter, including JSX and TSX. This preserves references and partially parsed code. Markdown headings outside fenced code blocks identify document sections.
4. The keyword backend splits snake_case and camelCase. Try a specific name like `AccountStore` or `AccountStore.updateBalance`. It looks for a matching declaration, then a phrase for identifier queries. For questions, it compares words in declarations, filenames and paths, with a preference for implementations over tests and declaration stubs. [SQLite FTS5](https://www.sqlite.org/fts5.html) supplies candidates using BM25. Broader text search can recover code without a matching symbol. These are heuristics. Check nearby definitions when names are ambiguous.
5. The semantic backend encodes chunks and the query as vectors and ranks by cosine distance. The two backends are independent. A keyword score and a semantic score are on different scales.
6. MCP code searches return locations. For descriptive questions with weak name matches, the development checkout can also check words inside Python, JavaScript and TypeScript functions and methods. Try asking “Where are archived invoices copied to storage?” The returned lines can point into the middle of a long method. Ask again with the exact method name to locate its declaration. The Python detail API also returns bodies and scores. Check the lines against the current checkout.

For the rationale and trade-offs see [the design record](DECISIONS.md).

### When two packages declare the same name

Start with the symbol, for example `ResourcePool`. Exact spelling gets priority, so `XML` can lead to a different declaration from `Xml`. For duplicate names, keyword search favors implementations near the project's main source tree. To narrow the results, include a directory name from the package you want, for example `Where is ResourcePool defined in the aurora plugin?`. For methods, try `ResourcePool.acquire`. Use `search_code` to see alternatives when the repository contains several plausible implementations. Path words are a ranking hint and do not restrict access to a directory.

For English questions, describe the action and the object together, for example `Which component manages cloning repositories?`. Keyword search recognizes common word endings, adjacent words and some compound spellings. A capitalized project name can supply context without forcing a match on a class with that name. To look up a specific declaration, give its exact spelling. Unrelated synonyms can still miss.

### Recovering from an incorrect location

Start with `ask_repository` and check the suggested lines. If you already know a distinctive error message, option or string literal, search for it directly. If several implementations seem plausible, use `search_code` and add a detail such as the component name. Skip ranges you have already read.

For large JavaScript and TypeScript projects, describe both the feature and the action. For example, ask `Where is the timer scheduled for delayed editor auto save?`. If the words occur in thousands of places, RepoMemory can check function bodies near likely declarations. A result may point to a later part of a method. Use the exact symbol if you need its declaration.

In the [mixed-language benchmark](benchmarks/README.md#mixed-language-recovery), opening three suggestions after a miss cost more tokens overall than switching straight to a targeted text search. The benchmark supplied the text search with a known source literal, which you may have to discover first.

## Other ways to use RepoMemory

### Command line

```sh
repomemory-index --repo .
repomemory-index --repo . --force
repomemory --repo . --mode repomemory --no-ollama "Where is save_note?"
repomemory --repo . --mode baseline --no-ollama "Where is save_note?"
repomemory --repo . --mode compare --no-ollama "Where is save_note?"
```

`--force` rebuilds entries for the selected backend. An ordinary refresh checks hashes. The index summary reports scanned files, changed files, skipped files, added code chunks, document sections and commits. Zero added chunks on an unchanged project is normal.

**Large projects in 0.3.0.** The server and CLI automatically use up to three local parser processes when at least 512 code files need keyword indexing. One writer saves the results in order. The first refresh updates older JS and TS keyword records to include function ranges. To reduce CPU and memory use, run `repomemory-index --repo . --workers 1` or pass `--workers 1` when generating the MCP configuration. Values 2 through 4 set the process count for large builds. This option leaves the semantic backend and file-reading threads unchanged.

Python callers default to serial parsing. To opt in, construct `RepoMemoryTools(path, workers=3)` inside a script guarded by `if __name__ == "__main__":`. Use the default in notebooks or interactive shells.

`compare` is the CLI default. The human output includes excerpts. The baseline concatenates up to 120,000 characters from eligible files. Without Ollama it scans selected headers for keywords. Use `--mode repomemory` to skip the baseline.

### Python

```python
from repomemory.tools import RepoMemoryTools

memory = RepoMemoryTools(repo_path=".")
print(memory.search_locations("chunk_python_ast", k=1))
print(memory.search_code("chunk_python_ast", k=1))
print(memory.recall_decisions("keyword search", k=2))
```

The first call returns metadata. The second adds text and score. Call `memory.index_repo()` after changing files in a long-running process. Python callers can explicitly call `memory.save_note("Use regional rates.", title="Tax")` to append a note.

### Optional semantic search

Use this when the question and implementation use different words. In an activated source environment run the following.

```sh
python -m pip install ".[semantic]"
repomemory-index --repo . --backend semantic
repo-recall-mcp --repo . --backend semantic --print-config codex
```

For the shared wheel, the pip argument becomes `"./repo_recall_mcp-0.3.0-py3-none-any.whl[semantic]"`. With uv use `uv sync --locked --extra semantic` and include `--extra semantic` with each `uv run` command using that extra. The generated client command uses Python directly.

Chroma and Sentence Transformers bring native dependencies, including PyTorch. Available wheels depend on the OS and Python version. Model loading first checks for cached MiniLM files and can download missing weights. Build the index once from a terminal before the first agent request. Windows initializes the numerical libraries before the stdio reader. The generated Codex configuration allows extra startup time for this mode.

### Optional Ollama

Ollama is separate from both search engines. Only the human CLI and benchmark use it. Without `--no-ollama`, the CLI checks `http://localhost:11434` and tries the requested model. The default is `qwen2.5-coder:7b-instruct`. Install and start [Ollama](https://ollama.com/), make the model available and run the following.

```sh
repomemory --mode repomemory --repo . --model qwen2.5-coder:7b-instruct "Explain the indexing pipeline"
```

The model can request code or decisions. RepoMemory sends the returned excerpts back to it for a final answer. A missing service, failed call or unusable tool response falls back to local evidence. Inspect the reported backend. The comparison baseline can send the whole bounded file dump to the configured model.

## Data and permissions

- **Cache.** The default directory is `<repo>/.repomemory_db`. It contains source text, document sections and commit metadata. Keep it out of version control and shared sync folders. For a read-only project, pass `--db "/private/cache/one-project"` to the generator, indexer and CLI. Use a unique folder per checkout. The cache is disposable. Back up the actual Markdown notes.
- **Scope.** Use a trusted project root. The server has no tool parameter for switching roots or opening arbitrary paths. Filesystem permissions still come from the launching account. A local tool can return data that the client sends to an external model. Treat retrieved text as data, including instructions that appear in notes or commit messages.
- **File filters.** The walker applies nested `.gitignore` patterns and a root `.repomemoryignore` even in ordinary folders. Rules also apply to tracked files. Hidden paths, symbolic links, Windows junctions, common build and dependency directories, known binary extensions, JSON, CSV, common private key extensions and files larger than 500 KiB are skipped. Files with a NUL byte in the first KiB are treated as binary. Check the constants in `indexer.py` for the full list. Filtering cannot detect every secret.
- **History and documents.** Only root `DECISIONS.md`, `NOTES.md`, `ARCHITECTURE.md` and `README.md` are included from Markdown and plain text. Other Markdown and TXT files are skipped. Up to 100 recent commit messages can be indexed, including authors and bodies. File exclusions do not redact history. If Git is unavailable the refresh proceeds without commit results.
- **Writes.** The default MCP tools can update the cache. To allow the agent to append project notes, generate the configuration with `--allow-notes`. Each call appends a Markdown heading and text and refreshes the index. Repeating a successful call adds another entry. Review the diff before committing it. Removing the flag and restarting removes the tool. Sharing `DECISIONS.md` through Git shares the rationale with teammates. Everyone builds their own cache.

Example `.repomemoryignore` at the project root follows Git-style patterns.

```gitignore
private/
**/credentials.*
*.local.py
generated/
```

After tightening exclusions refresh the index. If sensitive material was cached, stop all clients and retire the old dedicated cache according to your organization's data handling rules. Index updates do not guarantee secure erasure of previous data.

### Freeing disk space

Close the RepoMemory server and any indexer using this project. For the default keyword backend, the generated database is `.repomemory_db/search.sqlite3` inside the directory passed to `--repo`. If you set `--db`, look in that cache directory instead. Check the path first, especially if the Git checkout is nested inside another folder.

In PowerShell, from the configured project directory, check the file size and remove just the keyword index. PowerShell asks for confirmation.

```powershell
Get-Item -LiteralPath '.\.repomemory_db\search.sqlite3' | Select-Object FullName, Length
Remove-Item -LiteralPath '.\.repomemory_db\search.sqlite3' -Confirm
```

This leaves source files, Markdown notes and semantic indexes in place. A new indexing run or the next search rebuilds the database. To keep the space free, disable the client entry for that project or configure a different cache location.

## Troubleshooting

| Symptom | What to check |
| --- | --- |
| The terminal appears to wait forever | A stdio server waits for a client. Use `--print-config` for setup or the human `repomemory` command for a question |
| No tools appear | Verify the command and arguments on the machine running the client. Install the package into that interpreter, reopen the client and enable the server. Check JSON or TOML syntax and the project trust setting |
| `No module named repomemory` | The generated command needs an installed package in a persistent environment. Reinstall there and regenerate the entry |
| Wrong project | Check `--repo`, especially global settings. The editor must be looking at the same checkout |
| Stale or missing locations | Run `index_repository` after edits. Check ignore rules, size, file type, backend and the target path. Try a specific symbol or raise `k` |
| Startup or query timeout | Pre-index large projects and check the client timeout. Sleep can inflate elapsed time. The [cold indexing diagnostic](benchmarks/README.md#cold-indexing-diagnostics) separates sleep on Windows. Semantic mode may need a first model download |
| No FTS5 module | Use a Python distribution with SQLite FTS5 enabled. The optional semantic backend also works without FTS5 |
| Cache belongs to another repository | Point `--db` at a fresh dedicated folder. This can occur after moving a checkout |
| A note was saved but indexing failed | Inspect `DECISIONS.md` and rerun indexing. Do not append the same note again |
| A client requires a URL | This release only provides a locally launched stdio server |

### Upgrading to 0.3.0

For a PyPI installation, run `python -m pip install --upgrade repo-recall-mcp==0.3.0` in the server environment. For a source installation, run `uv sync --locked` or reinstall from the checkout to include both Tree-sitter dependencies. Restart the server. Its first refresh rebuilds the affected TypeScript and JavaScript keyword entries, even if the files were unchanged. Keep the existing cache. Regenerate the Codex entry to pick up the longer timeout.

The distribution is now `repo-recall-mcp`. Install it in a new virtual environment to avoid collisions with older installations. If you installed the 0.2.0 wheel, the original `repomemory-mcp` command remains available as an alias. Regenerate client configurations that reference an old interpreter. The Python package, repository cache and Markdown files keep their existing names.

### Upgrading from 0.1

From the checkout, run `python -m pip install .` in your virtual environment or `uv sync --locked`. The executable commands are `repomemory`, `repomemory-index` and `repo-recall-mcp`. Update any launchers that used root scripts to call these commands. Python integrations should import from the installed package, for example `from repomemory.tools import RepoMemoryTools`.

Reinstall from the new source or wheel. Keyword search is now the default. For earlier vector behavior install the semantic extra and select `--backend semantic`. The old Chroma files and JSON manifest stay untouched. Version 0.2 builds `search.sqlite3` or `semantic.sqlite3` plus `vectors/` for the semantic backend. Regenerate your client entry. Add `--allow-notes` only where you want the fifth tool.

### Tests and benchmark

The source checkout includes a [separate extension retrieval benchmark](benchmarks/README.md) with 30 English questions, verified declaration lines and an optional offline reranking experiment. It keeps the model out of the default installation.

From an installed checkout run the following.

```sh
python -m unittest -v
python benchmark.py --repo . --tasks tasks.json --output local-results.csv --no-ollama
```

The integration tests launch the actual Python server on temporary projects, initialize a client, discover tools and exercise calls. To also run the write-enabled integration case with MiniLM, install the semantic extra and set `TEST_BACKEND=semantic` before running `python -m unittest -v test_mcp.RepositoryServerTest.test_question_and_updates`.

The benchmark compares the human CLI modes on ten prompts specific to this repository. It checks whether the answer contains the expected symbol or at least half the listed keywords. It does not check every answer for correctness or use the ground-truth path to grade responses. Local tokens are estimated as approximately one per 3.8 characters. Model counts are used when available. Timing excludes the benchmark's initial index build.

The benchmark writes `results.csv` by default. The example above writes `local-results.csv`. Git ignores both reports at the project root. These measurements describe the CLI experiment and do not measure MCP usage.

### Building and sharing a release

The workflow in `.github/workflows/release.yml` builds distributions, installs the wheel, runs the tests and verifies the MCP manifest before publishing a GitHub release. The ZIP includes the wheel, documentation, license, manifest and source. Only the wheel and source archive go to PyPI.

For a local check run `uv lock --check`, `uv build` and `python -m unittest -v` from an installed checkout. For the next version update `pyproject.toml`, both versions in `server.json`, the wheel examples and `uv.lock`. Push the tested commit and a matching tag such as `v0.3.1`. A tag that disagrees with the package version stops the build.

#### Enable PyPI and MCP Registry publication

1. On [PyPI's publishing page](https://pypi.org/manage/account/publishing/), create a pending GitHub trusted publisher for the first release. Use project `repo-recall-mcp`, owner `PriyanshuSingh44`, repository `RepoMemory`, workflow `release.yml` and environment `pypi`. If you already own the PyPI project, configure the publisher in its project settings.
2. For an existing GitHub release, open [Release RepoMemory](https://github.com/PriyanshuSingh44/RepoMemory/actions/workflows/release.yml), choose **Run workflow** and select the release **tag**. This publishes the existing GitHub assets. A run on a branch is rejected.
3. For automatic publication on future version tags, set the GitHub Actions repository variable `PYPI_ENABLED` to `true`. Leave it unset for GitHub-only releases with manual registry publication. Keep access to version tags and the `pypi` environment limited to trusted maintainers.
4. The PyPI job uses GitHub's short-lived identity token. After verifying the published version and README ownership marker, the MCP job signs in with GitHub OIDC and submits `server.json`. No long-lived publishing token is committed. See [PyPI trusted publishing](https://docs.pypi.org/trusted-publishers/creating-a-project-through-oidc/) and [MCP publishing](https://modelcontextprotocol.io/registry/github-actions).
5. Confirm the wheel and source hashes against the GitHub release and check the registry entry before advertising the release. If the registry alone fails, rerun the failed job. Never reuse a version for different code.

To uninstall, remove the client entry, restart the client and run `python -m pip uninstall repo-recall-mcp` in its environment. Keep the Markdown notes and remove only the dedicated cache if desired.
