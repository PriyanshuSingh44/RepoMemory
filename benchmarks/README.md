# Extension retrieval benchmark

These fixtures use Microsoft VS Code at `dd131e0a25ea0aba8eff7aeb305bde323beeed40`. Run from the RepoMemory checkout. Use a local VS Code checkout at that revision. The harness reads eligible TypeScript and TSX files from six extension source trees, including tests. The original sample contained 410 files. The database is temporary and the harness writes only measurements, questions and references into the output directory. Choose a new directory for each run.

## Reproduce

Install the project in an isolated Python environment and install `tiktoken==0.12.0` for scoring. The tokenizer may need network access for its initial vocabulary download. Replace the VS Code path below.

```sh
python benchmarks/extensions.py "/path/to/vscode" dist/extensions-dev
python benchmarks/score_extensions.py "/path/to/vscode" dist/extensions-dev
```

The default uses only the 20 development questions. Add `--holdout` to the first command to include the 10 reserved questions. They were held out for the first comparison and should now be treated as regression cases. To measure generalization again, add a fresh set before changing retrieval.

For the optional experiment, install the project's semantic extra and ensure the all-MiniLM-L6-v2 model is already cached. Add `--semantic` to the first command. The benchmark forces offline model loading and runs on CPU with up to four threads. It ranks the same 20 keyword locations using a blend of 70% normalized vector similarity and 30% rank prior. Candidate text is the split symbol and path. This experiment neither embeds entire repositories nor changes the MCP server. The production semantic backend uses a separate vector index.

## Interpretation

- Compare runs only if the corpus and task hashes in `run.json` agree. For each query, the rank is one-based and zero indicates absence from the first 20. A location must match the expected file and contain the verified declaration line. The stricter `exact_label` field also checks the first result's symbol.
- Query time measures the in-process top-20 search. The hybrid measurement includes query and candidate encoding. Model startup and indexing are recorded separately. Database bytes are measured after indexing and exclude the model cache and RAM.
- Token estimates simulate reading just the top result. Each workflow pays for a compact reference and the same 50-line target window, clipped to the file. A miss pays for the incorrect window and a single correct declaration-search line supplied by the evaluator. That recovery is optimistic because a real agent may need to discover the name first. These are tool-output tokens counted with `o200k_base`, excluding prompts, reasoning, tool schemas, protocol overhead and billing.
- The repository's root `benchmark.py` is a separate CLI experiment. This harness evaluates the keyword store directly. Real stdio behavior is covered by `test_mcp.py`.

## Python behavior questions

The locked environment contains Requests 2.34.2. The following commands index that installed package in a temporary directory. Use new output files on each run.

```sh
uv run --locked python benchmarks/behavior.py dev.json
uv run --locked python benchmarks/behavior.py reserved.json --reserved
```

The 16 development questions and 8 originally reserved questions now serve as regression cases. Each answer must match the file, qualified symbol and a range that includes the implementation line. This matters for long functions with several windows. Compare the `tasks` and `corpus` hashes before comparing scores.

- `candidate` reports whether the expected window reached the ranker during an actual one-result search. This separates missing candidates from ordering mistakes.
- `first` and `top3` use separate calls. `rank` is one-based within a 20-result search, or zero for a miss. `consistent` checks the smaller calls against prefixes of the larger call.
- `ms` times only the in-process top-20 call after smaller requests. This small Python benchmark does not measure end-to-end server latency or token savings.

## Cold indexing diagnostics

Use the project's Python environment to time fresh keyword indexes. Choose a new output file. No tokenizer or model is needed.

```sh
python benchmarks/index_timing.py "/path/to/project" --sample 1500 --runs 3 --output timings.jsonl
```

Omit `--sample` to index every eligible file. Every run scans the full project and reads recent Git history. Sampling takes evenly spaced paths from the sorted file list before the binary content check. Each run uses a fresh temporary database. Operating system file caches can stay warm. The script saves one JSON record per run and stops if the inputs or stored rows differ. Compare both `corpus` (source digests) and `records` (all chunk columns in rowid order) across files. The checks run after timing.

- `elapsed_s` uses Python's performance counter. On Windows, the tool also reads [QueryUnbiasedInterruptTime](https://learn.microsoft.com/en-us/windows/win32/api/realtimeapiset/nf-realtimeapiset-queryunbiasedinterrupttime) to estimate `awake_s` and `suspended_s`. Differences of 50 ms or less are ignored. Unavailable measurements are null.
- `cpu_s` includes the parent process and its threads. It excludes Git and parser subprocesses. Use awake elapsed time to compare worker counts.
- Use `--workers 1` to measure serial parsing and compare it to the automatic setting in another run. `workers` is the selected limit. `parallel_files` counts files actually prepared in subprocesses.
- `stages_s` measures the parent's elapsed time. `parse` and `normalize` cover work done locally. `prepare_wait` includes worker startup, scheduling and waiting for ordered results, excluding `read_wait`. Worker computation overlaps other stages, so these figures cannot measure total parser CPU time. `write` covers chunk inserts. `other` includes digest checks, source records and commit. Repeat interrupted runs before comparing stage costs.
