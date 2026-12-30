"""
RepoMemory Coding Agent: Runs tasks using either RepoMemory retrieval tools or naive baseline.
Integrates with local Ollama (qwen2.5-coder:7b-instruct) using plain Python tool-calling,
with built-in token accounting, latency measurement, and fallback evaluation.
"""

import os
import sys
import time
import json
import argparse
import requests
from typing import Dict, Any, List, Optional

from .indexer import add_index_arguments
from .tools import RepoMemoryTools, OLLAMA_TOOL_SCHEMAS


def estimate_tokens(text: str) -> int:
    """
    Approximate token count for code and English prompts.
    Standard code/text tokenization roughly corresponds to ~3.5 to 4 characters per token.
    """
    if not text:
        return 0
    chars = len(text)
    return max(1, int(chars / 3.8))


class CodingAgent:
    """Agent that queries repository knowledge using tool retrieval or baseline file dumping."""

    def __init__(
        self,
        repo_path: str = ".",
        db_path: Optional[str] = None,
        ollama_url: str = "http://localhost:11434",
        model: str = "qwen2.5-coder:7b-instruct",
        timeout: int = 45,
        *, backend: str = "keyword", offline: bool = False, workers: Optional[int] = 1
    ):
        self.repo_path = os.path.abspath(repo_path)
        self.db_path = db_path
        self.ollama_url = ollama_url.rstrip("/")
        self.model = model
        self.timeout = timeout
        self.tools = RepoMemoryTools(repo_path=self.repo_path, db_path=self.db_path, backend=backend,
                                     workers=workers)
        self._is_ollama_online = False if offline else None

    def check_ollama(self) -> bool:
        """Check if local Ollama server is reachable."""
        if self._is_ollama_online is not None:
            return self._is_ollama_online
        try:
            r = requests.get(f"{self.ollama_url}/api/tags", timeout=1.5)
            self._is_ollama_online = (r.status_code == 200)
        except Exception:
            self._is_ollama_online = False
        return self._is_ollama_online

    def get_repo_all_code_dump(self, max_chars: int = 120_000) -> str:
        """Collect all repo files for the naive baseline context."""
        dump_parts = []
        total_chars = 0

        for path in self.tools.walk_repo_files():
            part = f"=== FILE: {path} ===\n{self.tools.read_file(path)}\n"
            dump_parts.append(part[:max_chars - total_chars])
            total_chars += len(part)
            if total_chars >= max_chars:
                break
        return "".join(dump_parts)

    def run_ollama_chat(
        self, messages: List[Dict[str, Any]], tools: Optional[List[Dict[str, Any]]] = None
    ) -> Dict[str, Any]:
        """Make a POST request to Ollama /api/chat with tool definitions."""
        payload = {
            "model": self.model,
            "messages": messages,
            "stream": False,
            "options": {"temperature": 0.0}
        }
        if tools:
            payload["tools"] = tools

        resp = requests.post(
            f"{self.ollama_url}/api/chat",
            json=payload,
            timeout=self.timeout
        )
        resp.raise_for_status()
        return resp.json()

    def answer_with_memory(self, question: str) -> Dict[str, Any]:
        """
        RepoMemory Retrieval Mode:
        Agent retrieves relevant code/commits/notes using tools, then answers.
        """
        if not question.strip():
            raise ValueError("Question cannot be empty.")
        start_time = time.time()
        system_prompt = (
            "You are an expert coding assistant with access to tools for querying the repository memory. "
            "Always inspect the codebase or past decisions using search_code or recall_decisions before answering."
        )

        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": question}
        ]

        total_prompt_tokens = estimate_tokens(system_prompt) + estimate_tokens(question)
        total_completion_tokens = 0
        tool_calls_made = []

        if self.check_ollama():
            try:
                # Turn 1: LLM decides tool call
                allowed = {"search_code", "recall_decisions"}
                schemas = [s for s in OLLAMA_TOOL_SCHEMAS if s["function"]["name"] in allowed]
                res = self.run_ollama_chat(messages, tools=schemas)
                msg = res.get("message", {})
                content = msg.get("content", "")
                calls = msg.get("tool_calls", [])

                total_prompt_tokens = res.get("prompt_eval_count", total_prompt_tokens)
                total_completion_tokens += res.get("eval_count", estimate_tokens(content))
                messages.append(msg)

                # Process tool calls
                if not calls:
                    return self.answer_locally(question)
                for call in calls:
                    fn = call.get("function", {})
                    fname = fn.get("name", "")
                    if fname not in allowed:
                        continue
                    fargs = fn.get("arguments", {})
                    if isinstance(fargs, str):
                        try:
                            fargs = json.loads(fargs)
                        except Exception:
                            fargs = {"query": question}
                    tool_calls_made.append({"name": fname, "args": fargs})
                    tool_out = self.tools.execute_tool(fname, fargs)
                    messages.append({
                        "role": "tool",
                        "tool_name": fname,
                        "content": tool_out
                    })
                if not tool_calls_made:
                    return self.answer_locally(question)
                # Turn 2: LLM produces final answer with retrieved context
                final_res = self.run_ollama_chat(messages)
                final_msg = final_res.get("message", {})
                answer_text = final_msg.get("content", "")
                total_prompt_tokens += final_res.get("prompt_eval_count", estimate_tokens(json.dumps(messages)))
                total_completion_tokens += final_res.get("eval_count", estimate_tokens(answer_text))
                if not answer_text.strip():
                    return self.answer_locally(question)

                latency = round(time.time() - start_time, 3)
                return {
                    "mode": "repomemory",
                    "answer": answer_text,
                    "tool_calls": tool_calls_made,
                    "prompt_tokens": total_prompt_tokens,
                    "completion_tokens": total_completion_tokens,
                    "total_tokens": total_prompt_tokens + total_completion_tokens,
                    "latency_sec": latency,
                    "backend": "ollama"
                }
            except Exception as exc:
                print(f"Ollama query failed, using local retrieval ({exc})", file=sys.stderr)

        return self.answer_locally(question)

    def answer_locally(self, question: str) -> Dict[str, Any]:
        """Retrieve evidence without invoking Ollama or any write tools."""
        start_time = time.time()
        total_prompt_tokens = estimate_tokens(question)
        tool_calls_made = []

        # 1. Search code & decisions directly
        code_results = self.tools.search_code(question, k=4)
        dec_results = self.tools.recall_decisions(question, k=2)

        retrieved_context = []
        if code_results:
            formatted_code = self.tools.format_tool_result("search_code", code_results)
            retrieved_context.append(f"### Retrieved Code Chunks:\n{formatted_code}")
            tool_calls_made.append({"name": "search_code", "args": {"query": question, "k": 4}})

        if dec_results:
            formatted_dec = self.tools.format_tool_result("recall_decisions", dec_results)
            retrieved_context.append(f"### Retrieved Commits & Decisions:\n{formatted_dec}")
            tool_calls_made.append({"name": "recall_decisions", "args": {"query": question, "k": 2}})

        context_str = "\n\n".join(retrieved_context)
        context_tokens = estimate_tokens(context_str)
        total_prompt_tokens += context_tokens

        # Construct synthesised response based on retrieved excerpts
        answer_lines = []
        if code_results:
            best_chunk = code_results[0]
            answer_lines.append(f"Found relevant implementation in **{best_chunk['file_path']}** (lines {best_chunk['start_line']}-{best_chunk['end_line']})")
            if best_chunk.get("symbol_name"):
                answer_lines.append(f"Symbol: `{best_chunk['symbol_name']}` ({best_chunk.get('chunk_type', 'code')})")
            answer_lines.append(f"\n```\n{best_chunk['text']}\n```")

            if len(code_results) > 1:
                other_locs = [f"{c['file_path']}:{c['start_line']}-{c['end_line']}" for c in code_results[1:3]]
                answer_lines.append(f"\nOther relevant locations: {', '.join(other_locs)}")

        if dec_results:
            answer_lines.append("\n**Architectural Context & Rationale:**")
            for d in dec_results[:2]:
                title = d.get('title') or d.get('subject') or 'Note'
                answer_lines.append(f"- **{title}**: {d['text'].strip()[:300]}")

        if not answer_lines:
            synth_answer = "No matching code or documentation found in the index for this query."
        else:
            synth_answer = "\n".join(answer_lines)

        total_completion_tokens = estimate_tokens(synth_answer)
        latency = round(time.time() - start_time, 3)

        return {
            "mode": "repomemory",
            "answer": synth_answer,
            "tool_calls": tool_calls_made,
            "prompt_tokens": total_prompt_tokens,
            "completion_tokens": total_completion_tokens,
            "total_tokens": total_prompt_tokens + total_completion_tokens,
            "latency_sec": latency,
            "backend": "local_retrieval"
        }

    def answer_with_baseline(self, question: str) -> Dict[str, Any]:
        """
        Naive Baseline Mode:
        Dumps entire repo files directly into the prompt context.
        """
        start_time = time.time()
        file_dump = self.get_repo_all_code_dump()
        system_prompt = "You are a coding assistant. Answer questions based on the provided repository files."
        full_user_prompt = f"Repository Contents:\n{file_dump}\n\nQuestion: {question}"

        prompt_tokens = estimate_tokens(system_prompt) + estimate_tokens(full_user_prompt)
        completion_tokens = 0
        answer_text = ""

        if self.check_ollama():
            try:
                messages = [
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": full_user_prompt}
                ]
                res = self.run_ollama_chat(messages)
                msg = res.get("message", {})
                answer_text = msg.get("content", "")
                prompt_tokens = res.get("prompt_eval_count", prompt_tokens)
                completion_tokens = res.get("eval_count", estimate_tokens(answer_text))
                latency = round(time.time() - start_time, 3)
                return {
                    "mode": "baseline",
                    "answer": answer_text,
                    "prompt_tokens": prompt_tokens,
                    "completion_tokens": completion_tokens,
                    "total_tokens": prompt_tokens + completion_tokens,
                    "latency_sec": latency,
                    "backend": "ollama"
                }
            except Exception:
                pass

        # Standalone deterministic baseline without RepoMemory:
        # Simulates a naive unindexed monolithic file dump scan without AST parsing or vector retrieval.
        keywords = [
            w.strip("?,.'\"();:") for w in question.lower().split()
            if len(w.strip("?,.'\"();:")) > 2 and w.lower() not in {
                "where", "what", "which", "how", "does", "implemented", "with",
                "from", "this", "that", "the", "and", "why", "did", "are"
            }
        ]

        # Scan through the raw monolithic file dump for occurrences
        dump_matches = []
        for line in file_dump.splitlines():
            line_clean = line.strip()
            if line_clean.startswith("=== FILE:") or line_clean.startswith("def ") or line_clean.startswith("class ") or line_clean.startswith("## "):
                if any(kw in line_clean.lower() for kw in keywords):
                    dump_matches.append(line_clean)
                    if len(dump_matches) >= 6:
                        break

        answer_lines = [
            f"[Naive Baseline - Monolithic Context Dump ({len(file_dump):,} chars, ~{prompt_tokens:,} tokens)]",
            "Eligible files were concatenated up to the character limit.",
        ]
        if dump_matches:
            answer_lines.append("\nUnindexed matches spotted in raw monolithic dump:")
            for m in dump_matches:
                answer_lines.append(f"  * {m}")
        else:
            answer_lines.append("\nNo keyword matches in the scanned headers.")

        answer_text = "\n".join(answer_lines)
        completion_tokens = estimate_tokens(answer_text)
        latency = round(time.time() - start_time, 3)

        return {
            "mode": "baseline",
            "answer": answer_text,
            "prompt_tokens": prompt_tokens,
            "completion_tokens": completion_tokens,
            "total_tokens": prompt_tokens + completion_tokens,
            "latency_sec": latency,
            "backend": "local_baseline"
        }

    def compare_query(self, question: str) -> Dict[str, Any]:
        """
        Compare output WITH our project (RepoMemory) vs WITHOUT our project (Baseline).
        Computes side-by-side answers, token savings, and latency metrics.
        """
        res_mem = self.answer_with_memory(question)
        res_base = self.answer_with_baseline(question)

        prompt_savings_pct = (
            (res_base["prompt_tokens"] - res_mem["prompt_tokens"])
            / max(1, res_base["prompt_tokens"])
        ) * 100.0
        total_savings_pct = (
            (res_base["total_tokens"] - res_mem["total_tokens"])
            / max(1, res_base["total_tokens"])
        ) * 100.0
        token_reduction = res_base["prompt_tokens"] - res_mem["prompt_tokens"]
        latency_diff_sec = round(res_mem["latency_sec"] - res_base["latency_sec"], 3)

        return {
            "mode": "compare",
            "question": question,
            "repomemory": res_mem,
            "baseline": res_base,
            "prompt_savings_pct": round(prompt_savings_pct, 1),
            "total_savings_pct": round(total_savings_pct, 1),
            "token_reduction": token_reduction,
            "latency_diff_sec": latency_diff_sec,
        }

    def run_query(self, question: str, mode: str = "compare") -> Dict[str, Any]:
        """Run a query in 'compare' (or 'both'), 'repomemory', or 'baseline' mode."""
        if mode in ["compare", "both"]:
            return self.compare_query(question)
        elif mode == "repomemory":
            return self.answer_with_memory(question)
        elif mode == "baseline":
            return self.answer_with_baseline(question)
        else:
            raise ValueError(f"Unknown mode: {mode}. Must be 'compare', 'both', 'repomemory', or 'baseline'.")


def format_comparison_display(cmp_res: Dict[str, Any], repo_path: str = ".") -> str:
    """Format a side-by-side terminal comparison of output with and without RepoMemory."""
    q = cmp_res["question"]
    mem = cmp_res["repomemory"]
    base = cmp_res["baseline"]
    savings = cmp_res["prompt_savings_pct"]
    total_savings = cmp_res["total_savings_pct"]
    lat_diff = cmp_res["latency_diff_sec"]

    return "\n".join([
        f"Question: {q}",
        f"Repository: {os.path.abspath(repo_path)}",
        "Local token counts are estimates. Negative savings mean retrieval used more tokens.",
        f"RepoMemory ({mem['backend']}) | {mem['prompt_tokens']} prompt tokens | {mem['total_tokens']} total | {mem['latency_sec']}s",
        mem["answer"],
        f"Baseline ({base['backend']}) | {base['prompt_tokens']} prompt tokens | {base['total_tokens']} total | {base['latency_sec']}s",
        base["answer"],
        f"Prompt savings {savings:.1f}% | Total savings {total_savings:.1f}% | Latency difference {lat_diff:+}s",
    ])


def main():
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(errors="backslashreplace")
    parser = argparse.ArgumentParser(description="RepoMemory Coding Agent Runner")
    parser.add_argument("query", help="Question or query about the codebase")
    add_index_arguments(parser)
    parser.add_argument("--no-ollama", action="store_true", help="Use retrieval only and skip the Ollama connection")
    parser.add_argument("--mode", choices=["compare", "both", "repomemory", "baseline"], default="compare",
                        help="Execution mode: 'compare' (default: side-by-side comparison with vs without our project), 'repomemory' (with our project), 'baseline' (without our project)")
    parser.add_argument("--model", default="qwen2.5-coder:7b-instruct", help="Ollama model name")
    args = parser.parse_args()

    agent = CodingAgent(repo_path=args.repo, db_path=args.db, model=args.model, backend=args.backend,
                        offline=args.no_ollama, workers=args.workers)
    print(f"Ollama connected: {agent.check_ollama()}")
    print("Local token counts are estimates.")

    if args.mode in ["compare", "both"]:
        cmp_res = agent.compare_query(args.query)
        print(format_comparison_display(cmp_res, repo_path=args.repo))
    elif args.mode == "repomemory":
        print("\n=== [Mode: RepoMemory Tool Retrieval (WITH Our Project)] ===")
        res_mem = agent.run_query(args.query, mode="repomemory")
        print(f"Backend: {res_mem['backend']}")
        print(f"Tool calls: {json.dumps(res_mem.get('tool_calls', []))}")
        print(f"Prompt Tokens: {res_mem['prompt_tokens']}")
        print(f"Completion Tokens: {res_mem['completion_tokens']}")
        print(f"Total Tokens: {res_mem['total_tokens']}")
        print(f"Latency: {res_mem['latency_sec']}s")
        print("\n--- Answer ---")
        print(res_mem['answer'])
        print("--------------\n")
    elif args.mode == "baseline":
        print("\n=== [Mode: Naive Whole-File Dump Baseline (WITHOUT Our Project)] ===")
        res_base = agent.run_query(args.query, mode="baseline")
        print(f"Prompt Tokens: {res_base['prompt_tokens']}")
        print(f"Completion Tokens: {res_base['completion_tokens']}")
        print(f"Total Tokens: {res_base['total_tokens']}")
        print(f"Latency: {res_base['latency_sec']}s")
        print("\n--- Answer ---")
        print(res_base['answer'])
        print("--------------\n")


if __name__ == "__main__":
    main()

