"""
RepoMemory Tools: Retrieval and memory management for coding agents.
Provides search_code, recall_decisions, and save_note with Ollama-compatible tool schemas.
"""

import datetime
from pathlib import Path
from typing import Any, Dict, Optional

from .indexer import MAX_BYTES, RepoIndexer, ignore_spec, linked


class RepoMemoryTools(RepoIndexer):
    """Retrieve compact references or detailed evidence from the same index."""

    def _search(self, query, k, *, decisions, detailed):
        if not query.strip() or k < 1:
            raise ValueError("Provide a non-empty query and a positive k.")
        if not self.ready:
            self.index_repo()
        return self.store.search(query, k, "knowledge" if decisions else "code", detailed)

    def search_locations(self, query: str, k: int, *, decisions: bool = False):
        """Return only references for coding agents."""
        return self._search(query, k, decisions=decisions, detailed=False)

    def search_code(self, query: str, k: int = 5):
        """Return ranked chunks with paths, lines, scores and source text."""
        return self._search(query, k, decisions=False, detailed=True)

    def recall_decisions(self, query: str, k: int = 3):
        """Return ranked documentation sections and commit messages."""
        return self._search(query, k, decisions=True, detailed=True)

    def save_note(self, text: str, title: Optional[str] = None) -> Dict[str, str]:
        """Append to the source of truth, then refresh through the normal indexer."""
        if not text.strip():
            raise ValueError("Note text cannot be empty.")
        title = " ".join((title or "").split()) or f"Decision Note ({datetime.date.today().isoformat()})"
        root = Path(self.repo_path)
        path = root / "DECISIONS.md"
        if linked(path) or (path.exists() and (not path.is_file() or path.stat().st_nlink > 1)):
            raise ValueError("DECISIONS.md must be an unlinked regular file.")
        if any(ignore_spec(root / name).match_file(path.name) for name in (".gitignore", ".repomemoryignore")):
            raise ValueError("DECISIONS.md is excluded from indexing.")
        if not self.ready:
            self.index_repo()
        entry = f"\n\n## {title}\n{text.strip()}\n"
        raw = entry.encode("utf-8")
        if len(raw) + (path.stat().st_size if path.exists() else 0) > MAX_BYTES:
            raise ValueError("This note would exceed the 500 KiB file limit.")
        with path.open("a+b") as stream:
            stream.seek(0)
            previous = stream.read().decode("utf-8-sig")
            if "\x00" in previous:
                raise ValueError("DECISIONS.md contains binary data.")
            start = previous.count("\n") + 3
            stream.write(raw)
        try:
            self.index_repo()
        except Exception as exc:
            raise RuntimeError("Note saved to DECISIONS.md. Refresh the index before searching. Do not append again.") from exc
        return {"status": "success", "message": f"Saved {title} to DECISIONS.md.",
                "note_id": f"DECISIONS.md:{start}"}

    def format_tool_result(self, tool_name: str, result: Any) -> str:
        """Format Python tool result as clean, token-efficient text for LLM message history."""
        if tool_name == "search_code":
            if not result:
                return "No matching code chunks found."
            chunks_str = []
            for idx, r in enumerate(result, 1):
                sym = f" ({r['chunk_type']} {r['symbol_name']})" if r.get("symbol_name") else ""
                header = f"--- [Result {idx}] {r['file_path']}:{r['start_line']}-{r['end_line']}{sym} (relevance: {r['score']}) ---"
                chunks_str.append(f"{header}\n{r['text']}")
            return "\n\n".join(chunks_str)

        elif tool_name == "recall_decisions":
            if not result:
                return "No matching decisions or commit notes found."
            notes_str = []
            for idx, r in enumerate(result, 1):
                source = r.get("source_type", "doc")
                if source == "commit":
                    hdr = f"--- [Commit] {r.get('subject')} by {r.get('author')} ({r.get('date')}) ---"
                else:
                    hdr = f"--- [Decision Note] {r.get('file_name')} - {r.get('title')} ---"
                notes_str.append(f"{hdr}\n{r['text']}")
            return "\n\n".join(notes_str)

        elif tool_name == "save_note":
            return result.get("message", "Note saved.")

        return str(result)

    def execute_tool(self, name: str, args: Dict[str, Any]) -> str:
        """Execute a tool by name and return string representation for LLM."""
        if name == "search_code":
            query = args.get("query", "")
            k = int(args.get("k", 5))
            res = self.search_code(query, k=k)
            return self.format_tool_result(name, res)
        elif name == "recall_decisions":
            query = args.get("query", "")
            k = int(args.get("k", 3))
            res = self.recall_decisions(query, k=k)
            return self.format_tool_result(name, res)
        elif name == "save_note":
            text = args.get("text", "")
            title = args.get("title")
            res = self.save_note(text, title=title)
            return self.format_tool_result(name, res)
        else:
            return f"Unknown tool: {name}"


# Ollama-compatible JSON Tool Schemas
OLLAMA_TOOL_SCHEMAS = [
    {
        "type": "function",
        "function": {
            "name": "search_code",
            "description": "Ranked code search across the indexed repository. Retrieves top code chunks with file paths and line ranges.",
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {
                        "type": "string",
                        "description": "Search query describing code functionality, function names, classes, or patterns (e.g. 'ast parsing function' or 'how is chunking handled?')"
                    },
                    "k": {
                        "type": "integer",
                        "description": "Number of relevant chunks to retrieve (default: 5)"
                    }
                },
                "required": ["query"]
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "recall_decisions",
            "description": "Search commit messages and architectural decision notes (DECISIONS.md) to understand why things were built or how design evolved.",
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {
                        "type": "string",
                        "description": "Query about past decisions, architecture rationale, or commit history."
                    },
                    "k": {
                        "type": "integer",
                        "description": "Number of entries to retrieve (default: 3)"
                    }
                },
                "required": ["query"]
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "save_note",
            "description": "Record a new architecture decision or note to DECISIONS.md and immediately index it into memory.",
            "parameters": {
                "type": "object",
                "properties": {
                    "text": {
                        "type": "string",
                        "description": "The decision content, trade-offs, or note to record."
                    },
                    "title": {
                        "type": "string",
                        "description": "Short title for the note."
                    }
                },
                "required": ["text"]
            }
        }
    }
]


if __name__ == "__main__":
    import sys
    print("Testing RepoMemoryTools schemas...")
    print(f"Loaded {len(OLLAMA_TOOL_SCHEMAS)} tool definitions.")
    for tool in OLLAMA_TOOL_SCHEMAS:
        fn = tool["function"]
        print(f" - {fn['name']}: {fn['description'][:60]}...")
    print("RepoMemoryTools module ready.")
