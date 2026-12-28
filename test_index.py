"""Fast tests for the default installation. No model service or network needed."""

import os
import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from benchmark import evaluate_correctness
from repomemory.agent import CodingAgent
from repomemory.tools import RepoMemoryTools


class IndexTest(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)
        self.repo = self.root / "project"
        self.repo.mkdir()
        self.memory = RepoMemoryTools(self.repo)

    def write(self, path, text):
        target = self.repo / path
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(text, encoding="utf-8")
        return target

    def test_python_coverage_and_ranges(self):
        self.write("tax.py", "def old(): pass\nREGION = 'uk'\nclass Billing:\n"
                   "    @staticmethod\n    async def calculate_tax():\n        return 1\nFINISHED = True\n")
        hit = self.memory.search_locations("calculate_tax", 1)[0]
        self.assertEqual(hit["symbol_name"], "Billing.calculate_tax")
        self.assertEqual((hit["start_line"], hit["end_line"]), (4, 6))
        self.assertNotIn("text", hit)
        self.assertIn("REGION", self.memory.search_code("region")[0]["text"])
        self.assertEqual(self.memory.search_code("finished")[0]["start_line"], 7)

    def test_ignores_binary_and_baseline(self):
        self.write(".gitignore", "private/\n*.tmp\nREADME.md\n")
        self.write("src/.gitignore", "local.ts\n")
        self.write(".repomemoryignore", "plans.py\n")
        for name in ("private/tax.py", "other.tmp", "README.md", "src/local.ts", "plans.py",
                     ".env", "key.pem", "sample.json"):
            self.write(name, "excluded")
        self.write("test.py", "\0excluded")
        self.write("src/main.ts", "export function calculateTax() {}\n")
        self.assertEqual(self.memory.walk_repo_files(), ["src/main.ts"])
        self.assertEqual(self.memory.search_locations("calculate tax", 1)[0]["file_path"], "src/main.ts")
        self.assertEqual(self.memory.recall_decisions("excluded"), [])
        self.assertNotIn("excluded", CodingAgent(self.repo).get_repo_all_code_dump())

    def test_reuse_and_refresh(self):
        path = self.write("example.py", "def original(): pass")
        self.assertEqual(self.memory.index_repo()["files_indexed"], 1)
        self.assertEqual(self.memory.index_repo()["files_skipped"], 1)
        self.assertEqual(self.memory.index_repo(force=True)["files_indexed"], 1)
        path.write_text("def updated(): pass")
        reopened = RepoMemoryTools(self.repo)
        self.assertFalse(reopened.search_code("original"))
        self.assertEqual(reopened.search_code("updated")[0]["symbol_name"], "updated")
        path.unlink()
        reopened.index_repo()
        self.assertEqual(reopened.search_code("updated"), [])

    def test_dedicated_cache(self):
        other = self.root / "second"
        other.mkdir()
        self.memory.index_repo()
        with self.assertRaisesRegex(ValueError, "another repository"):
            RepoMemoryTools(other, db_path=self.memory.db_path).index_repo(force=True)

    def test_note_guard_and_refresh(self):
        self.write(".repomemoryignore", "DECISIONS.md\n")
        with self.assertRaises(ValueError):
            self.memory.save_note("Hidden")
        self.assertFalse((self.repo / "DECISIONS.md").exists())
        self.write(".repomemoryignore", "")
        self.memory.save_note("Rates apply regionally.", "Tax")
        self.memory.save_note("Use euros.", "Currency")
        self.assertEqual(len(self.memory.recall_decisions("tax")), 1)
        self.assertEqual(self.memory.recall_decisions("euros")[0]["title"], "Currency")

    def test_linked_notes(self):
        outside = self.root / "outside.md"
        outside.write_text("do not change")
        try:
            os.link(outside, self.repo / "DECISIONS.md")
        except OSError:
            self.skipTest("Hard links unavailable")
        with self.assertRaises(ValueError):
            self.memory.save_note("new note")
        self.assertEqual(outside.read_text(), "do not change")

    def test_git_history_refresh(self):
        (self.repo / ".git").mkdir()
        log = "abc123\0Author\x002024-01-01\0Handle refunds\0Reason\0"
        with patch("subprocess.run", return_value=subprocess.CompletedProcess([], 0, stdout=log)):
            self.assertEqual(self.memory.index_repo()["commits_indexed"], 1)
            self.assertEqual(self.memory.recall_decisions("refunds")[0]["subject"], "Handle refunds")
        with patch("subprocess.run", return_value=subprocess.CompletedProcess([], 0, stdout="")):
            self.memory.index_repo()
            self.assertFalse(self.memory.recall_decisions("refunds"))

    def test_ollama_cannot_write_notes(self):
        agent = CodingAgent(self.repo)
        call = {"function": {"name": "save_note", "arguments": {"text": "unexpected"}}}
        with patch.object(agent, "check_ollama", return_value=True), patch.object(
            agent, "run_ollama_chat", return_value={"message": {"tool_calls": [call]}}
        ) as chat:
            agent.answer_with_memory("find tax")
            self.assertNotIn("save_note", [t["function"]["name"] for t in chat.call_args.kwargs["tools"]])
        self.assertFalse((self.repo / "DECISIONS.md").exists())

    def test_keyword_threshold(self):
        self.assertFalse(evaluate_correctness("one", {"keywords": ["one", "two", "three"]}))
        self.assertTrue(evaluate_correctness("one two", {"keywords": ["one", "two", "three"]}))
