"""Integration test using a real stdio client, a local index and a temporary repository."""

import asyncio
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client

from repomemory.indexer import PARALLEL_MIN_FILES, RepoIndexer


class GitInputTest(unittest.TestCase):
    def test_git_does_not_share_mcp_input(self):
        with tempfile.TemporaryDirectory() as directory:
            (Path(directory) / ".git").mkdir()
            indexer = RepoIndexer(directory)
            with patch("subprocess.run") as run:
                run.return_value.stdout = ""
                self.assertEqual(indexer.git_commits(), [])
                self.assertEqual(run.call_args.kwargs["stdin"], subprocess.DEVNULL)


class RepositoryServerTest(unittest.IsolatedAsyncioTestCase):
    async def test_question_and_updates(self):
        with tempfile.TemporaryDirectory() as directory:
            repo = Path(directory)
            code = repo / "billing.py"
            code.write_text("def calculate_tax(price):\n    return price * 0.2\n")
            server = StdioServerParameters(
                command=sys.executable,
                args=["-I", "-m", "repomemory.mcp_server", "--repo", directory, "--allow-notes",
                      "--backend", os.environ.get("TEST_BACKEND", "keyword")],
                env={key: os.environ[key] for key in ("HF_HUB_OFFLINE", "ANONYMIZED_TELEMETRY")
                     if key in os.environ},
                cwd=directory,
            )
            async with stdio_client(server) as streams, ClientSession(*streams) as client:
                await client.initialize()
                tools = await client.list_tools()
                self.assertTrue({
                    "index_repository", "ask_repository", "search_code",
                    "recall_decisions", "save_note",
                }.issubset({tool.name for tool in tools.tools}))

                async def call(name, **args):
                    response = await client.call_tool(name, args)
                    self.assertFalse(response.isError, response.content)
                    if name in {"ask_repository", "search_code", "recall_decisions"}:
                        self.assertIsNone(response.structuredContent)
                        self.assertEqual(len(response.content), 1)
                    return "\n".join(item.text for item in response.content)

                for args in [{"query": "  "}, {"query": "tax", "k": 0}, {"query": "tax", "k": 21}]:
                    self.assertTrue((await client.call_tool("search_code", args)).isError)
                answer = await call("ask_repository", question="How is tax calculated?")
                self.assertEqual(answer, "billing.py:1-2 calculate_tax")
                self.assertEqual(await call("search_code", query="tax"), answer)
                notes = repo / "DECISIONS.md"
                self.assertFalse(notes.exists())
                await call("save_note", title="Tax", text="Use regional rates.")
                self.assertEqual(await call("recall_decisions", query="tax"), "DECISIONS.md:3-4 Tax")
                self.assertIn("regional", await call("recall_decisions", query="tax", include_text=True))
                self.assertEqual(await call("ask_repository", question="tax"), answer)
                notes.write_text("## Tax\nUse national rates.\n")
                code.unlink()
                await call("index_repository")
                self.assertEqual(await call("recall_decisions", query="tax"), "DECISIONS.md:1-2 Tax")
                result = await call("recall_decisions", query="tax", include_text=True)
                self.assertIn("national", result)
                self.assertNotIn("regional", result)
                self.assertNotIn("billing.py", await call("search_code", query="tax"))
                notes.unlink()
                await call("index_repository")
                self.assertEqual(await call("recall_decisions", query="tax"), "No indexed decisions.")

    async def test_default_generated_config(self):
        import json
        import tomllib

        with tempfile.TemporaryDirectory(prefix="repo with spaces ") as directory:
            repo = Path(directory)
            (repo / "src").mkdir()
            (repo / "src" / "pay.ts").write_text("export function calculateTax() {}\n")
            for i in range(PARALLEL_MIN_FILES):
                (repo / "src" / f"item{i}.ts").write_text(f"class Item{i} {{}}")
            (repo / "ignored.py").write_text("calculate_tax = 'private'\n")
            (repo / ".gitignore").write_text("ignored.py\n")

            def config(client):
                result = subprocess.run(
                    [sys.executable, "-I", "-m", "repomemory.mcp_server", "--repo", ".",
                     "--workers", "2", "--print-config", client],
                    cwd=repo, capture_output=True, text=True, check=True,
                )
                if client == "codex":
                    return tomllib.loads(result.stdout)["mcp_servers"]["repomemory"]
                return json.loads(result.stdout)["servers" if client == "vscode" else "mcpServers"]["repomemory"]

            entry = config("codex")
            self.assertEqual(entry["tool_timeout_sec"], 600)
            self.assertEqual(entry["args"][-2:], ["--workers", "2"])
            for client_name in ("cursor", "claude", "vscode"):
                self.assertEqual(config(client_name)["args"], entry["args"])
            server = StdioServerParameters(command=entry["command"], args=entry["args"])
            async with stdio_client(server) as streams, ClientSession(*streams) as client:
                await client.initialize()
                tools = {tool.name: tool for tool in (await client.list_tools()).tools}
                self.assertEqual(set(tools), {"index_repository", "ask_repository", "search_code", "recall_decisions"})
                self.assertTrue(tools["search_code"].annotations.readOnlyHint)
                self.assertTrue((await client.call_tool("save_note", {"text": "do not create"})).isError)
                self.assertFalse((repo / "DECISIONS.md").exists())
                answer = await asyncio.wait_for(
                    client.call_tool("search_code", {"query": "calculateTax"}), timeout=30)
                self.assertEqual(answer.content[0].text, "src/pay.ts:1-1 calculateTax")
                again = await client.call_tool("search_code", {"query": "Item57"})
                self.assertEqual(again.content[0].text, "src/item57.ts:1-1 Item57")
                self.assertFalse((repo / "DECISIONS.md").exists())
