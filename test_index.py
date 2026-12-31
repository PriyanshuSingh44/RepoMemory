"""Fast tests for the default installation. No model service or network needed."""

import os
import sqlite3
import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from benchmark import evaluate_correctness
from benchmarks.index_timing import elapsed, profile
from benchmarks.recovery import score as recovery_score
from repomemory.agent import CodingAgent
from repomemory.indexer import compute_sha256
from repomemory.storage import body_owner, implementation_match, words
from repomemory.tools import RepoMemoryTools


class RecoveryTest(unittest.TestCase):
    def test_retry_counts_duplicate_location_once_and_both_replies(self):
        files = {"app.py": ["start", "needle", "end"], "wrong.py": ["unrelated"]}
        one = "wrong.py:1-1 example"
        three = one + "\napp.py:1-3 target"
        row = recovery_score(("app.py", 2, "needle", "question"), one, three, files, len)
        self.assertEqual(row["verify"], len("start\nneedle\nend"))
        self.assertEqual(row["retry"]["reply"], len(one) + len(three))
        self.assertEqual(row["retry"]["wrong"], len("unrelated"))
        self.assertEqual(row["retry"]["fallback"], 0)
        self.assertEqual(row["single"]["fallback"] + row["verify"], row["text"])
        self.assertEqual(row["retry"]["total"], len(one) + row["direct"]["total"])

    def test_text_refinement_and_first_hit_skip(self):
        files = {"a.py": ["needle"] * 12}
        row = recovery_score(("a.py", 12, "needle", "question"), "a.py:12-12", "No matching code.",
                             files, len)
        self.assertFalse(row["text_hit"])
        self.assertEqual(row["retry"], row["single"])
        self.assertEqual(row["direct"]["total"], row["text"] + len("No matching code."))
        expected = "\n".join(f"a.py:{n}:needle" for n in range(1, 11))
        self.assertEqual(row["text"], len(expected) + len("a.py:12:needle") + row["verify"])


class TimingTest(unittest.TestCase):
    def test_sleep_is_separate_from_cpu_and_elapsed_time(self):
        result = elapsed((10, 1, 4), (110, 8, 34))
        self.assertEqual(result, dict(elapsed_s=100, cpu_s=7, awake_s=30, suspended_s=70))
        self.assertEqual(elapsed((10, 1, 4), (11, 2, 4.99))["suspended_s"], 0)
        unavailable = elapsed((10, 1, None), (11, 2, None))
        self.assertIsNone(unavailable["awake_s"])
        self.assertIsNone(unavailable["suspended_s"])

    def test_fresh_builds_keep_project_untouched_and_detect_changes(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            for n in range(5):
                (root / f"file{n}.py").write_text(f"x = {n}")
            first = profile(root, 2)
            self.assertEqual(first["indexed"]["files_indexed"], 2)
            self.assertAlmostEqual(sum(first["stages_s"].values()), first["elapsed_s"])
            repeat = profile(root, 2)
            self.assertEqual(first["corpus"], repeat["corpus"])
            self.assertEqual(first["records"], repeat["records"])
            (root / "file0.py").write_text("x = 100")
            self.assertNotEqual(first["corpus"], profile(root, 2)["corpus"])
            self.assertFalse((root / ".repomemory_db").exists())

    def test_worker_results_reach_the_ordered_writer(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            for n in range(12):
                (root / f"item{n}.ts").write_text(f"class Item{n} {{}}")
            with patch("repomemory.indexer.PARALLEL_MIN_FILES", 1):
                result = profile(root, workers=2)
            self.assertEqual(result["parallel_files"], 12)
            self.assertEqual(result["records"], profile(root, workers=1)["records"])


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

    def test_identifier_boundaries_keep_digits_acronyms_and_unicode(self):
        self.assertEqual(words("fetchHTTPServer/v2API_key.Ångström 測試 fooABCd"),
                         ["fetch", "http", "server", "v2", "api", "key", "ångström", "測試", "foo", "ab", "cd"])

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

    def test_typescript_declarations_and_references(self):
        self.write("test/accountStore.test.ts", "class AccountStore {}\n")
        self.write("api.d.ts", "export declare class AccountStore {}\n")
        self.write("a.ts", "// class AccountStore {}\nconst x = 'class AccountStore';\n"
                   + "new AccountStore();\n" * 80)
        self.write("src/accountStore.ts", "\n" * 45 + "export class AccountStore {\n"
                   "  async updateBalance() { return 1; }\n}\n"
                   + "const code = 'extra marker';\n" * 55)
        for query in ("AccountStore", "Where is AccountStore defined?", "account store"):
            result = self.memory.search_locations(query, 1)[0]
            self.assertEqual(result["symbol_name"], "AccountStore")
            self.assertEqual(result["file_path"], "src/accountStore.ts")
            self.assertLessEqual(result["start_line"], 46)
            self.assertGreaterEqual(result["end_line"], 46)
            self.assertNotIn("declarations", result)
            self.assertNotIn("text", result)
        for query in ("AccountStore.updateBalance", "updateBalance"):
            hit = self.memory.search_code(query, 1)[0]
            self.assertEqual(hit["symbol_name"], "AccountStore.updateBalance")
            self.assertEqual(hit["chunk_type"], "method")
            self.assertIn("async updateBalance", hit["text"])
        self.assertTrue(self.memory.search_locations("marker", 1))

    def test_duplicate_declarations_respect_package_context(self):
        main = "src/runtime/common/resources.ts"
        plugin = "plugins/aurora/src/resourcePool.ts"
        self.write(main, "export class ResourcePool { acquire() {} }\n" + "// more context\n" * 30)
        self.write(plugin, "export class ResourcePool { acquire() {} }\n")
        self.write("plugins/other/src/resourcePool.ts", "export class ResourcePool {}")
        for query, expected in [
            ("ResourcePool", main),
            ("ResourcePool.acquire", main),
            ("Where is ResourcePool defined in the aurora plugin?", plugin),
            ("Where does the aurora plugin define ResourcePool.acquire?", plugin),
            ("ResourcePool in runtime", main),
        ]:
            with self.subTest(query=query):
                hits = self.memory.search_locations(query, 3)
                self.assertEqual(hits[0]["file_path"], expected)
                self.assertEqual(self.memory.search_locations(query, 1), hits[:1])
                self.assertIn(main, [hit["file_path"] for hit in hits])

    def test_same_symbol_in_two_python_packages(self):
        self.write("src/queues.py", "class Queue:\n    pass\n")
        self.write("connectors/north/src/queues.py", "class Queue:\n    pass\n")
        self.assertEqual(self.memory.search_locations("Queue", 1)[0]["file_path"], "src/queues.py")
        hit = self.memory.search_locations("Where is Queue in north?", 1)[0]
        self.assertEqual(hit["file_path"], "connectors/north/src/queues.py")
        hit = self.memory.search_locations("Queue in north", 1)[0]
        self.assertEqual(hit["file_path"], "connectors/north/src/queues.py")

    def test_preserve_exact_spelling_with_normalized_duplicates(self):
        self.write("src/messages.ts", "class Xml {}\nclass XML {}\n")
        for name in ("XML", "Xml"):
            hit = self.memory.search_locations(name, 1)[0]
            self.assertEqual(hit["symbol_name"], name)
        self.assertTrue(self.memory.search_locations("xml", 1))

    def test_phrase_and_inflected_names(self):
        self.write("src/records.ts", "class FileCatalog {}\nclass InvoiceStore {}\n")
        self.write("src/other.ts", "class CatalogFileImporter {}\nclass StoreOptions {}\n")
        for query, name in [("Where is the file catalog defined?", "FileCatalog"),
                            ("Which class stores invoices?", "InvoiceStore")]:
            with self.subTest(query=query):
                self.assertEqual(self.memory.search_locations(query, 1)[0]["symbol_name"], name)

    def test_capitalized_context_is_not_always_a_symbol_request(self):
        self.write("transport.ts", "export class Transport {}")
        self.write("retry.ts", "export class RetryManager {}")
        for query, expected in [
            ("Transport", "Transport"),
            ("Where is Transport defined?", "Transport"),
            ("Which component in Transport manages retries?", "RetryManager"),
        ]:
            with self.subTest(query=query):
                first = self.memory.search_locations(query, 1)[0]
                self.assertEqual(first["symbol_name"], expected)
                self.assertEqual(first, self.memory.search_locations(query, 3)[0])
                self.assertNotIn("text", first)

    def test_compounds_rank_as_one_concept(self):
        self.write("src/web.ts", "class WebManager {}")
        self.write("src/socket.ts", "class WebsocketManager {}")
        hit = self.memory.search_locations("Which manager handles WebSocket connections?", 1)[0]
        self.assertEqual(hit["symbol_name"], "WebsocketManager")

    def test_behavior_and_explicit_type_queries(self):
        self.write("src/archive.ts", "enum ArchiveDownloadSetting { Always }\n")
        self.write("src/download.ts", "class ArchiveDownloader {}\n")
        for query, expected in [
            ("What downloads archives?", "ArchiveDownloader"),
            ("ArchiveDownloadSetting", "ArchiveDownloadSetting"),
            ("Which enum controls archive downloads?", "ArchiveDownloadSetting"),
        ]:
            with self.subTest(query=query):
                self.assertEqual(self.memory.search_locations(query, 1)[0]["symbol_name"], expected)

    def test_three_word_phrase_beats_extra_context_word(self):
        self.write("src/cartItemView.ts", "class CartItemView {}")
        self.write("src/sharedCartItemWithProductListView.ts",
                   "class SharedCartItemWithProductListView {}")
        hit = self.memory.search_locations("Where is the cart item view for products?", 1)[0]
        self.assertEqual(hit["symbol_name"], "CartItemView")

    def test_loose_verb_overlap_is_a_hint(self):
        self.write("src/dispatchService.ts", "class DispatchService {}")
        self.write("src/parcelManagedSettingsService.ts", "class ParcelManagedSettingsService {}")
        hit = self.memory.search_locations("Which service manages parcel dispatch?", 1)[0]
        self.assertEqual(hit["symbol_name"], "DispatchService")

    def test_behavior_finds_later_implementation_window(self):
        self.write("catalog.py", "class Invoice: pass\n")
        self.write("jobs.py", "def run():\n" + "    pass\n" * 57 +
                   "    storage.copy(archived_invoices)\n")
        self.write("tests/test_jobs.py", "def test_run():\n    # archived invoices copied to storage\n    pass")
        question = "Where are archived invoices copied to storage?"
        hits = self.memory.search_locations(question, 20)
        self.assertEqual((hits[0]["file_path"], hits[0]["symbol_name"]), ("jobs.py", "run"))
        self.assertLessEqual(hits[0]["start_line"], 59)
        self.assertGreaterEqual(hits[0]["end_line"], 59)
        self.assertNotIn("text", hits[0])
        for k in (1, 3):
            self.assertEqual(self.memory.search_locations(question, k), hits[:k])
        self.assertIn("storage.copy", self.memory.search_code(question, 1)[0]["text"])

    def test_behavior_respects_explicit_names_and_single_word_noise(self):
        self.write("src.py", "class Invoice: pass")
        self.write("noise.py", "def work():\n    storage(storage, storage, storage)")
        with patch("repomemory.storage.implementation_match") as fallback:
            hit = self.memory.search_locations("Where is Invoice in the storage package?", 1)
            self.assertEqual(hit[0]["symbol_name"], "Invoice")
            self.memory.search_locations("Invoice", 1)
            fallback.assert_not_called()
        with self.memory.store.connect() as db:
            self.assertIsNone(implementation_match(db, ["storage", "copied", "archived"]))

    def test_short_behavior_question_beats_one_word_class_match(self):
        self.write("version.py", "class Version: pass")
        self.write("list.js", "function list(items) { return items.filter(x => x !== 'current'); }")
        for k in (1, 3, 20):
            hit = self.memory.search_locations("Filter current version", k)[0]
            self.assertEqual(hit["symbol_name"], "list")
        self.assertEqual(self.memory.search_locations("Version", 1)[0]["symbol_name"], "Version")

    def test_short_question_requires_cooccurrence_in_one_body(self):
        self.write("version.py", "class Version: pass")
        self.write("list.js", "function one() { filter(); } function two() { current(); }")
        hit = self.memory.search_locations("Filter current version", 1)[0]
        self.assertEqual(hit["symbol_name"], "Version")
        with patch("repomemory.storage.implementation_match") as fallback:
            self.memory.search_locations("current version", 1)
            fallback.assert_not_called()

    def test_behavior_budget_skips_broad_terms_and_unowned_windows(self):
        self.write("src.ts", "function sample() {}\nconst x = storage.copy(archivedInvoices)")
        self.memory.index_repo()
        with self.memory.store.connect() as db:
            terms = ["archived", "invoices", "storage"]
            self.assertIsNone(implementation_match(db, terms))
            meta = dict(symbol_name="run", file_path="src.py", chunk_type="function")
            self.memory.store.add(db, "code:file:src.py", "code", [(meta, "archived invoices storage")] * 2001)
            self.assertIsNone(implementation_match(db, terms))

    def test_broad_action_finds_later_body_and_limits_the_read(self):
        source = ("class ShipmentQueue {\n" + "  // padding\n" * 56 +
                  "  run() {\n    cache.store(archivedParcels);\n  }\n" +
                  "  // unrelated\n" * 36 + "}\n")
        self.write("queue.ts", source)
        self.memory.index_repo()
        with self.memory.store.connect() as db:
            noise = dict(symbol_name="", file_path="noise.txt", chunk_type="lines", start_line=1, end_line=1)
            self.memory.store.add(db, "code:file:noise.txt", "code", [(noise, "cache")] * 2001)
        question = "Where does the shipment queue store archived parcels in cache?"
        answer = self.memory.search_locations(question, 1)
        hit = answer[0]
        self.assertEqual(hit["symbol_name"], "ShipmentQueue.run")
        self.assertLessEqual(hit["start_line"], 59)
        self.assertGreaterEqual(hit["end_line"], 59)
        self.assertLess(hit["end_line"] - hit["start_line"], 12)
        self.assertTrue({"bodies", "declarations", "text"}.isdisjoint(hit))
        self.assertEqual(answer, self.memory.search_locations(question, 20)[:1])
        detail = self.memory.search_code(question, 1)[0]
        expected = source.splitlines()[hit["start_line"] - 1:hit["end_line"]]
        self.assertEqual(detail["text"].strip(), "\n".join(expected).strip())
        with patch("repomemory.storage.nearby_implementations") as fallback:
            for query in ("ShipmentQueue", "Where is the shipment queue class defined?"):
                self.assertEqual(self.memory.search_locations(query, 1)[0]["start_line"], 1)
            fallback.assert_not_called()

    def test_broad_action_does_not_borrow_adjacent_files_or_nested_words(self):
        self.write("a.ts", "class ShipmentQueue {} function worker() { function f(){cache();} store(parcels); }")
        self.write("b.ts", "function unrelated(){ cache.store(archivedParcels); }")
        self.write("tests/queue.ts", "function shipmentQueue(){ cache.store(archivedParcels); }")
        question = "Where does the shipment queue store archived parcels in cache?"
        with patch("repomemory.storage.too_broad", return_value=True):
            hit = self.memory.search_locations(question, 1)[0]
        self.assertEqual(hit["file_path"], "a.ts")
        self.assertEqual(hit["symbol_name"], "ShipmentQueue")

    def test_bulk_reads_preserve_order_refresh_and_exclusions(self):
        for n in range(67):
            self.write(f"lib/mod{n:02d}.ts", f"class Service{n} {{}}")
        self.write("lib/binary.ts", "\0class Hidden {}")
        stats = self.memory.index_repo()
        self.assertEqual(stats["files_indexed"], 67)
        self.assertFalse(self.memory.search_locations("Hidden", 1))
        with self.memory.store.connect() as db:
            rows = db.execute("SELECT source FROM chunks WHERE kind='code' ORDER BY rowid")
            self.assertEqual([r[0] for r in rows],
                             [f"code:file:lib/mod{n:02d}.ts" for n in range(67)])
        self.write("lib/mod15.ts", "class Renamed {}")
        (self.repo / "lib/mod16.ts").unlink()
        stats = self.memory.index_repo()
        self.assertEqual((stats["files_indexed"], stats["files_skipped"]), (1, 65))
        self.assertTrue(self.memory.search_locations("Renamed", 1))
        for name in ("Service15", "Service16"):
            self.assertFalse(self.memory.search_locations(name, 1))

    def test_large_refresh_keeps_order_and_detects_same_size_edits(self):
        path = self.write("module.ts", "class Before {}")
        self.memory.index_repo()
        timestamp = path.stat().st_mtime_ns
        path.write_text("class Latest {}", encoding="utf8")
        os.utime(path, ns=(timestamp, timestamp))
        sources = {f"key{i}": (None, ({}, str(i))) for i in range(1024)}
        sources["key513"] = ("module.ts", None)
        records = list(self.memory._read_sources(list(sources), sources, refresh=True))
        self.assertEqual([k for k, _ in records], list(sources))
        self.assertEqual(records[513][1], "class Latest {}")
        self.assertEqual(self.memory.index_repo()["files_indexed"], 1)
        self.assertFalse(self.memory.search_locations("Before", 1))
        self.assertEqual(self.memory.search_locations("Latest", 1)[0]["symbol_name"], "Latest")

    def test_parallel_index_matches_serial_and_refreshes(self):
        for n in range(36):
            self.write(f"src/{n}.ts", f"class Service{n} {{ fetchURL() {{}} }}\n" + "// café\n" * n * 3)
        self.write("src/invalid.ts", "class Partial {")
        self.write("src/zero.ts", "")
        self.write("src/binary.ts", "\0binary")
        self.write("src/tool.py", "def find_user(): pass")
        self.write("README.md", "# Usage\nSearch here.")
        fast = RepoMemoryTools(self.repo, self.root / "fast", workers=2)

        def snapshot(memory):
            with memory.store.connect() as db:
                return (list(db.execute("SELECT rowid, * FROM chunks ORDER BY rowid")),
                        list(db.execute("SELECT * FROM sources ORDER BY source")))

        with patch("repomemory.indexer.PARALLEL_MIN_FILES", 16):
            self.assertEqual(self.memory.index_repo(), fast.index_repo())
            self.assertEqual(snapshot(self.memory), snapshot(fast))
            self.assertEqual(self.memory.search_locations("Service9.fetchURL", 3),
                             fast.search_locations("Service9.fetchURL", 3))
            self.write("src/9.ts", "class Changed {}")
            (self.repo / "src/8.ts").unlink()
            with patch("repomemory.indexer.ProcessPoolExecutor") as pool:
                self.assertEqual(self.memory.index_repo(), fast.index_repo())
                pool.assert_not_called()
            self.assertEqual(snapshot(self.memory), snapshot(fast))

    def test_batch_failure_rolls_back_replacements(self):
        self.write("service.ts", "class Original {}")
        self.memory.index_repo()
        self.write("service.ts", "class Replacement {}\n" + "// more\n" * 80)
        with self.memory.store.connect() as db:
            db.execute("""CREATE TRIGGER fail_digest BEFORE INSERT ON sources
                          BEGIN SELECT RAISE(ABORT, 'interrupt build'); END""")
        with self.assertRaisesRegex(sqlite3.IntegrityError, "interrupt build"):
            self.memory.index_repo()
        self.assertFalse(self.memory.ready)
        with self.memory.store.connect() as db:
            self.assertEqual(list(db.execute("SELECT body FROM chunks")), [("class Original {}",)])
            db.execute("DROP TRIGGER fail_digest")
        self.assertEqual(self.memory.index_repo()["files_indexed"], 1)
        self.assertTrue(self.memory.search_locations("Replacement", 1))

    def test_pool_unavailable_falls_back_without_dropping_sources(self):
        self.write("a.ts", "class First {}")
        self.write("b.ts", "class Second {}")
        fast = RepoMemoryTools(self.repo, workers=2)
        with patch("repomemory.indexer.PARALLEL_MIN_FILES", 1), patch(
            "repomemory.indexer.ProcessPoolExecutor", side_effect=PermissionError
        ) as pool:
            self.assertEqual(fast.index_repo()["files_indexed"], 2)
            pool.assert_called_once()
        self.assertEqual(fast.search_locations("Second", 1)[0]["file_path"], "b.ts")

    def test_typescript_syntax_and_fallback(self):
        self.write("widget.tsx", "export const SummaryCard = () => <span>hello</span>;\n")
        self.write("billing.mjs", "export function issueRefund() { return 42; }")
        self.write("model.ts", "export interface InvoiceRow {}\nexport type RowID = string;\n"
                   "enum PaymentState { Open }\nexport abstract class Ledger {}\n")
        self.write("incomplete.ts", "const brokenSyntax = (\n")
        for name, kind in [("SummaryCard", "function"), ("issueRefund", "function"),
                           ("InvoiceRow", "interface"), ("RowID", "type"),
                           ("PaymentState", "enum"), ("Ledger", "class")]:
            hit = self.memory.search_locations(name, 1)[0]
            self.assertEqual((hit["symbol_name"], hit["chunk_type"]), (name, kind))
        self.assertIn("brokenSyntax", self.memory.search_code("brokenSyntax", 1)[0]["text"])
        self.assertEqual(self.memory.search_locations("???", 1), [])

    def test_implementation_in_later_method_window_with_python_neighbor(self):
        self.write("other.py", "class Invoice: pass")
        self.write("worker.ts", "class Worker {\n  run() {\n" + "    // wait\n" * 54 +
                   "    storage.copy(archivedInvoices);\n  }\n  invoice() {}\n}")
        question = "Where are archived invoices copied to storage?"
        result = self.memory.search_locations(question, 1)[0]
        self.assertEqual((result["file_path"], result["symbol_name"]), ("worker.ts", "Worker.run"))
        self.assertLessEqual(result["start_line"], 57)
        self.assertGreaterEqual(result["end_line"], 57)
        self.assertEqual(result["chunk_type"], "method")
        self.assertEqual(result, self.memory.search_locations(question, 20)[0])
        self.assertIn("archivedInvoices", self.memory.search_code(question, 1)[0]["text"])
        for query in ("Worker.invoice", "Worker.run", "Invoice", question):
            for hit in self.memory.search_locations(query, 3):
                self.assertTrue({"bodies", "declarations", "text"}.isdisjoint(hit))
        self.assertEqual(self.memory.search_locations("Worker.invoice", 1)[0]["symbol_name"],
                         "Worker.invoice")

    def test_neighboring_and_nested_bodies_with_multibyte_offsets(self):
        for path in ("worker.js", "worker.tsx", "worker.mts"):
            with self.subTest(path=path):
                code = ("\n  const label = '東京 🍏'; const first = () => print(invoice); "
                        "function outer() { function inner() { cache.store(parcel); } flush(); }")
                (meta, body), = self.memory.entries(path, code)
                spans = meta["bodies"]
                self.assertEqual(body_owner(spans, body, ["cache", "parcel"]), ("inner", "function"))
                self.assertEqual(body_owner(spans, body, ["print", "invoice"]), ("first", "function"))
                self.assertIsNone(body_owner(spans, body, ["invoice", "parcel"]))
                self.assertIsNone(body_owner(spans, body, ["flush", "parcel"]))
                self.assertIsNone(body_owner(spans, body, ["invoice", "print", "parcel", "cache"]))

    def test_overlapping_windows_and_dense_files(self):
        code = "const handle = () => {\n" + "\n" * 42 + "  rotate(logFiles);\n" + "\n" * 20 + "}"
        entries = self.memory.entries("runner.jsx", code)
        self.assertEqual(len(entries), 2)
        for meta, body in entries:
            self.assertEqual(body_owner(meta["bodies"], body, ["rotate", "files"]), ("handle", "function"))
        dense = " ".join(f"function f{i}() {{ use(data); }}" for i in range(80))
        (meta, _), = self.memory.entries("dense.js", dense)
        self.assertFalse(meta.get("bodies"))
        self.assertEqual(len(meta["declarations"]), 80)
        self.assertNotIn("bodies", self.memory.entries("runner.jsx", code, declarations=False)[0][0])

    def test_upgrade_declaration_only_digest(self):
        path = self.write("a.js", "function run() { store(archivedInvoices); }")
        self.write("b.py", "class Invoice: pass")
        self.memory.index_repo()
        with self.memory.store.connect() as db:
            db.execute("UPDATE sources SET digest=? WHERE source='code:file:a.js'",
                       ("symbols-v1:" + compute_sha256(path.read_text()),))
        reopened = RepoMemoryTools(self.repo)
        stats = reopened.index_repo()
        self.assertEqual((stats["files_indexed"], stats["files_skipped"]), (1, 1))
        self.assertEqual(reopened.index_repo()["files_skipped"], 2)
        with reopened.store.connect() as db:
            matched = implementation_match(db, ["archived", "invoices", "stored"])
            self.assertEqual(matched[1]["symbol_name"], "run")

    def test_keyword_cache_upgrade_and_incremental_edits(self):
        content = "class OldAccount {}"
        path = self.write("accounts.ts", content)
        self.write("other.py", "def keep(): pass")
        self.memory.index_repo()
        with self.memory.store.connect() as db:
            db.execute("UPDATE sources SET digest=? WHERE source='code:file:accounts.ts'",
                       (compute_sha256(content),))
        reopened = RepoMemoryTools(self.repo)
        stats = reopened.index_repo()
        self.assertEqual((stats["files_indexed"], stats["files_skipped"]), (1, 1))
        self.assertEqual(reopened.index_repo()["files_skipped"], 2)
        self.assertEqual(reopened.search_locations("OldAccount", 1)[0]["symbol_name"], "OldAccount")
        path.write_text("class BrandNew {}")
        reopened.index_repo()
        self.assertFalse(reopened.search_locations("OldAccount", 1))
        self.assertEqual(reopened.search_locations("BrandNew", 1)[0]["symbol_name"], "BrandNew")
        path.unlink()
        reopened.index_repo()
        self.assertFalse(reopened.search_locations("BrandNew", 1))

    def test_cold_refresh_reads_each_source_once(self):
        self.write("one.ts", "class Client {}")
        self.write("two.py", "def render(): pass")
        with patch.object(self.memory, "read_file", wraps=self.memory.read_file) as read:
            self.memory.index_repo()
            self.assertEqual(read.call_count, 2)
        self.assertFalse(any("declarations" in meta for meta, _ in
                             self.memory.entries("one.ts", "class Client {}", declarations=False)))

    def test_refresh_evicts_newly_binary_or_unreadable_files(self):
        path = self.write("client.ts", "export class InvoiceClient {}")
        self.assertTrue(self.memory.search_locations("InvoiceClient", 1))
        path.write_bytes(b"\0class InvoiceClient {}")
        self.assertEqual(self.memory.index_repo()["files_scanned"], 0)
        self.assertFalse(self.memory.search_locations("InvoiceClient", 1))
        path.write_text("export class InvoiceClient {}")
        self.memory.index_repo()
        with patch.object(self.memory, "read_file", side_effect=PermissionError):
            self.assertEqual(self.memory.index_repo()["files_indexed"], 0)
        self.assertFalse(self.memory.search_locations("InvoiceClient", 1))
