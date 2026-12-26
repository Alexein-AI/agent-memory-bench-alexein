"""Offline tests of amb.py: what it would send, how it sends it, and that the published numbers come out of
NVIDIA's grader. No network, no key. Run ./setup.sh first: most tests read NVIDIA's benchmark from vendor/.

    python3 -m unittest discover -s tests -v
"""
import datetime as dt
import io
import json
import re
import sys
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
FIXTURES = Path(__file__).resolve().parent / "fixtures"
sys.path.insert(0, str(ROOT))
import amb as A  # noqa: E402

if not (A.BENCH / "bench" / "grader.py").exists():
    raise SystemExit(f"NVIDIA's benchmark is not at {A.BENCH}: run ./setup.sh first (or set AMB_BENCH)")

# The digests of the exact requests a default load sends (the mapping, 100 items per request). The README
# quotes corpus A's; a change to the corpus, the mapping or the batching changes them.
DIGEST = {
    "a": "7f271687e18a1a24d20307ccc767fbd4147c59234daa7d1ea4e4c938badb5a19",
    "b": "b2efd26e3189dea19fe705053ce3ae2692ce6d36263c0e3c54f8646cb3639df0",
}
ITEM_FIELDS = {"text", "kind", "id", "at", "author", "role", "session", "title", "about", "expires", "metadata"}
AUTHOR_FIELDS = {"id", "name", "email", "handle", "self"}

PLANS = {c: A.plan(c) for c in "ab"}
ITEMS = {c: [it for _, g in PLANS[c] for it in g] for c in "ab"}


class Mapping(unittest.TestCase):
    def test_counts(self):
        # NVIDIA's counts.json: corpus A 200 emails and 559 Slack messages; corpus B 100 emails, 383 messages.
        for c, emails, lines, a_part, b_part in (("a", 200, 559, 342, 417), ("b", 100, 383, 268, 215)):
            src = [it["metadata"]["source"] for it in ITEMS[c]]
            self.assertEqual((src.count("email"), src.count("chat")), (emails, lines))
            self.assertEqual(len(A.items(c, "part_a")), a_part)
            self.assertEqual(len(A.items(c, "part_b")), b_part)
            counts = json.loads((A.BENCH / f"corpus_{c}" / "corpus" / "counts.json").read_text())
            self.assertEqual(emails, counts["email"])
            self.assertEqual(lines, counts.get("slack_messages", counts.get("chat_messages")))

    def test_ids_unique_and_halves_in_order(self):
        for c in "ab":
            ids = [it["id"] for it in ITEMS[c]]
            self.assertEqual(len(set(ids)), len(ids))
            parts = [p for p, g in PLANS[c] for _ in g]
            self.assertEqual(parts, sorted(parts), "every part_a item is sent before any part_b item")

    def test_within_the_public_bounds(self):
        day = re.compile(r"^\d{4}-\d{2}-\d{2}")
        for c in "ab":
            for it in ITEMS[c]:
                self.assertTrue(set(it) <= ITEM_FIELDS, it["id"])
                self.assertTrue(it["text"].strip())
                self.assertEqual(it["kind"], "message")
                self.assertLessEqual(len(it["id"]), 512)
                self.assertLessEqual(len(it["session"]), 512)
                self.assertTrue(day.match(it["at"]) and len(it["at"]) <= 40)
                dt.datetime.fromisoformat(it["at"])
                self.assertTrue(set(it["author"]) <= AUTHOR_FIELDS)
                if it["author"]["self"]:
                    self.assertTrue(it["author"]["name"], "an author that says self has a name")

    def test_text_opens_with_its_document_id(self):
        for c in "ab":
            for it in ITEMS[c]:
                self.assertTrue(it["text"].startswith(f"[{it['metadata']['doc_id']}] "), it["id"])

    def test_self_is_the_corpus_owner_only(self):
        for c in "ab":
            selves = {it["author"]["name"] for it in ITEMS[c] if it["author"]["self"]}
            self.assertEqual(selves, {A.OWNER[c]})

    def test_corpus_a_is_dated_before_its_questions_and_b_after_today(self):
        self.assertLess(max(it["at"] for it in ITEMS["a"]), A.ASKED["a"])
        self.assertLess(max(it["at"] for it in ITEMS["b"]), A.ASKED["b"])
        self.assertGreater(min(it["at"] for it in ITEMS["b"]), "2027-07-20")

    def test_batches(self):
        for c, n in (("a", 9), ("b", 6)):
            self.assertEqual(len(PLANS[c]), n)
            for _, g in PLANS[c]:
                self.assertLessEqual(len(g), 100)
                self.assertLess(len(A.body_of(g)), 1_000_000)
            for _, g in A.plan(c, 500):
                self.assertLess(len(A.body_of(g)), 1_000_000)

    def test_digest_is_stable(self):
        for c in "ab":
            self.assertEqual(A.digest(PLANS[c]), DIGEST[c])
            self.assertEqual(A.digest(A.plan(c)), DIGEST[c])

    def test_dry_run_prints_request_bodies(self):
        out = io.StringIO()
        with redirect_stdout(out):
            self.assertEqual(A.main(["load", "--dry-run", "2"]), 0)
        text = out.getvalue()
        self.assertEqual(text.count("--- request "), 2)
        first = text.split("\n", 1)[1].split("\n--- request 2")[0]
        self.assertEqual(json.loads(first)["items"], PLANS["a"][0][1])
        self.assertIn("759 items (200 emails, 559 chat lines; part_a 342, part_b 417) in 9 requests", text)
        self.assertIn(DIGEST["a"], text)

    def test_corpus_b_is_refused_for_a_run(self):
        err = io.StringIO()
        with redirect_stderr(err), redirect_stdout(io.StringIO()):
            self.assertEqual(A.main(["load", "--corpus", "b", "--yes"]), 1)
            self.assertEqual(A.main(["ask", "--corpus", "b", "--yes"]), 1)
        self.assertIn("2027-09-25", err.getvalue())


class Benchmark(unittest.TestCase):
    def test_checksums(self):
        with redirect_stdout(io.StringIO()):
            self.assertEqual(A.verify(), 0)

    def test_contract_is_nvidias(self):
        text = (A.BENCH / "bench" / "answer_contract.py").read_text()
        self.assertIn(A.contract(), text)
        self.assertTrue(A.contract().startswith("Answer the question from the memory"))


class FakeAlexein:
    """Answers add, status and search as the docs say, with scripted failures."""

    def __init__(self, script=None, processed_after=0):
        self.script = list(script or [])
        self.calls = []
        self.added = []
        self.status_calls = 0
        self.processed_after = processed_after

    def __call__(self, *, url, headers, body):
        path = url.split("api.example", 1)[1]
        sent = json.loads(body)
        self.calls.append({"path": path, "headers": headers, "body": sent})
        if self.script:
            step = self.script.pop(0)
            if isinstance(step, Exception):
                raise step
            if step is not None:
                return step
        if path == "/v2/memory/add":
            self.added += [x["id"] for x in sent["items"]]
            return 202, {"items": [{"id": x["id"], "status": "queued"} for x in sent["items"]],
                         "waiting": len(sent["items"])}, {"X-Alexein-Events-Remaining": "29000"}
        if path == "/v2/memory/status":
            self.status_calls += 1
            done = self.status_calls > self.processed_after
            return 200, {"items": [{"id": i, "status": ("processed" if done else "stored") if i in self.added else "unknown",
                                    "reason": None} for i in sent["items"]]}, {}
        if path == "/v2/memory/search":
            return 200, json.loads((FIXTURES / "search.json").read_text()), {}
        raise AssertionError(path)


class Loading(unittest.TestCase):
    def setUp(self):
        self.groups = A.plan("a")
        self.tmp = tempfile.TemporaryDirectory()
        self.state = Path(self.tmp.name) / "state.json"
        self.slept = []

    def tearDown(self):
        self.tmp.cleanup()

    def client(self, api):
        return A.Alexein("https://api.example", "k", "amb-corpus-a", post_fn=api, sleep=self.slept.append, attempts=4)

    def run_load(self, api, **kw):
        with redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()):
            return A.load(self.groups, self.client(api), state_path=self.state, pace=0, every=5, **kw)

    def test_all_batches_once_part_a_processed_before_part_b(self):
        api = FakeAlexein(processed_after=2)
        self.assertEqual(self.run_load(api), 0)
        paths = [c["path"] for c in api.calls]
        adds = [i for i, p in enumerate(paths) if p == "/v2/memory/add"]
        self.assertEqual(len(adds), 9)
        first_status = paths.index("/v2/memory/status")
        self.assertEqual(adds[3] + 1, first_status, "status is asked after part_a's last batch")
        self.assertLess(max(i for i, p in enumerate(paths) if p == "/v2/memory/status"), adds[4],
                        "part_b's first batch goes once part_a is processed")
        self.assertIn(5, self.slept, "it waited between checks")
        self.assertEqual(api.added, [it["id"] for it in ITEMS["a"]])
        for c in api.calls:
            self.assertEqual(c["headers"]["X-Alexein-User"], "amb-corpus-a")
            self.assertEqual(c["headers"]["Authorization"], "Bearer k")
        self.assertEqual(len({c["headers"]["Idempotency-Key"] for c in api.calls if c["path"] == "/v2/memory/add"}), 9)
        api2 = FakeAlexein()
        self.assertEqual(self.run_load(api2), 0)
        self.assertEqual(api2.calls, [], "a finished load sends nothing again")

    def test_no_wait_between(self):
        api = FakeAlexein()
        self.assertEqual(self.run_load(api, between=False), 0)
        self.assertEqual({c["path"] for c in api.calls}, {"/v2/memory/add"})

    def test_retries_429_after_retry_after(self):
        api = FakeAlexein([(429, {"detail": "busy"}, {"Retry-After": "7"})])
        self.assertEqual(self.run_load(api, between=False), 0)
        self.assertEqual(self.slept[0], 7.0)
        self.assertEqual(len(api.calls), 10)

    def test_network_error_then_resume(self):
        api = FakeAlexein([None] + [ConnectionError("reset")] * 4)
        self.assertEqual(self.run_load(api, between=False), 1)
        self.assertEqual(json.loads(self.state.read_text())["done"], 1)
        api2 = FakeAlexein()
        self.assertEqual(self.run_load(api2, between=False), 0)
        self.assertEqual([x["id"] for x in api2.calls[0]["body"]["items"]], [x["id"] for x in self.groups[1][1]])

    def test_402_stops_and_keeps_its_place(self):
        api = FakeAlexein([None, (402, {"detail": "used", "limit": "events"}, {})])
        self.assertEqual(self.run_load(api, between=False), 2)
        self.assertEqual(len(api.calls), 2, "a 402 is not retried")
        self.assertEqual(json.loads(self.state.read_text())["done"], 1)

    def test_422_stops(self):
        api = FakeAlexein([(422, {"detail": "bad"}, {})])
        self.assertEqual(self.run_load(api, between=False), 1)
        self.assertEqual(len(api.calls), 1)

    def test_answer_for_other_items_stops(self):
        api = FakeAlexein([(202, {"items": [{"id": "x", "status": "queued"}]}, {})])
        self.assertEqual(self.run_load(api, between=False), 1)
        self.assertFalse(self.state.exists())

    def test_check_counts_and_unknown(self):
        api = FakeAlexein()
        out = io.StringIO()
        with redirect_stdout(out):
            got = A.check(self.client(api), ["E:x", "E:y"], wait=False, every=0)
        self.assertEqual(got, 3)
        self.assertIn("unknown 2", out.getvalue())


class Rendering(unittest.TestCase):
    def test_render_is_exact(self):
        found = json.loads((FIXTURES / "search.json").read_text())
        want = (FIXTURES / "search.rendered.txt").read_text().rstrip("\n")
        self.assertEqual(A.render(found), want)

    def test_render_nothing_found(self):
        self.assertEqual(A.render({"notes": [], "memories": []}), "(nothing found)")

    def test_user_message(self):
        self.assertEqual(A.user_message("CTX", "2026-05-28", "Q?"), "Memory:\nCTX\n\nToday is 2026-05-28.\nQuestion: Q?")

    def test_parse_reply(self):
        self.assertEqual(A.parse_reply('{"answer": "x", "source_ids": ["E:1"]}'), {"answer": "x", "source_ids": ["E:1"]})
        self.assertEqual(A.parse_reply('```json\n{"answer": "x"}\n```')["answer"], "x")
        self.assertEqual(A.parse_reply("not json"), {"answer": "not json"})
        self.assertEqual(A.parse_reply("{broken"), {"answer": "{broken"})
        self.assertEqual(A.parse_reply(None), {"answer": ""})


class FakeReader:
    def __init__(self, script=None):
        self.script = list(script or [])
        self.calls = []

    def __call__(self, *, url, headers, body):
        self.calls.append(json.loads(body))
        if self.script:
            step = self.script.pop(0)
            if step is not None:
                return step
        return 200, {"choices": [{"message": {"content": '{"answer": "2026-07-14", "source_ids": ["S:D200SAM001_dm@2026-05-15"]}'}}],
                     "usage": {"prompt_tokens": 1000, "completion_tokens": 300, "cost": 0.001}, "provider": "x"}, {}


class Asking(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.out = Path(self.tmp.name)
        self.slept = []

    def tearDown(self):
        self.tmp.cleanup()

    def run_ask(self, api, reader, limit=3):
        def route(*, url, headers, body):
            return (reader if url == A.OPENROUTER else api)(url=url, headers=headers, body=body)

        client = A.Alexein("https://api.example", "k", "amb-corpus-a", post_fn=route, sleep=self.slept.append, attempts=3)
        ticks = iter(range(0, 10_000, 10))
        with redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()):
            return A.ask("a", client, "or-key", out=self.out, system=A.contract(), limit=limit, pace=3.5,
                         post_fn=route, clock=lambda: next(ticks))

    def test_one_search_and_one_reader_call_per_question(self):
        api, reader = FakeAlexein(), FakeReader()
        self.assertEqual(self.run_ask(api, reader), 0)
        qs = A.questions("a")[:3]
        searches = [c for c in api.calls if c["path"] == "/v2/memory/search"]
        self.assertEqual([c["body"] for c in searches], [{"query": q["question"], "before": "2026-05-28", "fast": False} for q in qs])
        self.assertEqual(len(reader.calls), 3)
        context = A.render(json.loads((FIXTURES / "search.json").read_text()))
        first = reader.calls[0]
        self.assertEqual(first["model"], "nvidia/nemotron-3-ultra-550b-a55b")
        self.assertEqual(first["temperature"], 0.0)
        self.assertEqual(first["messages"][0], {"role": "system", "content": A.contract()})
        self.assertEqual(first["messages"][1]["content"],
                         f"Memory:\n{context}\n\nToday is 2026-05-28.\nQuestion: {qs[0]['question']}")
        rows = A.read_jsonl(self.out / "answers.jsonl")
        self.assertEqual([r["id"] for r in rows], [q["id"] for q in qs])
        self.assertEqual(rows[0]["answer"], "2026-07-14")
        self.assertEqual(rows[0]["source_ids"], ["S:D200SAM001_dm@2026-05-15"])
        self.assertEqual(rows[0]["context_chars"], len(context))
        self.assertEqual(len(A.read_jsonl(self.out / "searches.jsonl")), 3)

    def test_resumes_and_asks_errors_again(self):
        api = FakeAlexein([None, (422, {"detail": "bad"}, {})])
        self.assertEqual(self.run_ask(api, FakeReader()), 1)
        rows = A._rows(self.out / "answers.jsonl")
        self.assertEqual(sum("error" in r for r in rows.values()), 1)
        api2, reader2 = FakeAlexein(), FakeReader()
        self.assertEqual(self.run_ask(api2, reader2, limit=1), 0)
        self.assertEqual(len(reader2.calls), 1, "only the question that failed is asked again")
        self.assertFalse(any("error" in r for r in A._rows(self.out / "answers.jsonl").values()))

    def test_402_on_search_stops(self):
        api = FakeAlexein([(402, {"detail": "searches used", "limit": "retrievals"}, {})])
        self.assertEqual(self.run_ask(api, FakeReader()), 2)
        self.assertFalse((self.out / "answers.jsonl").exists())

    def test_reader_empty_reply_is_retried(self):
        empty = (200, {"choices": [{"message": {"content": ""}, "finish_reason": "stop"}]}, {})
        reader = FakeReader([empty])
        self.assertEqual(self.run_ask(FakeAlexein(), reader, limit=1), 0)
        self.assertEqual(len(reader.calls), 2)

    def test_dry_run(self):
        out = io.StringIO()
        with redirect_stdout(out):
            self.assertEqual(A.main(["ask", "--dry-run", "1"]), 0)
        self.assertIn('"before": "2026-05-28", "fast": false}', out.getvalue())
        self.assertIn("186 questions", out.getvalue())


class Published(unittest.TestCase):
    """The published numbers, out of NVIDIA's grader, offline."""

    def test_our_corpus_a_answers_regrade_to_the_published_verdicts(self):
        verdicts = A.grade_rows("a", A._rows(A.published_answers("a")))
        self.assertEqual(sum(bool(v["correct"]) for v in verdicts), 178)
        want = (A.PUBLISHED / "alexein-corpus-a-verdicts.jsonl").read_text()
        self.assertEqual("".join(json.dumps(v) + "\n" for v in verdicts), want)

    def test_our_corpus_b_answers_regrade_to_the_published_verdicts(self):
        verdicts = A.grade_rows("b", A._rows(A.published_answers("b")))
        self.assertEqual(sum(bool(v["correct"]) for v in verdicts), 75)
        want = (A.PUBLISHED / "alexein-corpus-b-verdicts.jsonl").read_text()
        self.assertEqual("".join(json.dumps(v) + "\n" for v in verdicts), want)

    def test_published_reader_usage(self):
        rows = A.read_jsonl(A.published_answers("a"))
        self.assertEqual(sum(r["cost"]["prompt_tokens"] for r in rows), 305_088)
        self.assertEqual(sum(r["cost"]["completion_tokens"] for r in rows), 120_585)
        self.assertFalse(any("error" in r for r in rows))

    def test_nvidia_regrade_matches_their_verdicts(self):
        for _, run in A.NVIDIA_RUNS:
            mine = A.correct_by_id(A.grade_rows("a", A.nvidia_run(run)))
            theirs = A.correct_by_id(A.read_jsonl(A.BENCH / "results" / "runs" / run / "verdicts.jsonl"))
            self.assertEqual(mine, theirs, run)

    def test_compare_corpus_a(self):
        name, ours, others = A.compare_rows("a", A.published_answers("a"))
        got = {label: (sum(o.values()),) + A.paired(ours, o)[:2] for label, o in others}
        self.assertEqual(sum(ours.values()), 178)
        self.assertEqual(got["NVIDIA's self model (published reference run)"], (169, 12, 3))
        self.assertEqual(got["NVIDIA's agentic RAG baseline (published reference run)"], (154, 27, 3))
        self.assertEqual(got["NVIDIA's self model (published reference run), as answered before NVIDIA's rename"], (163, 18, 3))
        self.assertEqual(got["NVIDIA's agentic RAG baseline (published reference run), as answered before NVIDIA's rename"], (149, 32, 3))

    def test_compare_corpus_b(self):
        _, ours, others = A.compare_rows("b", A.published_answers("b"))
        (_, full), = others
        self.assertEqual((sum(ours.values()), sum(full.values())), (75, 78))
        self.assertEqual(A.paired(ours, full), (1, 4, 0.375))

    def test_mcnemar(self):
        self.assertAlmostEqual(A.mcnemar(12, 3), 0.03515625)
        self.assertLess(A.mcnemar(27, 3), 0.0001)
        self.assertEqual(A.mcnemar(0, 0), 1.0)
        self.assertEqual(A.mcnemar(5, 5), 1.0)


if __name__ == "__main__":
    unittest.main()
