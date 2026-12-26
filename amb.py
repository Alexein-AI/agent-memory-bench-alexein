#!/usr/bin/env python3
"""Alexein on NVIDIA's Agent Memory Benchmark, through Alexein's public API.

    python3 amb.py verify                       # the benchmark checkout against SHA256SUMS
    python3 amb.py load --dry-run 2             # the first two requests, as they would be sent; no network
    ALEXEIN_API_KEY=... python3 amb.py load --yes            # 759 items for corpus A; stop and rerun at will
    ALEXEIN_API_KEY=... python3 amb.py check --wait          # until every item is processed (free)
    python3 amb.py ask --dry-run 2              # the first two searches and the reader's request; no network
    ALEXEIN_API_KEY=... OPENROUTER_API_KEY=... python3 amb.py ask --yes   # 186 searches, 186 reader calls
    python3 amb.py grade                        # NVIDIA's grader over your answers
    python3 amb.py compare                      # paired, against NVIDIA's published reference runs
    python3 amb.py table                        # accuracy by question type

The benchmark itself (corpus, questions, answer key, answer contract and grader) is NVIDIA's, fetched
by setup.sh at a pinned revision into vendor/; nothing of it is copied here. README.md says what each
command sends and what it costs.

Settings: ALEXEIN_API_KEY, ALEXEIN_API_URL (default https://api.alexein.ai), ALEXEIN_USER (the
X-Alexein-User; default amb-corpus-a), OPENROUTER_API_KEY, AMB_BENCH (another checkout of the
benchmark folder). Python 3.9+, standard library only.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from math import comb
from pathlib import Path
from typing import Any, Callable

ROOT = Path(__file__).resolve().parent
REPO = "https://github.com/NVIDIA/nemoclaw-community.git"
REVISION = "d21c68131a6eb4fc6f297791739e46e487735745"
SUBDIR = "examples/tools/agent-memory-benchmark"
BENCH = Path(os.environ.get("AMB_BENCH") or ROOT / "vendor" / "nemoclaw-community" / SUBDIR)
SUMS = ROOT / "SHA256SUMS"
PUBLISHED = ROOT / "results" / "published"
RUNS = ROOT / "runs"

DEFAULT_API = "https://api.alexein.ai"
OPENROUTER = "https://openrouter.ai/api/v1/chat/completions"
READER = "nvidia/nemotron-3-ultra-550b-a55b"
USER_AGENT = "agent-memory-bench-alexein/1"

# The corpus owner, whose own messages say `self`; and the day each corpus's questions are asked: the
# day after it ends, as the published run asked them.
OWNER = {"a": "Alex Chen", "b": "Dana Okafor"}
ASKED = {"a": "2026-05-28", "b": "2027-09-25"}
PARTS = ("part_a", "part_b")

MAX_ITEMS = 500  # per add, the API's bound
MAX_BODY = 900_000  # bytes per request, under the API's 1,000,000
STATUS_IDS = 500  # ids per status call

# NVIDIA's two published reference runs on corpus A, as they are named here.
NVIDIA_RUNS = (
    ("NVIDIA's self model (published reference run)", "self-model_corpus-a_nemotron"),
    ("NVIDIA's agentic RAG baseline (published reference run)", "agentic-rag_corpus-a_nemotron"),
)
OURS_PUBLISHED = "Alexein (published run, 2026-12-07)"


def default_user(corpus: str) -> str:
    return os.environ.get("ALEXEIN_USER") or f"amb-corpus-{corpus}"


# --------------------------------------------------------------------------------------------
# Reading the corpus. The mapping is the published run's, byte for byte.


def _front(text: str) -> tuple[dict[str, str], str]:
    """A document's front matter as flat `key: value` lines, and its body. A list under a key (an
    email's `to:` with one `- name <address>` per line) is not read: the key keeps an empty value."""
    if not text.startswith("---"):
        return {}, text
    _, head, body = text.split("---", 2)
    meta = {}
    for line in head.strip().splitlines():
        if ":" in line:
            k, v = line.split(":", 1)
            meta[k.strip()] = v.strip().strip('"')
    return meta, body.strip()


_LINE = re.compile(r"^\[(?P<at>[^\]]+)\] (?P<who>.+?) \((?P<uid>U[^)]+)\)(?: \[ts=[^\]]*\])?(?: \([^)]*\))?: (?P<text>.*)$")


def items(corpus: str, part: str, bench: Path | None = None) -> list[dict[str, Any]]:
    """One half of a corpus as items: each email one message (its session the email's
    conversation_id), each chat or Slack line one message (its session the channel). Every text
    opens with its document's id, `[E:...]` or `[S:...]`, so an answer can cite it. The corpus
    owner's own items say `self`; `at` is the corpus's own time."""
    out: list[dict[str, Any]] = []
    owner = OWNER[corpus]
    root = (bench or BENCH) / f"corpus_{corpus}" / "corpus" / part
    for path in sorted((root / "email").glob("*.md")):
        meta, body = _front(path.read_text(encoding="utf-8"))
        who = re.sub(r"\s*\(.*?\)|\s*<.*?>", "", meta.get("from", "")).strip()
        head = f"[{meta['doc_id']}] Subject: {meta.get('subject', '')}\nFrom: {meta.get('from', '')}\nTo: {meta.get('to', '')}"
        if meta.get("cc"):
            head += f"\nCc: {meta['cc']}"
        out.append(
            {
                "id": meta["doc_id"],
                "kind": "message",
                "session": meta.get("conversation_id") or meta["doc_id"],
                "author": {"name": who, "self": who == owner},
                "text": f"{head}\n\n{body}",
                "at": meta["date"].replace("Z", ""),
                "metadata": {"doc_id": meta["doc_id"], "source": "email"},
            }
        )
    for path in sorted([*(root / "chat").glob("*.md"), *(root / "slack").glob("*.md")]):
        meta, body = _front(path.read_text(encoding="utf-8"))
        for n, line in enumerate(body.splitlines()):
            m = _LINE.match(line.strip())
            if not m:
                continue
            out.append(
                {
                    "id": f"{meta['doc_id']}#{n}",
                    "kind": "message",
                    "session": f"#{meta.get('channel_name', meta.get('channel_id'))}",
                    "author": {"name": m["who"], "self": m["who"] == owner},
                    "text": f"[{meta['doc_id']}] {m['text']}",
                    "at": m["at"].replace("Z", ""),
                    "metadata": {"doc_id": meta["doc_id"], "source": "chat"},
                }
            )
    return out


def batches(group: list[dict[str, Any]], size: int) -> list[list[dict[str, Any]]]:
    """In order, at most `size` items and MAX_BODY bytes each."""
    out: list[list[dict[str, Any]]] = []
    cur: list[dict[str, Any]] = []
    cur_bytes = len(b'{"items":[]}')
    for item in group:
        n = len(json.dumps(item, ensure_ascii=False).encode("utf-8")) + 1
        if cur and (len(cur) >= size or cur_bytes + n > MAX_BODY):
            out.append(cur)
            cur, cur_bytes = [], len(b'{"items":[]}')
        cur.append(item)
        cur_bytes += n
    if cur:
        out.append(cur)
    return out


def plan(corpus: str, size: int = 100, bench: Path | None = None) -> list[tuple[str, list[dict[str, Any]]]]:
    """Every request of a load, in order, each with the half it belongs to: part_a's, then part_b's.
    A request never mixes the halves."""
    return [(part, g) for part in PARTS for g in batches(items(corpus, part, bench), size)]


def body_of(batch: list[dict[str, Any]]) -> bytes:
    return json.dumps({"items": batch}, ensure_ascii=False, separators=(",", ":")).encode("utf-8")


def digest(requests: list[tuple[str, list[dict[str, Any]]]]) -> str:
    """Names this exact load: the same corpus, mapping and batch size give the same digest."""
    h = hashlib.sha256()
    for _, g in requests:
        h.update(body_of(g))
        h.update(b"\n")
    return h.hexdigest()


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    with open(path, encoding="utf-8") as fh:
        return [json.loads(line) for line in fh if line.strip()]


def questions(corpus: str, bench: Path | None = None) -> list[dict[str, Any]]:
    return read_jsonl((bench or BENCH) / f"corpus_{corpus}" / "questions" / "questions.jsonl")


def answer_key(corpus: str, bench: Path | None = None) -> dict[str, dict[str, Any]]:
    return {r["id"]: r for r in read_jsonl((bench or BENCH) / f"corpus_{corpus}" / "questions" / "answers.jsonl")}


def _bench_import(bench: Path | None = None) -> None:
    """NVIDIA's `bench` package on the path, as it is: its answer contract and grader. The grader's
    date handling reads two settings; it runs here at their defaults, as every published run did."""
    root = str(bench or BENCH)
    if not (Path(root) / "bench" / "grader.py").exists():
        raise SystemExit(f"NVIDIA's benchmark is not at {root}: run ./setup.sh (or set AMB_BENCH)")
    for name in ("MNEMO_DEFAULT_YEAR", "MNEMO_ALT_YEARS"):
        if name in os.environ:
            print(f"note: {name} is set; grading at the benchmark's default instead", file=sys.stderr)
            del os.environ[name]
    if root not in sys.path:
        sys.path.insert(0, root)


def contract(bench: Path | None = None) -> str:
    _bench_import(bench)
    from bench.answer_contract import ANSWER_CONTRACT

    return ANSWER_CONTRACT


# --------------------------------------------------------------------------------------------
# Talking to the APIs


class Stop(Exception):
    """A response that retrying will not fix."""


def post(url: str, headers: dict[str, str], body: bytes, timeout: float = 120.0) -> tuple[int, dict[str, Any], dict[str, str]]:
    req = urllib.request.Request(url, data=body, headers={"Content-Type": "application/json",
                                                          "User-Agent": USER_AGENT, **headers}, method="POST")
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            raw = r.read()
            return r.status, (json.loads(raw) if raw else {}), dict(r.headers)
    except urllib.error.HTTPError as e:
        raw = e.read()
        try:
            answer = json.loads(raw) if raw else {}
        except ValueError:
            answer = {"detail": raw.decode("utf-8", "replace")[:500]}
        return e.code, answer if isinstance(answer, dict) else {"detail": answer}, dict(e.headers or {})


RETRY = {429, 500, 502, 503, 504}


def send(post_fn: Callable, *, attempts: int, sleep: Callable = time.sleep, **kw) -> tuple[int, dict[str, Any], dict[str, str]]:
    """One request, retried on 429 and 5xx (after Retry-After when given) and on network errors,
    with backoff. Any other answer is returned as it is."""
    delay = 2.0
    for attempt in range(1, attempts + 1):
        try:
            status, answer, headers = post_fn(**kw)
        except (urllib.error.URLError, TimeoutError, ConnectionError, OSError) as e:
            status, answer, headers = 0, {"detail": f"network: {e}"}, {}
        if status not in RETRY and status != 0:
            return status, answer, headers
        if attempt == attempts:
            return status, answer, headers
        wait = delay
        retry_after = {k.lower(): v for k, v in headers.items()}.get("retry-after")
        if retry_after:
            try:
                wait = max(float(retry_after), 0.5)
            except ValueError:
                pass
        detail = answer.get("detail") or answer.get("error") or ""
        print(f"  {status or 'network error'}: {str(detail)[:120]}; retrying in {wait:.0f}s ({attempt}/{attempts})",
              file=sys.stderr, flush=True)
        sleep(wait)
        delay = min(delay * 2, 120.0)
    raise AssertionError("unreachable")


class Alexein:
    """The public API: add, status and search, for one app user."""

    def __init__(self, api: str, key: str, user: str, post_fn: Callable = post, sleep: Callable = time.sleep,
                 attempts: int = 8):
        self.api, self.key, self.user = api.rstrip("/"), key, user
        self.post_fn, self.sleep, self.attempts = post_fn, sleep, attempts

    def call(self, path: str, body: bytes, request_id: str, idempotency_key: str = "",
             attempts: int | None = None) -> tuple[int, dict[str, Any], dict[str, str]]:
        headers = {"Authorization": f"Bearer {self.key}", "X-Alexein-User": self.user, "X-Request-Id": request_id}
        if idempotency_key:
            headers["Idempotency-Key"] = idempotency_key
        return send(self.post_fn, attempts=attempts or self.attempts, sleep=self.sleep,
                    url=self.api + path, headers=headers, body=body)


# --------------------------------------------------------------------------------------------
# load and check


def _state_path(base: Path, api: str, user: str) -> Path:
    host = urllib.parse.urlsplit(api).netloc.replace(":", "_") or "api"
    return base / f"{host}-{user}.json"


def _read_state(path: Path) -> dict[str, Any]:
    try:
        return json.loads(path.read_text())
    except (OSError, ValueError):
        return {}


def _write_state(path: Path, state: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(state, indent=1))
    os.replace(tmp, path)


def check(client: Alexein, ids: list[str], *, wait: bool, every: float) -> int:
    """Tally /v2/memory/status for every id (free); with `wait`, until none is queued or stored.
    0 when every item is processed, 3 when some are not (yet), 1 on an error."""
    while True:
        tally: dict[str, int] = {}
        reasons: dict[str, int] = {}
        for i in range(0, len(ids), STATUS_IDS):
            chunk = ids[i:i + STATUS_IDS]
            status, answer, _ = client.call("/v2/memory/status", json.dumps({"items": chunk}).encode(),
                                            request_id=f"amb-status-{i:05d}", attempts=6)
            if status == 404:  # nothing added for this app user yet
                tally["unknown"] = tally.get("unknown", 0) + len(chunk)
                continue
            if status != 200:
                print(f"status: {status or 'network error'}: {answer.get('detail') or answer}", file=sys.stderr)
                return 1
            for x in answer.get("items") or []:
                tally[x.get("status")] = tally.get(x.get("status"), 0) + 1
                if x.get("reason"):
                    reasons[x["reason"]] = reasons.get(x["reason"], 0) + 1
        print("status: " + ", ".join(f"{k} {v}" for k, v in sorted(tally.items())), flush=True)
        for r, n in sorted(reasons.items(), key=lambda kv: -kv[1])[:5]:
            print(f"  {n} x {r}")
        pending = tally.get("queued", 0) + tally.get("stored", 0)
        if tally.get("unknown"):
            print(f"{tally['unknown']} ids are unknown: not loaded yet, or loaded under another X-Alexein-User")
        if not wait or not pending:
            return 0 if not pending and not tally.get("unknown") else 3
        client.sleep(every)


def load(requests: list[tuple[str, list[dict[str, Any]]]], client: Alexein, *, state_path: Path, pace: float,
         between: bool = True, every: float = 60.0) -> int:
    """Send every batch not yet accepted, part_a's first. With `between`, once part_a's last batch is
    accepted, wait until every part_a item is processed before part_b's first is sent: the benchmark
    ingests its two halves in order. 0 when all are accepted, else an exit code."""
    plan_digest = digest(requests)
    state = _read_state(state_path)
    if state.get("plan") != plan_digest:
        if state:
            print(f"{state_path} is for a different load (another corpus, mapping or batch size); starting at batch 1")
        state = {"plan": plan_digest, "api": client.api, "user": client.user, "batches": len(requests), "done": 0}
    done = int(state.get("done", 0))
    total = sum(len(g) for _, g in requests)
    print(f"{total} items in {len(requests)} batches for X-Alexein-User {client.user!r} at {client.api}; "
          f"{done} batches already accepted (state: {state_path})")
    for i in range(done, len(requests)):
        part, g = requests[i]
        if between and part != requests[0][0] and not state.get("first_half_processed"):
            first = [it["id"] for p, b in requests if p == requests[0][0] for it in b]
            print(f"waiting until all {len(first)} {requests[0][0]} items are processed before {part} (free) ...",
                  flush=True)
            got = check(client, first, wait=True, every=every)
            if got != 0:
                print(f"{requests[0][0]} is not processed (exit {got}); stopped. Run again to resume here.",
                      file=sys.stderr)
                return 1
            state["first_half_processed"] = True
            _write_state(state_path, state)
        key = f"amb-load-{plan_digest[:12]}-{i:05d}"
        status, answer, headers = client.call("/v2/memory/add", body_of(g), request_id=key, idempotency_key=key)
        if status == 402:
            print(f"batch {i + 1}: 402, the plan's events are used: {answer.get('detail') or answer}\n"
                  "Nothing of this batch was stored. Run again after the reset or an upgrade; it resumes here.",
                  file=sys.stderr)
            return 2
        if status not in (200, 202):
            print(f"batch {i + 1}: {status or 'network error'}: {answer.get('detail') or answer}\n"
                  "Stopped; run again to resume here.", file=sys.stderr)
            return 1
        got_ids = [x.get("id") for x in answer.get("items") or []]
        if got_ids != [x["id"] for x in g]:
            print(f"batch {i + 1}: the answer names other items than were sent ({len(got_ids)} vs {len(g)}); stopped",
                  file=sys.stderr)
            return 1
        left = {k.lower(): v for k, v in headers.items()}.get("x-alexein-events-remaining")
        state.update(done=i + 1, updated_at=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), events_remaining=left)
        _write_state(state_path, state)
        sent = sum(len(b) for _, b in requests[: i + 1])
        print(f"batch {i + 1}/{len(requests)} ({part}): {status}, {sent}/{total} items"
              + (f", events left this month: {left}" if left is not None else ""), flush=True)
        if pace and i + 1 < len(requests):
            client.sleep(pace)
    print("all batches accepted. `python3 amb.py check --wait` says when every item is processed; ask after that.")
    return 0


# --------------------------------------------------------------------------------------------
# ask: one search per question, its answer rendered as the reader's context


def render(found: dict[str, Any]) -> str:
    """A search's answer as the reader's context, deterministically: its `notes`, as given, then its
    `memories` in the order given, numbered, each with its type and dates. Nothing is dropped,
    reordered or cut; refs and ids are left out, as the reader has nothing to open them with."""
    out: list[str] = []
    notes = [str(n) for n in found.get("notes") or [] if str(n).strip()]
    if notes:
        out.append("Notes:")
        out += [f"- {n}" for n in notes]
        out.append("")
    memories = found.get("memories") or []
    if not memories:
        out.append("(nothing found)")
        return "\n".join(out)
    out.append("Memories:")
    for n, m in enumerate(memories, 1):
        kind = str(m.get("type") or "memory")
        head = kind
        if kind == "known" and m.get("section"):
            head += f", {m['section']}"
        if kind == "excerpt":
            if m.get("date"):
                head += f", {m['date']}"
            if m.get("session"):
                head += f", in {m['session']}"
        out.append(f"[{n}] ({head}) {m.get('text') or ''}")
        if kind == "excerpt" and m.get("part_of"):
            out.append(f"    part of: {m['part_of']}")
    return "\n".join(out)


def search_body(question: str, asked: str) -> dict[str, Any]:
    """One search as of the day asked, checking each memory against the question (`fast: false`), as
    the published run's search did. The check is asked for, not left to the default."""
    return {"query": question, "before": asked, "fast": False}


def user_message(context: str, asked: str, question: str) -> str:
    return f"Memory:\n{context}\n\nToday is {asked}.\nQuestion: {question}"


def parse_reply(text: str | None) -> dict[str, Any]:
    """The reader's JSON answer: the outermost {...} in its reply, or the whole reply as the answer."""
    m = re.search(r"\{.*\}", text or "", re.S)
    try:
        parsed = json.loads(m.group(0)) if m else {"answer": text or ""}
    except json.JSONDecodeError:
        parsed = {"answer": text or ""}
    return parsed if isinstance(parsed, dict) else {"answer": text or ""}


def reader_payload(system: str, user: str, model: str = READER) -> dict[str, Any]:
    return {"model": model, "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}],
            "temperature": 0.0, "usage": {"include": True}}


def read(payload: dict[str, Any], key: str, *, post_fn: Callable = post, sleep: Callable = time.sleep,
         attempts: int = 6) -> tuple[str, dict[str, Any]]:
    """One reader call through OpenRouter: (reply text, usage). A reply that is empty or an error in
    a 200 is asked again, as a 429 or 5xx is."""
    body = json.dumps(payload).encode()
    last = ""
    for attempt in range(1, attempts + 1):
        status, answer, _ = send(post_fn, attempts=attempts, sleep=sleep, url=OPENROUTER,
                                 headers={"Authorization": f"Bearer {key}"}, body=body)
        if status == 402:
            raise Stop(f"OpenRouter 402: {answer.get('error') or answer}")
        if status == 200 and not answer.get("error"):
            choice = (answer.get("choices") or [{}])[0]
            text = ((choice.get("message") or {}).get("content") or "")
            if text.strip():
                u = answer.get("usage") or {}
                return text, {"prompt_tokens": u.get("prompt_tokens"), "completion_tokens": u.get("completion_tokens"),
                              "usd": u.get("cost"), "provider": answer.get("provider")}
            last = f"empty reply (finish_reason {choice.get('finish_reason')})"
        else:
            last = f"{status}: {str(answer.get('error') or answer.get('detail') or answer)[:300]}"
        if attempt < attempts:
            sleep(min(2.0 * 2 ** (attempt - 1), 60.0))
    raise RuntimeError(f"reader: {last}")


def _rows(path: Path) -> dict[str, dict[str, Any]]:
    """An answers file, the last row of each question winning: a question asked again after an
    error is appended, not rewritten."""
    rows: dict[str, dict[str, Any]] = {}
    if path.exists():
        for r in read_jsonl(path):
            rows[r.get("id") or r.get("question_id")] = r
    return rows


def _append(path: Path, row: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a", encoding="utf-8") as fh:
        fh.write(json.dumps(row, ensure_ascii=False) + "\n")


def ask(corpus: str, client: Alexein, openrouter_key: str, *, out: Path, system: str, limit: int | None = None,
        pace: float = 3.5, model: str = READER, post_fn: Callable = post, clock: Callable = time.monotonic) -> int:
    """Every question not yet answered: one search, its answer rendered, the reader's reply parsed.
    Each search's whole answer goes to searches.jsonl and each question's row to answers.jsonl as it
    finishes, so a stopped run resumes. A failed question is a row with `error`, asked again next run."""
    answers, searches = out / "answers.jsonl", out / "searches.jsonl"
    done = {q for q, r in _rows(answers).items() if "error" not in r}
    todo = [q for q in questions(corpus) if q["id"] not in done][: limit if limit else None]
    print(f"{len(done)} answered already; asking {len(todo)} (X-Alexein-User {client.user!r}, reader {model})", flush=True)
    last = -1e9
    errors = 0
    for n, q in enumerate(todo, 1):
        row: dict[str, Any] = {"id": q["id"]}
        try:
            wait = pace - (clock() - last)
            if wait > 0:
                client.sleep(wait)
            last = clock()
            asked = search_body(q["question"], ASKED[corpus])
            status, found, _ = client.call("/v2/memory/search", json.dumps(asked).encode(),
                                           request_id=f"amb-ask-{corpus}-{q['id']}"[:128])
            if status == 402:
                print(f"search: 402, the plan's searches are used: {found.get('detail') or found}", file=sys.stderr)
                return 2
            if status != 200:
                raise RuntimeError(f"search {status or 'network error'}: {found.get('detail') or found}")
            _append(searches, {"id": q["id"], "request": asked, "answer": found})
            context = render(found)
            text, usage = read(reader_payload(system, user_message(context, ASKED[corpus], q["question"]), model),
                               openrouter_key, post_fn=post_fn, sleep=client.sleep)
            parsed = parse_reply(text)
            row.update(answer=str(parsed.get("answer", "")), source_ids=parsed.get("source_ids") or [],
                       context_chars=len(context), answerable=found.get("answerable"), mode=found.get("mode"),
                       memories=len(found.get("memories") or []), usage=usage)
        except Stop as e:
            print(str(e), file=sys.stderr)
            return 2
        except Exception as e:  # a failed question is a row
            row["error"] = f"{type(e).__name__}: {e}"
            errors += 1
        _append(answers, row)
        print(f"{n}/{len(todo)} {'ERR' if 'error' in row else 'ok '} {q['id']} {row.get('error', '')[:120]}", flush=True)
    rows = _rows(answers)
    usage = [r.get("usage") or {} for r in rows.values() if "error" not in r]
    tin = sum(u.get("prompt_tokens") or 0 for u in usage)
    tout = sum(u.get("completion_tokens") or 0 for u in usage)
    usd = sum(u.get("usd") or 0 for u in usage)
    left = sum("error" in r for r in rows.values())
    print(f"{len(rows)} rows in {answers}; {left} with an error; reader tokens {tin} in, {tout} out; ${usd:.4f}")
    return 1 if errors else 0


# --------------------------------------------------------------------------------------------
# grade, compare, table


def grade_rows(corpus: str, rows: dict[str, dict[str, Any]], bench: Path | None = None) -> list[dict[str, Any]]:
    """NVIDIA's grader, unmodified, over one answers file: a verdict for every question of the key."""
    _bench_import(bench)
    from bench.grader import grade, is_answered

    verdicts = []
    for qid, key in answer_key(corpus, bench).items():
        row = rows.get(qid)
        v = grade(qid, (row or {}).get("answer", ""), (row or {}).get("source_ids"), key, answered=is_answered(row))
        verdicts.append({**v.to_dict(), "type": key.get("type"), "difficulty": key.get("difficulty")})
    return verdicts


def correct_by_id(verdicts: list[dict[str, Any]]) -> dict[str, bool]:
    return {v["question_id"]: bool(v["correct"]) for v in verdicts}


def mcnemar(only_a: int, only_b: int) -> float:
    """Two-sided exact McNemar test on the discordant pairs."""
    n, k = only_a + only_b, min(only_a, only_b)
    return min(1.0, 2 * sum(comb(n, i) for i in range(k + 1)) / 2 ** n) if n else 1.0


def paired(a: dict[str, bool], b: dict[str, bool]) -> tuple[int, int, float]:
    up = sum(a[q] and not b[q] for q in a)
    down = sum(b[q] and not a[q] for q in a)
    return up, down, mcnemar(up, down)


def nvidia_run(run: str, name: str = "answers.jsonl", bench: Path | None = None) -> dict[str, dict[str, Any]]:
    return _rows((bench or BENCH) / "results" / "runs" / run / name)


def published_answers(corpus: str) -> Path:
    return PUBLISHED / f"alexein-corpus-{corpus}-answers.jsonl"


def compare_rows(corpus: str, answers: Path, bench: Path | None = None) -> tuple[str, dict[str, bool], list[tuple[str, dict[str, bool]]]]:
    """(name, outcomes) of the answers given, and of each system it is paired with."""
    mine = correct_by_id(grade_rows(corpus, _rows(answers), bench))
    is_published = answers.resolve() == published_answers(corpus).resolve()
    name = OURS_PUBLISHED if is_published else f"Alexein ({answers})"
    others: list[tuple[str, dict[str, bool]]] = []
    if not is_published:
        others.append((OURS_PUBLISHED, correct_by_id(grade_rows(corpus, _rows(published_answers(corpus)), bench))))
    if corpus == "a":
        for label, run in NVIDIA_RUNS:
            for file, note in (("answers.jsonl", ""), ("answers.as-answered.jsonl", ", as answered before NVIDIA's rename")):
                others.append((label + note, correct_by_id(grade_rows(corpus, nvidia_run(run, file, bench), bench))))
    else:
        full = read_jsonl(PUBLISHED / "full-context-corpus-b-verdicts.jsonl")
        others.append(("Whole corpus in the reader's prompt (our run, 2026-12-07)", correct_by_id(full)))
    return name, mine, others


def compare(corpus: str, answers: Path, bench: Path | None = None) -> str:
    name, mine, others = compare_rows(corpus, answers, bench)
    n = len(mine)
    lines = [f"Corpus {corpus.upper()}, {n} questions, graded by NVIDIA's bench/grader.py. Paired: exact two-sided McNemar.",
             "", f"| System | Correct | Accuracy | {name.split(' (')[0]} right, it wrong | It right, {name.split(' (')[0]} wrong | p |",
             "|---|--:|--:|--:|--:|--:|",
             f"| {name} | {sum(mine.values())} | {sum(mine.values()) / n:.1%} | - | - | - |"]
    for label, theirs in others:
        up, down, p = paired(mine, theirs)
        lines.append(f"| {label} | {sum(theirs.values())} | {sum(theirs.values()) / n:.1%} | {up} | {down} | "
                     f"{'< 0.0001' if p < 0.0001 else f'{p:.4f}'} |")
    return "\n".join(lines)


def table(corpus: str, answers: Path, bench: Path | None = None) -> str:
    """Accuracy by question type and difficulty, with the evidence diagnostics, for the answers given
    and (corpus A) NVIDIA's two published reference runs."""
    cols = [("This run" if answers.resolve() != published_answers(corpus).resolve() else "Alexein (published)",
             grade_rows(corpus, _rows(answers), bench))]
    if corpus == "a":
        for label, run in NVIDIA_RUNS:
            short = "NVIDIA self model" if "self" in run else "NVIDIA agentic RAG"
            cols.append((short, grade_rows(corpus, nvidia_run(run, bench=bench), bench)))
    key = answer_key(corpus, bench)
    order: list[str] = []
    for k in key.values():
        if k["type"] not in order:
            order.append(k["type"])
    order.sort(key=lambda t: -sum(1 for k in key.values() if k["type"] == t))

    def cell(vs: list[dict[str, Any]]) -> str:
        right = sum(bool(v["correct"]) for v in vs)
        return f"{right} ({right / len(vs):.0%})" if vs else "-"

    out = ["| Type | n | " + " | ".join(c for c, _ in cols) + " |", "|---|--:|" + "--:|" * len(cols)]
    for t in order:
        n = sum(1 for k in key.values() if k["type"] == t)
        out.append(f"| {t} | {n} | " + " | ".join(cell([v for v in vs if v["type"] == t]) for _, vs in cols) + " |")
    for d in ("base", "hard"):
        n = sum(1 for k in key.values() if k.get("difficulty") == d)
        if n:
            out.append(f"| **{d}** difficulty | {n} | " + " | ".join(cell([v for v in vs if v["difficulty"] == d]) for _, vs in cols) + " |")
    out.append(f"| **all** | {len(key)} | " + " | ".join(cell(vs) for _, vs in cols) + " |")

    def mean(vs: list[dict[str, Any]], f: str) -> str:
        xs = [v[f] for v in vs if v.get(f) is not None]
        return f"{sum(xs) / len(xs):.2f}" if xs else "-"

    out.append(f"| evidence recall (diagnostic) | | " + " | ".join(mean(vs, "evidence_recall") for _, vs in cols) + " |")
    out.append(f"| evidence precision (diagnostic) | | " + " | ".join(mean(vs, "evidence_precision") for _, vs in cols) + " |")
    return "\n".join(out)


# --------------------------------------------------------------------------------------------


def file_list(bench: Path) -> list[str]:
    """Every file of the benchmark this repository reads, relative to its folder."""
    names: list[str] = []
    for corpus in ("a", "b"):
        for part in PARTS:
            root = bench / f"corpus_{corpus}" / "corpus" / part
            names += [str(p.relative_to(bench)) for p in sorted(root.rglob("*.md"))]
        names += [f"corpus_{corpus}/questions/questions.jsonl", f"corpus_{corpus}/questions/answers.jsonl"]
    names += ["bench/__init__.py", "bench/answer_contract.py", "bench/grader.py", "bench/normalize.py"]
    for _, run in NVIDIA_RUNS:
        names += [f"results/runs/{run}/{f}" for f in ("answers.jsonl", "answers.as-answered.jsonl", "verdicts.jsonl")]
    return names


def verify(bench: Path | None = None, sums: Path = SUMS) -> int:
    bench = bench or BENCH
    bad = 0
    lines = sums.read_text().splitlines()
    for line in lines:
        want, rel = line.split("  ", 1)
        p = bench / rel
        if not p.exists() or hashlib.sha256(p.read_bytes()).hexdigest() != want:
            print(f"mismatch: {rel}")
            bad += 1
    print(f"{len(lines)} files of {bench} checked against {sums.name}, {bad} mismatched")
    return 1 if bad else 0


def _future_refusal(corpus: str) -> str:
    return (f"corpus {corpus.upper()} is dated 2027-07-20 to 2027-09-24. Alexein's add takes a time later than the moment "
            "it receives an item as that moment, so every item would be dated the day you load it. It cannot be "
            "run faithfully through the API before 2027-09-25 (README, \"Corpus B\").")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Alexein on NVIDIA's Agent Memory Benchmark, through the public API.")
    sub = ap.add_subparsers(dest="cmd", required=True)

    def common(p: argparse.ArgumentParser, api: bool = True) -> None:
        p.add_argument("--corpus", choices=("a", "b"), default="a")
        if api:
            p.add_argument("--user", help="X-Alexein-User (default: $ALEXEIN_USER or amb-corpus-<corpus>)")
            p.add_argument("--api", default=(os.environ.get("ALEXEIN_API_URL") or DEFAULT_API).rstrip("/"))

    sub.add_parser("verify", help="check the benchmark checkout against SHA256SUMS")
    p = sub.add_parser("load", help="add the corpus through POST /v2/memory/add")
    common(p)
    p.add_argument("--batch", type=int, default=100, help=f"items per request, 1 to {MAX_ITEMS} (default 100)")
    p.add_argument("--pace", type=float, default=1.0, help="seconds between requests (default 1)")
    p.add_argument("--state", type=Path, default=ROOT / ".load-state", help="directory for the progress file")
    p.add_argument("--dry-run", type=int, metavar="N", help="print the first N request bodies and a summary; no network")
    p.add_argument("--no-wait-between", action="store_true", help="send part_b without waiting for part_a to be processed")
    p.add_argument("--every", type=float, default=60.0, help="seconds between status checks while waiting")
    p.add_argument("--yes", action="store_true", help="really load: one plan event per new item")
    p = sub.add_parser("check", help="processing status of every item (free)")
    common(p)
    p.add_argument("--wait", action="store_true", help="repeat until every item is processed")
    p.add_argument("--every", type=float, default=60.0, help="with --wait: seconds between checks")
    p = sub.add_parser("ask", help="one search and one reader call per question")
    common(p)
    p.add_argument("--out", type=Path, help="run directory (default runs/<corpus>)")
    p.add_argument("--reader", default=READER, help=f"OpenRouter model (default {READER})")
    p.add_argument("--limit", type=int, help="ask at most N questions not yet answered")
    p.add_argument("--pace", type=float, default=3.5, help="least seconds between searches (default 3.5: Free's 20 a minute)")
    p.add_argument("--dry-run", type=int, metavar="N", help="print the first N searches and the reader's request; no network")
    p.add_argument("--skip-check", action="store_true", help="ask without first checking that every item is processed")
    p.add_argument("--yes", action="store_true", help="really ask: 186 searches on your plan and 186 paid reader calls")
    for name, what in (("grade", "NVIDIA's grader over an answers file"), ("compare", "paired comparison with the published runs"),
                       ("table", "accuracy by question type")):
        p = sub.add_parser(name, help=what)
        common(p, api=False)
        p.add_argument("--answers", type=Path, help="answers file (default runs/<corpus>/answers.jsonl; "
                       "--published for ours of 2026-12-07)")
        p.add_argument("--published", action="store_true", help="use results/published/alexein-corpus-<corpus>-answers.jsonl")
    a = ap.parse_args(argv)

    if a.cmd == "verify":
        return verify()

    corpus = a.corpus
    if a.cmd in ("grade", "compare", "table"):
        answers = a.answers or (published_answers(corpus) if a.published else RUNS / corpus / "answers.jsonl")
        if not answers.exists():
            print(f"no answers at {answers}: run `amb.py ask --yes` first, or pass --published", file=sys.stderr)
            return 1
        if a.cmd == "grade":
            rows = _rows(answers)
            verdicts = grade_rows(corpus, rows)
            out = answers.with_name("verdicts.jsonl") if answers.name == "answers.jsonl" else answers.with_name(
                answers.name.replace("answers", "verdicts"))
            if answers.resolve().parent == PUBLISHED.resolve():
                out = RUNS / f"published-{corpus}" / "verdicts.jsonl"  # never overwrite the published record
            out.parent.mkdir(parents=True, exist_ok=True)
            with open(out, "w", encoding="utf-8") as fh:
                for v in verdicts:
                    fh.write(json.dumps(v) + "\n")
            right = sum(bool(v["correct"]) for v in verdicts)
            errors = sum("error" in r for r in rows.values())
            missing = sum(1 for v in verdicts if v["question_id"] not in rows)
            print(f"corpus {corpus.upper()}: {right}/{len(verdicts)} correct ({right / len(verdicts):.1%}); "
                  f"{errors} error rows, {missing} questions without a row; verdicts in {out}")
            by: dict[str, list[bool]] = {}
            for v in verdicts:
                by.setdefault(v["type"], []).append(bool(v["correct"]))
            for t, xs in sorted(by.items()):
                print(f"  {t:22} {sum(xs)}/{len(xs)}")
            return 0
        print(compare(corpus, answers) if a.cmd == "compare" else table(corpus, answers))
        return 0

    user = a.user or default_user(corpus)
    if a.cmd == "load":
        if not 1 <= a.batch <= MAX_ITEMS:
            ap.error(f"--batch must be 1 to {MAX_ITEMS}")
        if not (BENCH / f"corpus_{corpus}").exists():
            print(f"NVIDIA's benchmark is not at {BENCH}: run ./setup.sh (or set AMB_BENCH)", file=sys.stderr)
            return 1
        requests = plan(corpus, a.batch)
        flat = [it for _, g in requests for it in g]
        if a.dry_run is not None:
            d = digest(requests)
            for i, (part, g) in enumerate(requests[: a.dry_run]):
                print(f"--- request {i + 1} of {len(requests)} ({part}): POST {a.api}/v2/memory/add  X-Alexein-User: {user}  "
                      f"Idempotency-Key: amb-load-{d[:12]}-{i:05d}  ({len(body_of(g))} bytes)")
                print(json.dumps({"items": g}, ensure_ascii=False, indent=1))
            per = {p: sum(len(g) for q, g in requests if q == p) for p in PARTS}
            src = {s: sum(1 for it in flat if it["metadata"]["source"] == s) for s in ("email", "chat")}
            selves = sum(1 for it in flat if it["author"]["self"])
            ats = sorted(it["at"] for it in flat)
            print(f"--- corpus {corpus.upper()}: {len(flat)} items ({src['email']} emails, {src['chat']} chat lines; "
                  f"part_a {per['part_a']}, part_b {per['part_b']}) in {len(requests)} requests; {selves} by "
                  f"{OWNER[corpus]} (self); largest request {max(len(body_of(g)) for _, g in requests)} bytes; "
                  f"{ats[0]} .. {ats[-1]}; plan digest {d}")
            if corpus == "b":
                print("--- " + _future_refusal(corpus))
            return 0
        if corpus == "b":
            print(_future_refusal(corpus), file=sys.stderr)
            return 1
    if a.cmd == "ask" and a.dry_run is not None:
        system = contract()
        d = digest(plan(corpus))
        for q in questions(corpus)[: a.dry_run]:
            print(f"--- POST {a.api}/v2/memory/search  X-Alexein-User: {user}")
            print(json.dumps(search_body(q["question"], ASKED[corpus]), ensure_ascii=False))
            print(f"--- POST {OPENROUTER}  (the search's answer rendered where <context> stands)")
            print(json.dumps(reader_payload(system, user_message("<context>", ASKED[corpus], q["question"]), a.reader),
                             ensure_ascii=False, indent=1))
        print(f"--- corpus {corpus.upper()}: {len(questions(corpus))} questions, so as many searches and reader calls; "
              f"asked as of {ASKED[corpus]}; load plan digest {d}")
        return 0
    if a.cmd == "ask" and corpus == "b":
        print(_future_refusal(corpus), file=sys.stderr)
        return 1

    key = os.environ.get("ALEXEIN_API_KEY", "").strip()
    if not key:
        print("set ALEXEIN_API_KEY (a key that writes, for load; a read key is enough for check and ask)", file=sys.stderr)
        return 1
    client = Alexein(a.api, key, user)
    ids = [it["id"] for _, g in plan(corpus) for it in g]
    if a.cmd == "check":
        return check(client, ids, wait=a.wait, every=a.every)
    if a.cmd == "load":
        if not a.yes:
            print(f"This adds {len(ids)} items for X-Alexein-User {user!r} at {a.api}: {len(ids)} events of your plan's "
                  "month. Run again with --yes.")
            return 1
        return load(requests, client, state_path=_state_path(a.state, a.api, user), pace=a.pace,
                    between=not a.no_wait_between, every=a.every)
    # ask
    openrouter_key = os.environ.get("OPENROUTER_API_KEY", "").strip()
    if not openrouter_key:
        print("set OPENROUTER_API_KEY: the reader is called through OpenRouter", file=sys.stderr)
        return 1
    n = len(questions(corpus)) if not a.limit else a.limit
    if not a.yes:
        print(f"This makes up to {n} searches for X-Alexein-User {user!r} (one retrieval each on your plan) and as many "
              f"{a.reader} calls on your OpenRouter account. Run again with --yes.")
        return 1
    if not a.skip_check:
        got = check(client, ids, wait=False, every=0)
        if got != 0:
            print("not every item is processed: wait with `amb.py check --wait`, then ask.", file=sys.stderr)
            return got
    return ask(corpus, client, openrouter_key, out=a.out or RUNS / corpus, system=contract(), limit=a.limit,
               pace=a.pace, model=a.reader)


if __name__ == "__main__":
    sys.exit(main())
