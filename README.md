# agent-memory-bench-alexein

Alexein on NVIDIA's Agent Memory Benchmark, run again by anyone through Alexein's public API.

NVIDIA's [Agent Memory Benchmark](https://github.com/NVIDIA/nemoclaw-community/tree/d21c68131a6eb4fc6f297791739e46e487735745/examples/tools/agent-memory-benchmark)
gives a memory system a synthetic corpus of email and chat, then asks it questions and grades the answers with a
deterministic grader. We ran it on 2026-12-07: Alexein answered 178 of corpus A's 186 questions. This repository
holds that run's answers and verdicts, a command that checks those numbers offline against NVIDIA's own grader and
NVIDIA's published reference runs, and a harness that runs the benchmark against your own Alexein memory through
the public API: the corpus added with `POST /v2/memory/add`, one `POST /v2/memory/search` per question, and the
search's answer handed to NVIDIA's reader model.

The published numbers came from our run of 2026-12-07, with the same engine the hosted service runs. This repository
is the public-API path to run it yourself. It has not yet been run end to end against the hosted API: until someone
does, we cannot say how close a run through the API comes to 178.

## The test

**The benchmark.** NVIDIA's `examples/tools/agent-memory-benchmark` in
[NVIDIA/nemoclaw-community](https://github.com/NVIDIA/nemoclaw-community), at revision
`d21c68131a6eb4fc6f297791739e46e487735745` (2026-11-30), Apache-2.0. Nothing of it is copied here: `setup.sh` fetches
that folder at that revision, and `SHA256SUMS` lists every file of it this repository reads.

| | Documents | Items added here | Period | Questions |
|---|--:|--:|---|--:|
| Corpus A | 425: 200 emails, 225 channel-days of Slack (559 messages) | 759 | 2026-04-16 to 2026-05-27 | 186 |
| Corpus B | 173: 100 emails, 73 channel-days of chat (383 messages) | 483 | 2027-07-20 to 2027-09-24 | 96 |

The document counts are NVIDIA's (its README and `corpus_*/corpus/counts.json`). Each corpus comes in two halves,
`part_a` and `part_b`, which are ingested in order: the second half supersedes the first in places. Corpus A's
questions cover twelve types (`single_hop`, `multi_source`, `disambiguation`, `abstention`, `freshness`, `citation`,
and the hard set: `set_difference`, `as_of`, `constraint`, `chain_freshness`, `attribution`, `ordering`).

**Grading.** NVIDIA's `bench/grader.py`, unmodified: `grade` and `is_answered`, exactly as its runner calls them. It
is deterministic; no model takes part in grading. Cited document ids feed two diagnostics, evidence recall and
precision, which are not part of accuracy.

**The reader.** `nvidia/nemotron-3-ultra-550b-a55b` through [OpenRouter](https://openrouter.ai), at temperature 0:
the reader model of NVIDIA's published reference runs. Its system prompt is NVIDIA's `ANSWER_CONTRACT`
(`bench/answer_contract.py`), verbatim. Its user message is:

```
Memory:
{the search's answer, rendered}

Today is {the day asked}.
Question: {the question}
```

The day asked is the day after the corpus ends: 2026-05-28 on corpus A, 2027-09-25 on corpus B. The reader replies
with a JSON object; its `answer` and `source_ids` are graded.

## Results (the published run)

Every published answer here came from search that checked each memory against the question (`fast: false`), the
search's default when this run was made. `amb.py` asks for that check on every search ("Asking", below), so a run
of your own reads the same kind of search whatever the default.

Corpus A, 186 questions, made by `python3 amb.py compare --published` from `results/published/` and NVIDIA's
`results/runs/` (a paired, per-question comparison; p is the two-sided exact McNemar test on the questions where the
two disagree):

| System | Correct | Accuracy | Alexein right, it wrong | It right, Alexein wrong | p |
|---|--:|--:|--:|--:|--:|
| Alexein (published run, 2026-12-07) | 178 | 95.7% | - | - | - |
| NVIDIA's self model (published reference run) | 169 | 90.9% | 12 | 3 | 0.0352 |
| NVIDIA's self model (published reference run), as answered before NVIDIA's rename | 163 | 87.6% | 18 | 3 | 0.0015 |
| NVIDIA's agentic RAG baseline (published reference run) | 154 | 82.8% | 27 | 3 | < 0.0001 |
| NVIDIA's agentic RAG baseline (published reference run), as answered before NVIDIA's rename | 149 | 80.1% | 32 | 3 | < 0.0001 |

- NVIDIA's rows are its published answers (`results/runs/*/answers.jsonl`), graded here by the same grader. The regrade
  gives the accuracies NVIDIA publishes, 0.9086 and 0.828, and agrees with NVIDIA's own `verdicts.jsonl` on every
  question (`tests/`). NVIDIA renamed 20 identifiers and 4 question ids before publishing and applied the same
  renames to the answers; the "as answered" rows grade `answers.as-answered.jsonl`, the answers before that
  transform. NVIDIA's results page explains it under "The Rename, And Why The Answers Were Transformed".
- NVIDIA describes its two runs as reference runs: "they are not a ranking". Its self model "does not ship an
  adapter here; the row is a data point, not something this repository can re-run" (its `summary.md`). NVIDIA's runs
  are dated 2026-08-24 (`timestamp` in their `report.json`), ours 2026-12-07; the reader model's name is the same,
  and its serving may have changed in between.
- Our 8 misses are counted as the grader scored them. We changed no verdict, ours or NVIDIA's.

By question type (`python3 amb.py table --published`):

| Type | n | Alexein (published) | NVIDIA self model | NVIDIA agentic RAG |
|---|--:|--:|--:|--:|
| multi_source | 73 | 73 (100%) | 69 (95%) | 64 (88%) |
| single_hop | 30 | 28 (93%) | 25 (83%) | 26 (87%) |
| disambiguation | 15 | 13 (87%) | 13 (87%) | 10 (67%) |
| abstention | 13 | 12 (92%) | 12 (92%) | 13 (100%) |
| freshness | 12 | 12 (100%) | 11 (92%) | 9 (75%) |
| citation | 12 | 12 (100%) | 12 (100%) | 11 (92%) |
| set_difference | 6 | 6 (100%) | 5 (83%) | 5 (83%) |
| as_of | 6 | 4 (67%) | 4 (67%) | 2 (33%) |
| constraint | 5 | 5 (100%) | 5 (100%) | 4 (80%) |
| chain_freshness | 5 | 4 (80%) | 5 (100%) | 3 (60%) |
| attribution | 5 | 5 (100%) | 4 (80%) | 4 (80%) |
| ordering | 4 | 4 (100%) | 4 (100%) | 3 (75%) |
| **base** difficulty | 155 | 150 (97%) | 142 (92%) | 133 (86%) |
| **hard** difficulty | 31 | 28 (90%) | 27 (87%) | 21 (68%) |
| **all** | 186 | 178 (96%) | 169 (91%) | 154 (83%) |
| evidence recall (diagnostic) | | 0.71 | 0.40 | 0.63 |
| evidence precision (diagnostic) | | 0.83 | 0.46 | 0.75 |

Corpus B, 96 questions (`python3 amb.py compare --corpus b --published`). NVIDIA has published no run on corpus B.
Our reference is the reader given the whole corpus: NVIDIA's answer contract followed by every document of both
halves, in date order, as its system prompt, and `Today is 2027-09-25.` with the question as its user message.

| System | Correct | Accuracy | Alexein right, it wrong | It right, Alexein wrong | p |
|---|--:|--:|--:|--:|--:|
| Alexein (published run, 2026-12-07) | 75 | 78.1% | - | - | - |
| Whole corpus in the reader's prompt (our run, 2026-12-07) | 78 | 81.2% | 1 | 4 | 0.3750 |

In that run each corpus B item kept the 2027 time the corpus gives it, which the public API does not allow today
(see "Corpus B"). Both corpus B files are kept as a record.

**Reader use.** Our 186 corpus A answers took 305,088 input and 120,585 output reader tokens, $0.4589 as billed by
OpenRouter (the `cost` of each row of `results/published/alexein-corpus-a-answers.jsonl`; 0 error rows). NVIDIA's
results page says of its own two runs: "Do not treat the cost columns as a ratio." We make no cost comparison here.

## Repository layout

```
amb.py                    the harness: verify, load, check, ask, grade, compare, table
setup.sh                  checks the tools, fetches NVIDIA's benchmark at the pinned revision, verifies it
SHA256SUMS                the 612 files of NVIDIA's benchmark folder that amb.py reads, by path within the folder
results/published/        our run of 2026-12-07: answers and verdicts on corpus A and B, and the corpus B reference
results/README.md         what each of those files holds
tests/                    offline tests: the load, the API calls (against fakes), the rendering, the published numbers
```

`setup.sh` puts the benchmark in `vendor/`; your runs go to `runs/`, the loader's progress to `.load-state/`. All
three are ignored by git.

## Reproducing it

### What you need

- **Python 3.9 or newer**, standard library only. The tests pass on 3.9.6 and 3.14.
- **git**, to fetch the benchmark.
- **An Alexein project.** On the developer platform at [app.alexein.ai](https://app.alexein.ai), create a project
  and two API keys: one that reads and writes (for `load`) and one that only reads (for `check` and `ask`). The run
  uses one app user, `amb-corpus-a` (set another with `--user` or `ALEXEIN_USER`), which the first add creates.
- **An OpenRouter API key**, for the reader.

Settings are read from the environment: `ALEXEIN_API_KEY`, `ALEXEIN_API_URL` (default `https://api.alexein.ai`),
`ALEXEIN_USER` (default `amb-corpus-a`), `OPENROUTER_API_KEY`, and `AMB_BENCH` (another checkout of NVIDIA's benchmark
folder, in place of `vendor/`'s).

### Set up, and check the published numbers (offline, free)

```bash
./setup.sh                                     # fetches NVIDIA's benchmark folder, verifies 612 files
python3 -m unittest discover -s tests          # 36 tests, no network
python3 amb.py compare --published             # the corpus A table above
python3 amb.py compare --corpus b --published  # the corpus B table above
python3 amb.py table --published               # by question type
```

`setup.sh` makes a sparse, partial clone of NVIDIA/nemoclaw-community holding only the benchmark's folder, checks out
`d21c681`, and runs `python3 amb.py verify`. Run it again at any time; it changes nothing that is already in place.

### Load corpus A

```bash
python3 amb.py load --dry-run 2                # the first two requests, exactly as they would be sent; no network
export ALEXEIN_API_KEY=ax_...                  # the key that reads and writes
python3 amb.py load --yes                      # 9 requests; stop and rerun at will
python3 amb.py check --wait                    # until every item is processed (status is free)
```

`--dry-run` ends with a summary and the load's digest, a hash of every request body. With the benchmark at the
pinned revision and the mapping below it is `7f271687e18a1a24d20307ccc767fbd4147c59234daa7d1ea4e4c938badb5a19`; if
yours differs, you are not sending what we describe.

`load` sends part_a's 342 items (4 requests), then waits until every one of them is processed, then sends part_b's
417 (5 requests): the benchmark ingests its two halves in order. While it waits it asks `POST /v2/memory/status`
once a minute (`--every`), which is free. `--no-wait-between` sends both halves at once.

### Ask

```bash
export ALEXEIN_API_KEY=ax_...                  # now the read-only key
export OPENROUTER_API_KEY=sk-or-...
python3 amb.py ask --dry-run 2                 # the first two searches and the reader's request; no network
python3 amb.py ask --yes                       # 186 searches and 186 reader calls, one question at a time
```

`ask` first checks that every item is processed, and stops if one is not (`--skip-check` asks anyway). Each
search's whole answer is kept in `runs/a/searches.jsonl`, and each question's row in `runs/a/answers.jsonl` as it
finishes: the answer, the cited ids, the context's length, the search's `answerable` and `mode`, and the reader's
tokens and cost. A stopped `ask` resumes at the first question without a row. A question that failed is a row with
an `error`, and the next `ask` asks it again (another search on your plan); count those rows before you read a score,
and the rows whose `mode` is not `full`: their search was not checked against the question.
`--limit 5` asks five questions, for a first look.

### Score

```bash
python3 amb.py grade                           # your verdicts, by type; error rows and missing questions counted
python3 amb.py compare                         # paired against our published run and NVIDIA's reference runs
python3 amb.py table                           # by question type, beside NVIDIA's reference runs
```

`--answers <file>` grades any answers file in the format of `results/published/alexein-corpus-a-answers.jsonl`.

### Expected cost

**On your Alexein plan.** The load is 759 items, and each new item counts as one event of the plan's month; a
batch sent again, or an item sent again, counts nothing. `ask` makes one search per question, 186 searches; a
question asked again after an error is one more. `status` is free. The Free plan's month has 30,000 events and
3,000 searches, so the whole run fits in it (plans: [docs.alexein.ai/concepts/limits](https://docs.alexein.ai/concepts/limits)).
Free allows 20 searches a minute, so `ask` starts at most one search every 3.5 seconds (`--pace`); a `429` is
retried after its `Retry-After`.

**On OpenRouter.** Our run's reader calls cost $0.46 for 305,088 input and 120,585 output tokens: about $0.66 per
million input tokens and $2.25 per million output tokens, as we were billed. Your input tokens depend on how much
each search returns: our contexts averaged 4,145 characters (`context_chars` in the published answers). If each of
yours were three times as long, the run would cost about $0.88. `ask` prints the reader's tokens and billed cost at
the end.

## Loading the corpus

The public way in is `POST /v2/memory/add` ([docs](https://docs.alexein.ai/api/add)). `amb.py` reads NVIDIA's
Markdown files and builds the same items, byte for byte, as our run of 2026-12-07 used:

| | How |
|---|---|
| An email | One `message`. `id`: its `doc_id` (`E:2026-04-16T09-12-00__3471799e`). `session`: its `conversation_id` (its `doc_id` when it has none). `text`: `[<doc_id>] Subject: …`, `From: …`, `To: …`, `Cc: …` (when the front matter has a `cc`), a blank line, and the body. |
| A chat or Slack line | One `message` per line. `id`: the channel-day's `doc_id` and the line's number (`S:C200ATLD001_channel@2026-04-21#2`). `session`: the channel, `#atlas-design`. `text`: `[<doc_id>] ` and what was said. |
| `author` | `{"name": <the sender or speaker>, "self": <true for the corpus owner>}`: Alex Chen on corpus A (289 items), Dana Okafor on corpus B (195). An email's sender is its `from`, less the address and handle. |
| `at` | The corpus's own time: an email's `date`, a line's timestamp, sent without its `Z`, as our run sent it (NVIDIA's times are all UTC). |
| `metadata` | `{"doc_id": …, "source": "email"}` or `"chat"`. |

Every text opens with its document's id so that the reader, which sees only what the search returns, can cite it as
the answer contract asks.

The front matter is read one `key: value` line at a time. A value given as a list on lines of its own is not read.
On corpus A every email lists its recipients that way, so its `To:` line is empty, and its `cc: []` gives a
`Cc: []` line. We kept this so that the load matches the published run's.

The requests carry `X-Alexein-User` (default `amb-corpus-a`), 100 items each (at most 500, and under the 1 MB body
limit), and an `Idempotency-Key` per request. Each item's `id` is stable, so a request sent again is the same items:
no duplicates and no extra events. `429` and `5xx` answers and network errors are retried after `Retry-After`, or
with backoff; a `402` (the plan's month is used) stops the load without retrying; any other error stops it with
the API's message. Progress is saved after each accepted request in `.load-state/`, and the next `load` resumes at
the first request not accepted.

## Asking

For each question, in the order of NVIDIA's `questions.jsonl`, `ask` sends one search
([docs](https://docs.alexein.ai/api/search)):

```json
{"query": "<the question>", "before": "2026-05-28", "fast": false}
```

`before` is the day the question is asked: the search answers as of that day, and nothing said after it is used.
It does not narrow the search. Every corpus A item is dated before it.

`fast: false` has the search check each memory against the question, as every search of the published run did.
It is sent, not left to the default, so that a run reads checked search whatever the default is. It is still one
search on your plan. The answer's `mode` says what you got: `full` when the search was checked.

The search's answer is rendered into the reader's context by `amb.render`, deterministically:

1. `Notes:` and each of the answer's `notes`, as given, one per line (none, when it has none).
2. `Memories:` and each of its `memories`, in the order given, numbered from 1:
   `[n] (known, <section>) <text>` for a known line (no section when it has none), `[n] (fact) <text>` for a fact
   (its text leads with its date), and `[n] (excerpt, <date>, in <session>) <text>` for an excerpt, followed by
   `    part of: <part_of>` when it has one.
3. `(nothing found)` when `memories` is empty.

Nothing is dropped, reordered or cut. Refs and the `search_id` are left out, since the reader has no way to open
them; `answerable` and `mode` are kept in the answers file, not shown to the reader. `tests/fixtures/` has a search
answer and its rendering.

The reader is then called once through `https://openrouter.ai/api/v1/chat/completions` with
`{"model": "nvidia/nemotron-3-ultra-550b-a55b", "messages": [system, user], "temperature": 0, "usage": {"include": true}}`
and no token limit. The reply's outermost `{…}` is parsed as JSON for `answer` and `source_ids`; a reply that does not
parse is taken whole as the answer. An empty reply, an error, a `429` or a `5xx` is asked again, up to six times.

## Corpus B

Corpus B cannot be run faithfully through the API yet. Its items are dated 2027-07-20 to 2027-09-24, and the
add takes "a time later than when memory receives the item … as that moment" ([docs](https://docs.alexein.ai/api/add),
`at`). Loaded today, every corpus B item would be dated the day you load it: the order in which things were said and
the dates the questions ask about would be gone. No field of the public add changes this. `amb.py load` and
`amb.py ask` refuse corpus B for that reason; `load --corpus b --dry-run` still shows the 483 items it would send
(6 requests, digest `b2efd26e3189dea19fe705053ce3ae2692ce6d36263c0e3c54f8646cb3639df0`).

From 2027-09-25 every corpus B item is in the past, and the run becomes possible with the same commands and
`--corpus b`, once the refusal in `amb.py` is lifted.

## Limitations

- **One corpus, one reader, one run.** 186 questions on one corpus with one reader model. The 12-to-3 split against
  NVIDIA's self model is significant at p = 0.035, not overwhelmingly; the 27-to-3 split against the agentic RAG
  baseline is clearer.
- **A rerun is a new run.** The hosted service is the service on the day you run it, and the reader is served as it
  is on that day; temperature 0 does not make a model's replies identical from one day to the next. Expect your
  numbers to move somewhat from ours.
- **Not run through the API yet.** As said at the top: the published numbers are from our run of 2026-12-07, and
  this harness has been tested offline only.
- **Synthetic corpora.** NVIDIA wrote both corpora for the benchmark: invented people, projects and messages.
- **Different dates.** NVIDIA's reference runs were made on 2026-08-24, ours on 2026-12-07; we compare against their published
  answers and cannot rerun them. NVIDIA itself says its published runs are "not reproducible as-is".
- **Corpus B** is not reproducible through the API before 2027-09-25 (above).

## License

The code is under the MIT license (`LICENSE`). NVIDIA's benchmark (corpus, questions, answer key, answer contract and
grader) is NVIDIA's, under Apache-2.0, and is fetched from NVIDIA's repository, not copied here. The files in
`results/published/` are our run's answers to NVIDIA's questions and the verdicts of NVIDIA's grader on them; they
name NVIDIA's question and document ids.
