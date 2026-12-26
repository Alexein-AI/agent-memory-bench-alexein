# Published results

The files in `published/` are from our run of 2026-12-07, copied unchanged. `python3 amb.py compare --published`
and `python3 amb.py table --published` read them; `tests/` checks that NVIDIA's grader turns the answers into these
verdicts, byte for byte.

| File | Rows | What it holds |
|---|--:|---|
| `alexein-corpus-a-answers.jsonl` | 186 | One row per corpus A question: `id`, `answer` and `source_ids` (the reader's reply), `context_chars` (the length of the memory context the reader was given), and `cost`, the reader call's usage as billed, including `prompt_tokens`, `completion_tokens` and `usd`. 178 are correct. |
| `alexein-corpus-a-verdicts.jsonl` | 186 | NVIDIA's `bench/grader.grade` on each answer: `question_id`, `correct`, `mode`, `reason`, `evidence_recall`, `evidence_precision`, `cited`, `needs_llm`, and the question's `type` and `difficulty`. |
| `alexein-corpus-b-answers.jsonl` | 96 | The same for corpus B. 75 are correct. |
| `alexein-corpus-b-verdicts.jsonl` | 96 | The same for corpus B. As on corpus A, the evidence fields are `null` where the answer key lists no gold document ids for a question or the answer cited none (NVIDIA's `score_evidence`). |
| `full-context-corpus-b-verdicts.jsonl` | 96 | The corpus B reference: the reader given NVIDIA's answer contract and the whole corpus, every document in date order, as its system prompt. 78 are correct. Its answers are not kept; its verdicts are. |

Every row of both answers files was answered: none carries an `error`. Every answer came from search that checked
each memory against the question (`fast: false`), the search's default when this run was made. The reader was
`nvidia/nemotron-3-ultra-550b-a55b` through OpenRouter at temperature 0, with NVIDIA's `ANSWER_CONTRACT` as the
system prompt, as described in the top-level README.

A run of your own writes the same two files under `runs/<corpus>/` (`answers.jsonl`, and `verdicts.jsonl` from
`amb.py grade`), with a few more fields per row: the search's `answerable` and `mode`, the number of `memories`, and
`usage` in place of `cost`. `runs/<corpus>/searches.jsonl` keeps each search's whole answer.
