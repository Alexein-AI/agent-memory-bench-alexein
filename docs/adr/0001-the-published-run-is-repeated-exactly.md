# 1. This repository repeats the published run exactly

Status: accepted. Written down on 2026-12-31 from comments in the code.

## Context

The numbers in the README come from one published run. A reader should be able to check them, and a small change to how the corpus is read or batched would give other requests and so other results. The benchmark's own files belong to NVIDIA and can change upstream.

## Decision

The benchmark is fetched at the revision the published run used, and every file read from it is checked against SHA256SUMS. The mapping from the corpus to requests is the published run's, byte for byte, and a test holds the digest of the exact requests a default load sends. Each question is asked as of the day after its corpus ends, as it was then. A new run never overwrites the published record.

## Where it applies

### `amb.py`

- `OWNER = {"a": "Alex Chen", "b": "Dana Okafor"}`: The corpus owner, whose own messages say `self`; and the day each corpus's questions are asked: the day after it ends, as the published run asked them.
- `MAX_ITEMS = 500`: per add, the API's bound
- `MAX_BODY = 900_000`: bytes per request, under the API's 1,000,000
- `def _front(text: str) -> tuple[dict[str, str], str]:`: -------------------------------------------------------------------------------------------- Reading the corpus. The mapping is the published run's, byte for byte.
- `out = RUNS / f"published-{corpus}" / "verdicts.jsonl"`: never overwrite the published record

### `setup.sh`

- `set -euo pipefail`: Checks the tools and fetches NVIDIA's Agent Memory Benchmark at the revision the published run used: a sparse, partial clone of NVIDIA/nemoclaw-community holding only examples/tools/agent-memory-benchmark, in vendor/. Then checks every file this repository reads against SHA256SUMS. Safe to run again.

### `tests/test_amb.py`

- `DIGEST = {`: The digests of the exact requests a default load sends (the mapping, 100 items per request). The README quotes corpus A's; a change to the corpus, the mapping or the batching changes them.
