# Moira 2.0 — ranked live-trading memory

[Live dashboard](https://carolyn-jiang.github.io/MOIRA-Live-testing/) ·
[Shared setup and API](../README.md) ·
[Deployed protocol and formulas](../../README.md#what-moira-20-adds)

Independent model IDs: **`moira2-top1`**, **`moira2-top3`**, **`moira2-top5`**.
K is the maximum number of complete, finalized counterfactual experiences
supplied to one direction decision. It is not a stock count or a news limit.

Start with [api.py](api.py), [moira_v2_native.py](live_testing/moira_v2_native.py)
and [memory_v2.py](live_testing/memory_v2.py). The original native adapter is
included as the shared decision/training base, while the entry point requires
the current 2.0 protocol. It never silently falls back to the archived,
session-based ranking implementation in `memory.py`.

The score is **R + V + I**, with each term in [0,1]. Recency uses actual NYSE
open hours and the quarterly scale **409.5 hours**; cosine relevance is mapped
to [0,1]; importance starts at 0.5 and receives evidence-bound EMA credit.
Only actually cited memories receive leave-one-out attribution. Each settled
step creates one news-free experience, and feedback is idempotent. All three
settings keep separate checkpoints, pairs, banks and training namespaces.

The manifest identifies exact source versions. This directory does not contain
trained weights, private prompts, news, checkpoints or historical live actions.
Use a fresh process and genuine private inputs; the offline checks make no
model calls.
