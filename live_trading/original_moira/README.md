# Original Moira — live trading

[Live dashboard](https://carolyn-jiang.github.io/MOIRA-Live-testing/) ·
[Shared setup and API](../README.md) ·
[Deployed protocol](../../README.md#live-trading)

Model ID: **`moira`**. The default direction memory is the latest **three
finalized counterfactual experiences**, without the 2.0 ranking bank. Pair
selection, relationship monitoring, pending BREAK and replacement after a
published 15:30 release follow the live protocol.

Start with [api.py](api.py), [moira_native.py](live_testing/moira_native.py),
[belief_review.py](live_testing/belief_review.py) and
[training.py](live_testing/training.py). The complete experience formatter and
compact model/source views are in
[reflection_projection.py](live_testing/reflection_projection.py) and
[prompt_inputs.py](live_testing/prompt_inputs.py). Lower-level compatibility
utilities in the snapshot do not change this entry point into a ranked model.

The manifest identifies exact source versions. This directory does not contain
trained weights, private prompts, news, checkpoints or historical live actions.
Use a fresh process and genuine private inputs; the offline checks make no
model calls.
