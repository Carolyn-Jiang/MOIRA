# MOIRA live agent

The `moira` agent uses its three most recent finalized counterfactual experiences to choose a position at each decision. It monitors the held pair at every release. A BREAK remains pending until a published 15:30 release, when the agent selects a replacement. See the [live protocol](../../README.md#live-trading) for execution and review times and the [setup guide](../README.md) for inputs, API calls and offline checks.

[api.py](api.py) contains the public entry points. [moira_native.py](live_testing/moira_native.py) implements the trading agent, [belief_review.py](live_testing/belief_review.py) reviews failed cases and [training.py](live_testing/training.py) runs the training and replay loop. [reflection_projection.py](live_testing/reflection_projection.py) formats settled experiences, and [prompt_inputs.py](live_testing/prompt_inputs.py) prepares the information passed to the model.
