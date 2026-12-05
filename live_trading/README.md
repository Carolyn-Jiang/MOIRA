# MOIRA live-trading source

The [live agent](original_moira/) uses the three most recent finalized counterfactual experiences to guide its direction decisions at intraday releases. The [trading calendar](original_moira/live_testing/calendar.py) defines the execution schedule and weekly review times. This directory provides the agent, training and belief-review code, an inference gateway and offline tests. The caller supplies market observations, local runtime storage and a ready checkpoint.

## Installation and offline checks

Use Python 3.11 or newer. Run these commands from the repository root:

```bash
python3.11 -m venv .venv-live
source .venv-live/bin/activate
python -m pip install -r live_trading/original_moira/requirements.txt
python -B live_trading/original_moira/check.py --sources-only
```

The source-only check verifies the package against its local file manifest. To run the agent or its native integration tests, supply a clean checkout of the native framework specified in `native-framework.lock.json`. The adapter checks the pinned revision and file hashes before importing the native classes. The paper experiment and the live adapter use separate implementations of `llm`, `utils` and `strategies`. Start a fresh Python process when switching between them.

For a checkout you already have, set `MOIRA_NATIVE_ROOT` to its location, then run:

```bash
python -B live_trading/original_moira/check.py
```

Alternatively, set `NATIVE_REPOSITORY` to the Git URL of a mirror containing the pinned revision, then run:

```bash
python -B live_trading/original_moira/prepare_native.py --repository "$NATIVE_REPOSITORY"
```

This command prepares and verifies the native checkout in the package's ignored `frameworks/native` directory. Use `--destination` to choose another location. Preparing the dependency and running offline checks do not require market data or a model API key.

## Agent and training API

Import from `live_trading.original_moira.api`. The model ID is `moira`.

| Function | Purpose |
|---|---|
| `verify_sources()` | Verify the source and adapter file hashes. |
| `check_native()` | Verify the native framework and the locations from which its classes were loaded. |
| `create_gateway(key, private_root)` | Set up the budgeted transport for model calls. |
| `initialize(...)` | Initialize the model from a ready checkpoint and input bundle. |
| `decide(...)` | Use a published observation within its actual 25-minute live decision window. |
| `apply_feedback(...)` | Apply a settled result using the scheduled entry and exit prices. |
| `review_and_train(...)` | Review failed cases, then train in isolation for up to eight cycles and return the resulting artifacts. |

The caller supplies these inputs:

- **Checkpoint.** A ready `gpt-4.1-mini` native checkpoint with its frozen prompt hash and pair memory.
- **Bundle.** Five verified pair candidates and the reference price history available at selection. Training also requires frozen observations and the corresponding execution intervals on the live schedule.
- **Observation.** A published release with its `round_id`, timezone-aware `timestamp`, prices for all ten tickers and per-ticker news. Retain publication times, article summaries and coverage limits.
- **Operating context.** A dated `company-context.json` in the gateway's private root, including source evidence and generation time. The agent reads the entries for the companies in its pair.
- **Feedback.** The accepted action, original `release_at`, immutable entry and exit prices and timestamps, and evidence that settlement has occurred. An outcome remains unresolved until that evidence is available.
- **Weekly training data.** The preceding New York calendar week's observations and outcomes available by the actual Monday or holiday-shifted Tuesday 08:00 cutoff. `weekly_dataset.WeeklyDataset` validates these bounds. Belief review also reads the live state, accepted decisions and their original request and source-projection records.

Store private runtime files outside the source checkout. The gateway and agent use `private_root/models/moira` to associate state with the records needed for weekly reviews. Supply the API key explicitly to `create_gateway`. A driver publishes each observation, freezes valuations, applies matured feedback and requests a decision at the permitted time. Scheduling, installing validated checkpoints and refreshing the weekly operating context are separate deployment steps.

Agent decisions, feedback and training can incur model API charges through the budgeted gateway. Offline checks and tests use synthetic inputs and transports.

## Offline tests

After configuring the native checkout, run:

```bash
python -B -m unittest discover -s live_trading/original_moira/tests -t .
```

The tests cover causal feedback, delayed execution, pair replacement after a 15:30 release, counterfactual memory, prompt projection, training acceptance and the transport contract.

## Files and licensing

`source_manifest.json` lists file hashes for the live source and its adapters. The native framework has its own lock file. Upstream license notices remain applicable, including the [FinMem MIT notice](../baselines/finmem_fixed_pair/LICENSE) for the FinMem subdirectory.
