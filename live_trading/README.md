# Moira live-trading source

**Dashboard:** [MOIRA Live Testing](https://carolyn-jiang.github.io/MOIRA-Live-testing/)

| Directory | Exported agent |
|---|---|
| [original_moira](original_moira/) | Original Moira: the latest three finalized counterfactual experiences. |
| [moira_2_0](moira_2_0/) | Moira 2.0: three independent R/V/I-ranked experience settings, Top K = 1, 3 and 5. |

These are versioned exports of the agent, counterfactual feedback, memory,
training and belief-review kernels used by the live experiment. Each directory
contains its own `live_testing` source package, source hashes, portable guarded
transport and offline tests. The duplication keeps the two exports isolated.
The original entry point rejects a ranking checkpoint; the 2.0 entry point
requires the quarterly ranking protocol. The shared compatibility code does
not select a legacy ranking policy for an active 2.0 model.

The [repository README](../README.md#live-trading) specifies the deployed
execution, maintenance and ranking rules. The [production coordinator](https://github.com/Carolyn-Jiang/MOIRA-Live-testing)
owns collection, private Hugging Face publication, the six-model book, weekly
four-model atomic installation, context refresh and website publication. This
export does not start a second service, modify that deployment, or bundle its
private inputs, learned checkpoints, operating summaries or accepted actions.

## Installation and offline checks

Use Python 3.11 or newer. From this repository's root, select **one** directory
for each fresh process:

```bash
python3.11 -m venv .venv-live
source .venv-live/bin/activate
python -m pip install -r live_trading/original_moira/requirements.txt

# The same dependencies apply to moira_2_0.
python -B live_trading/original_moira/check.py --sources-only
python -B live_trading/moira_2_0/check.py --sources-only
```

The adapters use the exact native framework commit
`c856a3cf5102284d8e84cffdc72d527356b1e9be` from
[`Carolyn-Jiang/pair-trading-fix`](https://github.com/Carolyn-Jiang/pair-trading-fix/tree/c856a3cf5102284d8e84cffdc72d527356b1e9be).
It is intentionally separate from the paper experiment's current `llm` and
`utils` implementation in this repository. `native-framework.lock.json` checks
the clean checkout's commit and file hashes before loading any native agent.

If that checkout already exists, checks need no network or credentials:

```bash
export PAIR_TRADING_FIX_ROOT=/absolute/path/to/the/clean/pinned/checkout
python -B live_trading/original_moira/check.py
python -B live_trading/moira_2_0/check.py
```

Alternatively, explicitly download the dependency into each directory's ignored
`frameworks/` folder. These commands access GitHub; they do **not** fetch market
inputs, train a model or invoke a model API. Existing directories are verified,
never reset:

```bash
python -B live_trading/original_moira/prepare_native.py
python -B live_trading/moira_2_0/prepare_native.py
```

Use fresh Python processes when moving between the paper implementation and an
export, or between different native checkouts. `api.check_native()` checks the
origins of loaded `llm`, `utils` and `strategies` modules and rejects a cached
module from a different checkout rather than silently mixing implementations.

## Agent and training API

Import from `live_trading.original_moira.api` or
`live_trading.moira_2_0.api`:

| Function | Purpose |
|---|---|
| `verify_sources()` | Check the source and export-adapter hashes; no native checkout required. |
| `check_native()` | Also verify the native pin and actual imported class locations. |
| `create_gateway(key, private_root)` | Construct the explicit budgeted transport; construction makes no request. |
| `initialize(...)` | Initialize this variant from a genuine ready checkpoint and causal input bundle. |
| `decide(...)` | Use a published observation within its actual 25-minute live node window. |
| `apply_feedback(...)` | Apply one matured result from the canonical delayed entry/exit grid. |
| `review_and_train(...)` | Review actual failed cases before isolated training, at most eight cycles; produce artifacts without installing them. |

Model IDs are `moira` in the original export and `moira2-top1`, `moira2-top3`,
`moira2-top5` in the ranking export. Always supply the intended ID explicitly
when operating a 2.0 setting; use separate model directories, banks and
checkpoints. A checkpoint's prompt hash, model and memory protocol must match.
A seeded 2.0 bank also needs its real training completion time and checkpoint
hash; constructing a bank is not evidence that training completed.

The API requires real, privately supplied artifacts:

- **Checkpoint:** a ready `gpt-4.1-mini` native checkpoint with its frozen prompt
  hash and pair memory; a 2.0 checkpoint must carry the matching memory protocol.
- **Bundle:** the five verified statistical candidates, causal reference price
  history and, for training, the frozen observation/interval data required by the
  native training adapter. Do not replace these with the paper experiment's
  differently aligned data.
- **Observation:** `round_id`, timezone-aware `timestamp`, complete ten-ticker
  `prices`, and per-ticker `news` lists from a genuinely published release.
  Publication timestamps, article summaries and coverage limits are retained.
- **Operating context:** a dated `company-context.json` under the gateway's
  private root, with actual source evidence and generation time. Pair-specific
  model views are derived from this full private record.
- **Feedback:** the accepted `action`, original `release_at`, immutable
  `entry_at`/`exit_at` prices and truthful settlement/availability evidence.
  Missing or unexited outcomes cannot be converted into Flat.
- **Weekly training dataset:** the preceding New York calendar week's actual
  observations and only the immutable outcomes available at the Monday or
  holiday-shifted Tuesday 08:00 cutoff. `weekly_dataset.WeeklyDataset` validates
  this contract. Belief review also requires the actual live state, accepted
  decisions and original request/source-projection audit records.

Live model state uses `private_root/models/<model_id>` so source audits and weekly reviews stay connected. Runtime files and API credentials belong **outside this source checkout**.
Pass a key explicitly or read it from your own environment; imports and checks
never read a key automatically. The portable API does not publish observations,
fetch prices, install trained checkpoints or schedule jobs. A driver must
publish first, freeze valuations, apply genuinely matured feedback, then make
the next permitted decision. The production coordinator additionally requires
all four reviewed training results before an atomic live installation and
subsequent weekly context replacement.

Calling `decide`, feedback requiring embeddings/LOO, or training can incur real
API usage. Offline checks and the tests below inject synthetic transports and
make no model requests. The original shared budget implementation is retained;
all calls, including training, monitoring and attribution, must use it.

## Offline tests

Set `PAIR_TRADING_FIX_ROOT` to the clean pinned checkout first. Run each export
in a separate process from the repository root:

```bash
python -B -m unittest discover -s live_trading/original_moira/tests -t .
python -B -m unittest discover -s live_trading/moira_2_0/tests -t .
```

Tests use synthetic decisions, prices, news and model responses. They check
causal feedback, delayed execution, 15:30 switch restrictions, one finalized
experience per step, source projection, normalized quarterly ranking, cited
memory attribution, training acceptance and the transport's real-request
contract. No private deployment state or API key is needed.

## Provenance and licensing

Each directory's `source_manifest.json` records its deployment repository,
commit, source paths and SHA-256 values. The `live_testing` source files are
copied byte-for-byte. `api.py`, `transport.py`, `check.py` and
`prepare_native.py` are export adapters: they provide portable entry points,
fresh-process source checks and the original strict output guards without the
production-only recovery scripts. Copied tests have relative imports adjusted
for this repository; their historical fixture contains only synthetic test
support extracted from the causal dataset validator.

No new repository-wide license is introduced by this export. Upstream notices
remain applicable. In particular, the native dependency's FinMem MIT notice
applies to that FinMem subdirectory, not to all Moira code. The optional native
checkout retains its original notices.
