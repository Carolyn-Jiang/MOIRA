# MOIRA

**Live-testing dashboard:** [MOIRA Live Testing](https://carolyn-jiang.github.io/MOIRA-Live-testing/)

MOIRA combines statistical pair screening, language-model decisions, compact policy memory, and lifecycle monitoring in a sequential pair-trading environment. Open-weight and hosted models use the same simulation engine.

## Live trading

The [live-testing dashboard](https://carolyn-jiang.github.io/MOIRA-Live-testing/) compares Codex, FinMem, original Moira, and three Moira 2.0 variants. This is a simulated forward test, with no participant portal or real brokerage orders. Its intraday protocol is separate from the paper experiments below.

The code is exported in two directories:

- [Original Moira](live_trading/original_moira/): native pair selection, lifecycle monitoring, direction decisions and the latest **three finalized counterfactual experiences**.
- [Moira 2.0](live_trading/moira_2_0/): the same decision framework with an independent ranked experience bank for each **Top K = 1, 3, 5** setting.

[Setup, input contracts and source provenance](live_trading/README.md) describe the exported agent and training components. Collection, private dataset publication, the six-model scheduler and atomic deployment remain in the [live-testing repository](https://github.com/Carolyn-Jiang/MOIRA-Live-testing). The exports contain source and synthetic tests; private checkpoints, company summaries, news, actions and credentials are not bundled.

### Live execution and pair switches

All times use **America/New_York**, including daylight-saving changes.

| Event | Live-testing rule |
|---|---|
| Observations and decisions | Trading days at **09:30, 10:30, 11:30, 12:30, 14:30 and 15:30**; there is no 13:30 release. |
| Entry and exit | Enter at the **next actual node** and exit at the **following actual node**. For example, a 09:30 action enters at 10:30 and exits at 11:30. Overnight, weekend and holiday gaps are retained. |
| Initial pair | Each Moira version independently selects from five frozen statistical candidates on its first eligible published observation. |
| Existing-pair replacement | A lifecycle **BREAK sets a persistent pending flag**. Reselection occurs only **after a real 15:30 data release**, if BREAK is pending. The replacement must be a different unordered pair; reversing its legs does not qualify. Earlier intraday BREAKs do not immediately change the pair. |
| Start | **2 November 2026, 09:30**. |
| Final observation and settlement | Last release: **21 May 2027, 15:30**. Its action enters **24 May, 09:30** and exits **24 May, 10:30**; those two final nodes publish no new observations. |

Each action uses equally weighted long and short legs, or Flat. Prices at a shared execution boundary are frozen once and reused. Missing genuine decisions, prices or feedback remain pending; service failures are not converted into zero-return actions. Live CR compounds from equity 1. Live Sharpe uses completed step returns, risk-free rate 0 and sample SD (`ddof=1`), without annualization; live MDD is a nonnegative loss from the running equity peak.

No trading or release occurs on **26 November or 25 December 2026**, or **1 January, 18 January, 15 February or 26 March 2027**. On **27 November and 24 December 2026**, the 13:00 early close removes the 14:30 and 15:30 slots; no artificial 13:00 execution or replacement is inserted. The checked calendar has 830 observations and 832 execution/valuation boundaries. Raw news is also cached Sunday at 09:30 and on 26 December 2026 at 09:30; these cache jobs do not trade or call a summary model. Each release includes eligible news since the previous published release; each article receives its own 10–50-token English summary.

### Weekly review and retraining

All four Moira versions normally retrain **Monday at 08:00 New York time**. If Monday is a full market holiday, the job moves to **Tuesday at 08:00** of the same week. A normal Tuesday does not retrain.

1. Use only observations published during the **preceding New York Monday–Sunday calendar week**, with immutable delayed entry/exit outcomes that have genuinely exited and become available by the actual 08:00 cutoff. Unresolved outcomes, commonly the last two Friday actions, remain pending and are not assigned zero reward. Initial preparation used the separately authorized cached **19–23 October 2026** dataset.
2. Before training, review finalized losses and counterfactual-regret cases against existing learned beliefs. A loss alone is not proof that a belief caused it. Proposed belief revisions or deletions require actual decision evidence, the native sanitizer, and isolated old-versus-revised replays on identical observations and prices. The revised replay must strictly improve finite sample Sharpe and change and improve its cited failed cases; otherwise retain the prior beliefs.
3. Run each version's native trainer for **at most eight cycles per invocation**, with independent training memory. Accept a candidate only for a **strict improvement in finite, nonannualized sample Sharpe**, rather than CR. Undefined Sharpe is not an improvement. Retain native early stopping and rollback.
4. The production coordinator installs learned updates only after **all four versions** validate. It preserves accepted live actions, active pairs, pending positions and live direction/experience banks. Historical training returns do not enter live performance.
5. After training, summarize eligible cached news from the preceding week into dated company operating context and replace the older context for **all models**. Source cutoffs and real generation times are retained. After pair selection, direction and relationship-monitoring prompts contain operating context only for that pair's two companies; a reselection may examine the candidate universe.

FinMem uses a different maintenance rule: it keeps its pair within the current weekly epoch and performs its own pair-selection task **Friday at 16:00**, using available current-week performance and memory. This is not Moira's switch rule. Existing pending actions continue to receive feedback in their original epoch.

### What Moira 2.0 adds

Each memory unit is one completed action's **whole counterfactual experience**, with actual and LS/SL/F outcomes. K is the maximum number of such experiences retrieved for one direction decision: **K=1 retrieves one, K=3 retrieves three, and K=5 retrieves five**, or fewer when insufficient eligible memory exists. K is not the number of stocks, news articles, memory layers or repeated model votes. The three settings have independent pair selections, checkpoints, live banks and feedback.

Eligible experiences are ordered by the equally weighted score **S = R + V + I**, with **each component normalized to [0,1]**:

- **Recency:** `R = exp(-H / 409.5)`. H counts actual NYSE regular-session **trading hours since the experience exited**, excluding nights, weekends and holidays and respecting 13:00 early closes. The scale is one trading quarter, `63 × 6.5 = 409.5` hours. It is an exponential e-folding scale, not a hard expiry or half-life.
- **Relevance:** `V = (clip(cosine_similarity, -1, 1) + 1) / 2`, using the current query and stored experience embeddings.
- **Importance:** initialize at `I=0.5`; after verified attribution, apply `I_next = (1-eta) × I + eta × target`. Helpful memory uses `(target=1, eta=0.02)`, harmful memory `(0, 0.04)`, and neutral memory `(0.5, 0.01)`.

Importance updates apply only to memories **actually cited by the accepted direction decision**. A genuine leave-one-memory-out (**LOO**) call removes exactly that cited unit from the frozen original request. Its chosen action is evaluated on the same immutable prices: a better result without the memory is harmful; a worse result is helpful; an equal result is neutral. Required comparisons and their evidence must complete before the idempotent feedback update. Failure remains pending rather than inventing attribution. These perturbations provide attribution evidence, not proof of causality.

Every finalized trading step creates **one news-free, reusable counterfactual reflection**; individual LOO calls do not create extra experience units. Prompts carry complete reflection text and necessary references, while full source IDs, ranking metadata and original audits stay local. Source-time and availability checks exclude future outcomes. Historical units and embeddings are retained without rewriting their original records.

The dashboard separates **Training**, **Trading** (accepted directions plus actual 15:30 reselections), relationship monitoring, LOO attribution and other calls. Every recorded category contributes to Total; cached input is already included in input. Missing provider usage remains unknown or a measured lower bound. Shared news processing is listed separately.

---

The remaining sections describe the **paper experiments**. Their daily sampling, 23-session validation boundaries and reported paper metrics do not replace the live protocol above.

## Paper experiment framework

1. **Pair selection:** screen prices from the ten calendar years strictly before each selection date, then select a candidate using statistics, news and company context.
2. **Policy learning:** propose transferable guidance from training reflection; retain an edit only when replay improves reward. Freeze the learned global prompt during testing.
3. **Daily decisions:** select Long–Short, Short–Long or Flat, with feedback from settled counterfactual outcomes.
4. **Pair maintenance:** evaluate accumulated break evidence at 23-session validation boundaries. A daily break alone does not replace a pair.

Each setting uses three independent runs; tables and plots use the run with median cumulative return.

The main experiment has 27 training sessions and 75 test decisions. The following price-only session settles the final decision without an additional news observation or model call. No-Beta and Beta change exposure; policy training uses No-Beta. A1 trains on 2 December 2024–13 January 2025 (28 sessions) and tests on 14 January 2025–31 March 2026 (304 sessions). A2 trains on 2 June–11 July 2025 (28 sessions) and tests on 14 July–27 October 2025 (75 sessions). A3/A4 use the same 2 January–11 February 2025 training and 12 February–30 May 2025 test windows as the main experiment. A3 disables post-warmup policy consolidation; A4 disables pair replacement while retaining daily decisions and monitoring.

**Figure 2. Overall workflow**

![Overall workflow](paper/figures/figure_02_overall_workflow_readable.png)

<details>
<summary>Task and module diagrams (Figures 1, 8–10)</summary>

**Figure 1. Conceptual task**

![Conceptual task](paper/figures/figure_01_concept_task.png)

**Figure 8. Policy-memory learning and validation**

![Policy-memory learning and validation](paper/figures/figure_08_belief_update_readable.png)

**Figure 9. Pair selection**

![Pair selection](paper/figures/figure_09_pair_select_readable.png)

**Figure 10. Lifecycle monitoring**

![Lifecycle monitoring](paper/figures/figure_10_lifecycle_readable.png)

</details>

## Results reported in the paper

CR and MDD are percentages; Sharpe is unitless. All reported results and figures follow the Overleaf manuscript.

| Model / baseline | No-Beta CR | Sharpe | MDD | Beta CR | Sharpe | MDD |
|---|---:|---:|---:|---:|---:|---:|
| GPT-4.1-mini | 25.2 | 2.66 | -14.0 | 30.6 | 3.62 | -4.8 |
| GPT-5.4-mini | 24.3 | 2.79 | -8.4 | 23.6 | 2.58 | -13.0 |
| GPT-5.4-nano | 21.2 | 2.16 | -8.1 | 20.2 | 1.62 | -10.9 |
| DeepSeek-V4.1-Flash | 12.9 | 2.62 | -4.1 | 12.4 | 1.57 | -9.2 |
| o4-mini | -2.6 | -0.28 | -12.3 | 10.7 | 1.04 | -22.0 |
| Gemini 3.1 Flash-Lite | 12.3 | 3.25 | -3.4 | 22.6 | 4.57 | -3.7 |
| Gemini 3.8 Flash | 6.3 | 1.94 | -3.5 | 4.1 | 1.17 | -5.0 |
| Llama-3.1-8B-Instruct | 4.2 | 0.54 | -18.2 | 12.4 | 1.53 | -19.0 |
| Llama-3.1-70B-Instruct | 2.0 | 0.29 | -16.6 | 20.6 | 2.20 | -17.7 |
| Qwen3-4B (thinking off) | 4.8 | 0.58 | -16.0 | -6.3 | -0.60 | -19.0 |
| Qwen3-4B (thinking on) | -4.1 | -0.17 | -20.1 | 2.1 | 0.33 | -19.8 |
| Qwen3-32B (thinking off) | 15.8 | 1.56 | -9.8 | 15.2 | 1.31 | -19.6 |
| Qwen3-32B (thinking on) | 15.4 | 2.07 | -7.1 | 31.2 | 2.36 | -14.8 |
| Passive LS | 2.6 | 0.37 | -25.1 | 2.4 | 0.36 | -24.9 |
| Passive SL | -8.1 | -0.47 | -30.3 | -7.9 | -0.46 | -30.0 |
| Passive EW | -10.4 | -0.86 | -22.3 | -10.4 | -0.86 | -22.3 |
| EG+Z | -9.92 | -0.84 | -15.17 | -10.17 | -0.87 | -15.26 |
| EG-DDQN | 11.25 | 0.98 | -22.42 | 15.10 | 1.27 | -17.21 |
| FinMem (GPT-4.1-mini) | 13.53 | 3.07 | -2.54 | 15.64 | 2.91 | -3.71 |

**Figure 26. All 13 model configurations under both exposure rules**

![All 13 model configurations under both exposure rules](paper/figures/figure_26_metrics_all.png)

[PDF](paper/figures/figure_26_metrics_all.pdf)

| Study | Model / exposure | Condition | CR | Sharpe | MDD |
|---|---|---|---:|---:|---:|
| A1 | GPT-4.1-mini / Beta | Full | 16.19 | 0.61 | -11.1 |
| A1 | GPT-5.4-mini / No-Beta | Full | 25.41 | 0.83 | -17.4 |
| A2 | GPT-4.1-mini / Beta | Full | 8.39 | 1.93 | -3.9 |
| A2 | GPT-5.4-mini / No-Beta | Full | 6.18 | 1.27 | -4.4 |
| A3 | GPT-4.1-mini / Beta | With update | 30.6 | 3.62 | -4.8 |
| A3 | GPT-4.1-mini / Beta | Without update | 23.4 | 2.51 | -10.4 |
| A3 | GPT-5.4-mini / No-Beta | With update | 24.2 | 2.79 | -8.4 |
| A3 | GPT-5.4-mini / No-Beta | Without update | 2.7 | 0.41 | -19.2 |
| A4 | GPT-4.1-mini / Beta | With reselection | 30.6 | 3.62 | -4.8 |
| A4 | GPT-4.1-mini / Beta | Without reselection | 2.8 | 0.38 | -21.8 |
| A4 | GPT-5.4-mini / No-Beta | With reselection | 24.2 | 2.79 | -8.4 |
| A4 | GPT-5.4-mini / No-Beta | Without reselection | 15.4 | 2.02 | -7.3 |

## Model calls and experiment commands

Run the commands below in **Bash from the repository root**. Python 3.11 is required for these environment examples. A model name selects its provider automatically; one invocation can accept one or several model names.

MOIRA prompts use `step 001`, `step 002`, etc. instead of calendar dates, restarting at each training replay or test window. Model-facing histories use the same numbering; dates outside that window or without a matching trading step are masked as `step XXX`. This applies to open-weight, hosted and A1–A4 calls; FinMem also masks dates and excludes next-step outcomes during testing. Company context contains business descriptions only, without undated annual revenue figures. Price/news alignment and saved experiment dates retain the real calendar; no extra command or configuration is needed.

### Client setup

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
test -f .env || cp .env.example .env
```

For the local, unauthenticated vLLM server below, **no edits to `.env` and no API key are needed**. For hosted models, set only the corresponding `OPENAI_API_KEY`, `DEEPSEEK_API_KEY`, or `GEMINI_API_KEY` in the local `.env`. Provider-specific `*_BASE_URL` entries are optional endpoint overrides. For an authenticated open-weight endpoint, set `OPEN_SOURCE_API_KEY` (or the family-specific key). Keep credentials local.

### Llama and Qwen: start a server

Use a separate terminal on a Linux machine with supported NVIDIA GPUs. Choose one exact model ID from the table. Gated Llama weights require approved access and a locally configured Hugging Face token before starting the server.

| Configuration | Model ID | Default GPU parallelism |
|---|---|---:|
| Llama 3.1 8B | `meta-llama/Llama-3.1-8B-Instruct` | 1 |
| Llama 3.1 70B | `meta-llama/Llama-3.1-70B-Instruct` | 4 |
| Qwen3 4B, thinking / no-think | `Qwen/Qwen3-4B` | 1 |
| Qwen3 32B, thinking / no-think | `Qwen/Qwen3-32B` | 2 |

These are launcher defaults; GPU memory must accommodate the weights and context. Set `TENSOR_PARALLEL_SIZE` to override the GPU count when needed.

```bash
python3.11 -m venv .venv-vllm
source .venv-vllm/bin/activate
python -m pip install 'vllm==0.11.2'

# Replace this with any model ID from the table.
MODEL='Qwen/Qwen3-4B'
bash scripts/serve_model.sh "$MODEL" "runs/server-${MODEL//\//-}"
```

The launcher pins both weights and tokenizer to an exact revision, saves it in the server directory, and reuses it on restart. Stop the server with `Ctrl+C` before serving a different model on the same port.

### Llama and Qwen: check and run

In the client terminal, set `MODEL` to the same ID as the running server. The following block runs the shared protocol under **both Beta and No-Beta**. For a single seed, replace the `SEEDS` line with `SEEDS=(1103)`. Use `--sizing beta` or `--sizing nobeta` instead of `--sizing both` to run only one exposure.

```bash
set -euo pipefail
source .venv/bin/activate
MODEL='Qwen/Qwen3-4B'
BASE_URL='http://127.0.0.1:8000/v1'
SEEDS=(1103 2207 3301)
BATCH="runs/${MODEL//\//-}"

# The returned model list must contain MODEL before continuing.
curl -fsS "$BASE_URL/models"

run_open_batch() {
    local mode="$1"
    shift
    python -m experiments.run_main "$MODEL" "$@" \
        --base-url "$BASE_URL" --check-only \
        --output-dir "${BATCH}-${mode}-check"
    python -m experiments.run_main "$MODEL" "$@" \
        --base-url "$BASE_URL" --seeds "${SEEDS[@]}" --sizing both \
        --seed-attempts 3 --retry-delay 120 \
        --output-dir "${BATCH}-${mode}"
}

case "$MODEL" in
    Qwen/*)
        run_open_batch thinking --thinking on
        run_open_batch no-think --thinking off
        ;;
    meta-llama/*)
        run_open_batch instruct
        ;;
    *) printf 'Choose a model ID from the table above.\n' >&2; exit 1 ;;
esac
```

Repeat the server and client blocks with each desired model ID. Qwen's **thinking** (`--thinking on`) and **no-think** (`--thinking off`) use the same weights but separate output directories. The launcher enables `--reasoning-parser qwen3` for **both** modes: reasoning must arrive in a separate server response field, and only the final answer is parsed for decisions. The connectivity check validates this contract; disabling thinking does not remove the server-side parser. Llama does not use the Qwen thinking switch.

For an existing compatible inference service, skip server installation and set `BASE_URL` to its endpoint. `--base-url` overrides `.env` endpoint settings for that invocation.

### Hosted models: one or multiple names

After setting the required keys in `.env`, run the block below. It checks every requested model before its batch. These examples run both exposures. Run only the provider groups whose keys you configured.

```bash
set -euo pipefail
source .venv/bin/activate
SEEDS=(1103 2207 3301)

run_hosted_batch() {
    local batch="$1"
    shift
    python -m experiments.run_main "$@" --check-only \
        --output-dir "runs/${batch}-check"
    python -m experiments.run_main "$@" \
        --seeds "${SEEDS[@]}" --sizing both \
        --seed-attempts 3 --retry-delay 120 \
        --output-dir "runs/${batch}"
}

# Multiple models in one batch; requires OPENAI_API_KEY.
run_hosted_batch openai \
    gpt-4.1-mini gpt-5.4-mini gpt-5.4-nano o4-mini

# One model; requires DEEPSEEK_API_KEY.
run_hosted_batch deepseek deepseek-v4.1-flash

# Multiple models; requires GEMINI_API_KEY.
run_hosted_batch gemini gemini-3.1-flash-lite gemini-3.8-flash
```

Model IDs must be available at the configured endpoint; the runner does not substitute unavailable aliases. Gemini defaults to low thinking effort and a 4,096-token output cap; DeepSeek defaults to thinking disabled. OpenAI uses the provider's reasoning default unless `OPENAI_REASONING_EFFORT` is set. The Qwen-only `--thinking` flag is not used for hosted models.

### A1–A4 model calls

The ablation runner uses GPT-4.1-mini/Beta and GPT-5.4-mini/No-Beta, so configure `OPENAI_API_KEY` first. This block runs both settings:

```bash
set -euo pipefail
source .venv/bin/activate
python -m experiments.run_ablations \
    --settings gpt41_beta gpt54_nobeta --check-only
python -m experiments.run_ablations \
    --settings gpt41_beta gpt54_nobeta \
    --ablations a1 a2 a3 a4 --seeds 1103 2207 3301 \
    --attempts 3 --retry-delay 120 --output-dir runs/ablations
```

### FinMem

Set `OPENAI_API_KEY` in the root `.env` for GPT-4.1-mini and its embedding endpoint. Run independent study directories with the shared inputs:

```bash
set -euo pipefail
source .venv/bin/activate
python -m pip install -r baselines/finmem_fixed_pair/requirements.txt
for study in main a1 a2; do
    for seed in 1103 2207 3301; do
        output="runs/finmem-${study}-${seed}"
        python -m experiments.prepare_finmem --study "$study" --seed "$seed" --output-dir "$output"
        python baselines/finmem_fixed_pair/run.py warmup --config-path "$output/config.json"
        python baselines/finmem_fixed_pair/run.py test --config-path "$output/config.json"
        python baselines/finmem_fixed_pair/run.py eval --config-path "$output/config.json"
    done
done
```

For an interrupted phase, replace `warmup` or `test` with `warmup-checkpoint` or `test-checkpoint` using the same configuration. Outputs and checkpoints remain local. The adapter retains the [FinMem MIT license](baselines/finmem_fixed_pair/LICENSE).

### Completion and recovery

`--check-only` performs a bounded inference probe (at most 1,024 output tokens per model), without training. A successful main check prints `CHECK_OK` with `train_steps=27` and `test_steps=75`; completed main batches print `BATCH_OK`. Results, figures and logs are saved under the chosen `runs/` directory and remain local.

Rerun the **same command with the same output directory** to resume: completed seeds are skipped; an unfinished main seed restarts. Transient failures retry up to three times at each retry layer, with 120-second waits. Authentication and invalid-response errors require fixing the endpoint. Use a new output directory when changing models, seeds, exposure, thinking mode or other run settings. Ablations also reuse completed training and control checkpoints.

The main input and price caches are bundled, including final-settlement prices. A1/A2 may download public data and missing historical prices; each batch freezes its price snapshot for resumed runs. See [additional data and baseline commands](docs/RUNNING.md) for passive, EG+Z, EG-DDQN and FinMem runs.
