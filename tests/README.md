# Notebook checks

Install the notebook dependencies, including `onnx` and `onnxruntime`, in a Python environment.

## v12.3

Run from the repository root with the notebook dependencies. These checks use synthetic inputs, temporary outputs and CPU execution.

```bash
python3 tools/build_verification_bundle.py --check
python3 tests/guardrails_v122.py
python3 tests/adversarial_v123.py
python3 tests/gae_units_v101.py
python3 tests/fast_span_v92.py
python3 tests/counterfactual_v101.py
python3 tests/shadow_tracker_v101.py
python3 tests/quality_v11.py
python3 tests/context_v12.py
JAX_NUM_CPU_DEVICES=4 python3 tests/parallel_v12.py
python3 tests/source_digest_checks.py
python3 tests/verification_integration.py
OPENBLAS_NUM_THREADS=1 python3 tests/smoke_v12.py
OPENBLAS_NUM_THREADS=1 python3 tests/forecast_step_v121.py
OPENBLAS_NUM_THREADS=1 python3 tests/onnx_v101.py
```

The v12.3 adversarial check verifies malformed actions, invalid lot steps and stressed quotes, short reward buffers, exact KL for unseen action changes, profile masking, padding-invariant loss and gradients, vectorized recurrent parity, holdout interval overlap, and cached causal rollout offsets. The guardrails check covers chronology, adjacent duplicates, shared holdout and XLA attention value/gradient parity. It does not run cuDNN or A100. The smoke check additionally checks post-update KL, observed masks and AdamW freeze. The context check changes future peer data and checks closed-bar alignment, missing rows, normalization and SSL masks. The smoke run uses three synthetic feeds, checks cache reuse, trains a small Forecast, fits calibration and trade estimates, updates PPO and checks resume. ONNX parity uses the default dimensions and initialized weights. Neither test measures trading performance. The v9 training harnesses below refer to historical checkpoints and dimensions.

## Earlier checks

Run the synthetic simulator and gate regressions from the repository root

```bash
python3 tests/regressions_v9.py
```

The CPU smoke test uses the first 3 million rows of a real US30m CSV, a reduced model, and temporary outputs. Market data is not included in this repository.

```bash
US30M_DATA_DIR=/path/to/US30m_MT5 python3 tests/smoke_notebook_v9.py
```

Set `US30M_SAMPLE_CSV` to override the default filename `US30m_202601.csv.gz`. The smoke test checks PPO, ONNX parity, evaluation rejection and temporary ZIP packaging. Its synthetic approval is limited to the temporary test directory.

Run the full-size model check without market data

```bash
OPENBLAS_NUM_THREADS=1 python3 tests/full_model_v9.py
python3 tests/source_digest_checks.py
```

This checks the 7,834,555 training parameters and recurrent outputs with initialized weights. The smoke test uses a smaller Forecast and the v9 GRU and heads.

The v9 synthetic checks cover the loss streak, masked action and size probabilities, isolated counterfactual trades, and training cutoffs. The full-size test checks all four ONNX commands and zero gradients on masked logits. The smoke test forces HOLD on the reserved probe and checks the no-trade warning, replay activity, and checkpoint reuse. It uses two time slices from US30m to exercise the split logic. It does not measure US30c performance.

## Verification and robustness

```bash
python3 tests/verification_accounting.py --cases 100000
python3 tests/verification_behavior.py
python3 tests/verification_opportunity.py
python3 tests/verification_integration.py
python3 tools/build_verification_bundle.py --check
```

The notebook runs the bundled verification suite before forecast training.
After changing simulator cells or verification sources, rebuild with
`python3 tools/build_verification_bundle.py`. The bundle is generated from the
reviewable source files. Opportunity reports use frozen training-only bins and
retrospective simulated outcomes, with immature labels excluded.

Exercise JAX data parallelism on four logical CPU devices. The first test compares host windows and cached features for SSL, supervised training and inference with padded final batches. The second runs the reduced training, PPO, resume and ONNX checks. These tests do not benchmark TPU hardware.

```bash
JAX_NUM_CPU_DEVICES=4 python3 tests/parallel_v12.py
JAX_NUM_CPU_DEVICES=4 python3 tests/smoke_notebook_v9.py
```

## v9.2 differential checks

Install Numba in the same environment as the notebook. To compare with the exact published v9.1 source, use the following from the repository root.

```bash
git show 1ca368ed07d9a3d07e7e7703af337cdafa55b26f:A_nanTa_Colab.ipynb > /tmp/anta-v91.ipynb
OPENBLAS_NUM_THREADS=1 python3 tests/fast_span_v92.py
OPENBLAS_NUM_THREADS=1 COMPARE_V91=/tmp/anta-v91.ipynb python3 -u tests/smoke_notebook_v9.py
```

The two versions share the reduced forecast checkpoint and context from 3 million US30m rows. Each collection benchmark uses the same initialized policy and seeds at three curriculum settings. Replay uses 2,000 T32 bars in each execution scenario. Timings exclude initial JIT compilation. The differential checks compare rollout tensors, episode diagnostics, replay summaries and optimizer results. They do not time an entire Colab training run.

## Shadow and ONNX

```bash
python3 tests/gae_units_v101.py
python3 tests/shadow_tracker_v101.py
python3 tests/counterfactual_v101.py
OPENBLAS_NUM_THREADS=1 python3 tests/onnx_v101.py
```

The Shadow check compares all eight hypothetical broker-execution branches with Simulator tick-by-tick, including rejection, latency, commission and partial fills. The counterfactual check runs the Python simulator tick by tick with a Numba stub, and does not validate compiled performance. The ONNX test uses initialized weights and simulated Shadow portfolio inputs; it does not validate an MT5 EA or live execution.
