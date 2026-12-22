# A-nanTa — Research Notes

Last updated: 2026-12-22 (Asia/Bangkok)  
Status: Desk research / hypotheses, no project benchmark yet

## R01 — Problem formulation

A-nanTa is intended to learn market structure from MT5 event data rather than conventional clock-time candles or news sentiment. The project aims to build a universal representation transferable across assets, followed by asset adaptation, probabilistic prediction and an independently constrained portfolio policy.

การออกแบบทั้งหมดเป็น candidate/hypothesis จนกว่าจะวัดผลบนข้อมูล MT5 ของโปรเจกต์จริง

## R02 — MT5 data and event bars

| Representation | Definition | Important constraints |
| --- | --- | --- |
| Raw quote ticks | Timestamp, bid/ask, flags and available trade fields | Ticks reflect the broker feed, not the entire global FX market |
| Tick bars | A fixed or causally adapted number of eligible events per bar | Define what counts as an event consistently |
| Dollar bars | Aggregate until a target traded monetary notional is reached | Requires reliable actual trade quantity, price, contract units and currency conversion where applicable |
| Adaptive multi-scale bars | Multiple thresholds based on past market activity | Thresholds must be computed without future information |

MT5 distinguishes quote updates from trade updates. A tick may repeat the last trade quantity on a quote update, so flags must be interpreted and volume must not be counted again blindly. Spot FX tick volume is primarily a quote/activity measure rather than actual executed quantity across the market. If the broker lacks reliable real volume, do not label price × tick count as true dollar turnover. Defer true Dollar Bars or evaluate a separately named activity proxy.

Preserve elapsed physical time, event count, spread statistics and missing-data information even when the sequence is indexed by event bars. For each input, apply point-in-time availability rules.

References:

- [MT5 CopyTicksRange (Python)](https://www.mql5.com/en/docs/python_metatrader5/mt5copyticksrange_py)
- [MqlTick structure and flags](https://www.mql5.com/en/docs/constants/structures/mqltick)
- [MT5 volume indicators documentation](https://www.metatrader5.com/en/terminal/help/indicators/volume_indicators)
- [mlfinpy financial data structures](https://mlfinpy.readthedocs.io/en/stable/FinancialDataStructure.html)

## R03 — Model candidates and prior search

### Architecture shortlist for custom training

| Candidate | Why investigate | Cost / limitations to measure |
| --- | --- | --- |
| GRU | Cheap sequential baseline | Long-context capacity, transfer |
| Causal TCN | Lightweight local temporal feature extraction | Receptive field, cross-scale dependence |
| Small causal Transformer | Flexible attention across events | Quadratic attention cost, overfitting, inference latency |
| Mamba / selective state-space model | Candidate for long event sequences | GPU dependency compatibility, training stability, deployment support |
| Hybrid SSM–attention | Possible mix of efficient long sequence processing and local attention | Extra engineering and compute; only test if simpler candidates justify it |

Preference: train a custom event-based market encoder; do not assume pretrained language-model weights encode market microstructure. The choice of Mamba, Transformer or hybrid backbone is not finalized.

### Prior pretrained forecasting models

| Model | Observation | Current disposition |
| --- | --- | --- |
| Kronos | Financial candle pretraining, open MIT model card; Small/Base variants | Optional OHLC benchmark; transfer to adaptive quote-based event bars unproven |
| Chronos-2 | General multivariate forecasting, Apache-2.0 model card | Optional baseline; objective/data mismatch must be checked |
| TimesFM 2.5 | General time-series forecasting, Apache-2.0 checkpoint | Optional baseline rather than the core model |
| Granite TTM | Compact general time-series models, Apache-2.0 model card | Optional low-resource baseline |
| News LLMs / sentiment models | Text inputs rather than approved source data | Out of scope |

Licensing is version-specific: newer TimesFM 3.0 weights have non-commercial/non-production terms and are not a default candidate. Recheck licenses and dependencies before importing any code/checkpoint. Public availability is not equivalent to unrestricted commercial use.

References:

- [Mamba source](https://github.com/state-spaces/mamba)
- [PatchTST reference implementation](https://github.com/yuqinie98/PatchTST) — patch-based sequence baseline if needed
- [Kronos source](https://github.com/shiyu-coder/Kronos) / [Kronos-base model card](https://huggingface.co/NeoQuasar/Kronos-base)
- [Chronos-2 documentation](https://amazon-science.github.io/chronos-forecasting/latest/chronos-2/quickstart/) / [model card](https://huggingface.co/amazon/chronos-2)
- [TimesFM source](https://github.com/google-research/timesfm) / [2.5 checkpoint](https://huggingface.co/google/timesfm-2.5-200m-pytorch) / [3.0 license](https://huggingface.co/google/timesfm-3.0-pytorch/blob/main/LICENSE)
- [Granite TTM R2 model card](https://huggingface.co/ibm-granite/granite-timeseries-ttm-r2)

## R04 — Learning strategy

1. **Self-supervised:** compare predictive and masked representation objectives on historical train data across assets. Masking or context construction must not create deployment-time leakage.
2. **Supervised multi-task:** shared encoder with heads for future return, direction, volatility, regime, calibrated distribution/uncertainty. Define label availability and benchmark each task separately.
3. **Asset adaptation:** compare universal model without adaptation, small adapters/frozen backbone and feasible fine-tuning. Hold out assets and time periods to assess transfer.
4. **Portfolio policy:** use an offline market simulator first; compare rule-based baseline and RL policies. Use realized net P&L, transaction costs and downside risk in evaluation. Independent risk checks are mandatory regardless of reward.

Relevant RL tools: [Stable-Baselines3](https://github.com/DLR-RM/stable-baselines3), [SB3-Contrib](https://github.com/Stable-Baselines-Team/stable-baselines3-contrib) and [FinRL](https://github.com/AI4Finance-Foundation/FinRL). These are research frameworks/algorithms, not pretrained profitable FX agents.

## R05 — Feature hypotheses

- Raw bid/ask, mid-price, spread, time between events, event counts and OHLC from closed event bars
- Log returns, past realized volatility, quote-based imbalance, spread dynamics and fractional differencing (optional; test benefit)
- Cross-scale representations; causal normalization and asset-aware price/contract conventions
- Learned features from the encoder without relying on fixed technical indicators
- Distinguish observed trade-side flags, if reliable, from inferred quote imbalance; do not equate quote ticks with executed order flow or depth-of-book

Perform ablation tests for each feature group and compare with a minimal baseline.

## R06 — Evaluation design

- Chronological, disjoint evaluation windows; purge/embargo where label windows overlap.
- Fit preprocessing, adaptive thresholds, self-supervised weights and hyperparameters without test-period data.
- Walk-forward tests across market regimes; hold out selected assets/brokers where data permits.
- Compare persistence/naive and CPU baselines against complex neural models under equivalent data, costs and validation.
- Forecast metrics: MAE/Huber for returns, directional metrics and calibrated probabilistic scores; evaluate regime labels separately.
- Portfolio metrics: net returns, max drawdown, risk-adjusted returns, turnover, tail losses, exposure and performance after realistic costs.
- Repeated seeds, stress scenarios, uncertainty estimates and complete audit trail; do not tune against the final held-out test set.
- Evaluate actual execution against bid/ask and broker constraints. A bar's close is only available after the bar completes.

## R07 — Risk and compute assumptions

The user's preliminary objective is high return with 20% max drawdown as a design limit relative to equity high-water mark. A Risk Engine must be independent of the model. Gaps and slippage may exceed that level, so risk limits are controls, not guarantees. Other exposure/position and execution limits remain unresolved.

Colab budget is 200 CU initially. Avoid large pretraining runs until measured dataset size, throughput, memory and runtime availability are understood. Benchmark compact models first; retain checkpoints and budget for validation. [Google Colab resource FAQ](https://research.google.com/colaboratory/faq.html).

## R08 — Unresolved research questions

- Broker-specific history and actual volume coverage?
- Which assets and time periods are available, and can data be used for training legally/contractually?
- How much predictive information survives aggregation into adaptive bars?
- Which backbone wins against simple baselines under the same compute budget?
- Does universal training improve held-out asset performance?
- Does the policy improve net performance after realistic costs while staying within risk limits?
- Can periodic retraining improve forward performance without catastrophic forgetting?

Record each experiment with dataset snapshot, configuration, code revision, seeds, compute consumption, results, limitations, and a decision. No benchmark has yet been run in A-nanTa.
