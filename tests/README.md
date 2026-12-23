# Notebook checks

Install the notebook dependencies, including `onnx` and `onnxruntime`, in a Python environment.

Run the synthetic simulator and gate regressions from the repository root

```bash
python3 tests/regressions_v6.py
```

The CPU smoke test uses the first 1.2 million rows of a real US30m CSV, a reduced model, and temporary outputs. Market data is not included in this repository.

```bash
US30M_DATA_DIR=/path/to/US30m_MT5 python3 tests/smoke_notebook_v6.py
```

Set `US30M_SAMPLE_CSV` to override the default filename `US30m_202601.csv.gz`. The smoke test checks PPO, ONNX parity, evaluation rejection and temporary ZIP packaging. Its synthetic approval is limited to the temporary test directory.
