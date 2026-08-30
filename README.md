# Supply Chain Risk Intelligence Platform

A modular analytics platform for collecting supply-chain signals, validating them, detecting anomalies, forecasting changes, assessing supplier risk, and presenting actionable results.

## Problem

Supply-chain decisions depend on fragmented operational, supplier, market, and logistics signals. This project organizes those inputs into a repeatable Python workflow so risks can be assessed consistently instead of through disconnected spreadsheets or scripts.

## Workflow

```text
External and sample data sources
    -> ingestion and validation
    -> preprocessing
    -> forecasting and anomaly detection
    -> supplier, logistics, and market analysis
    -> composite risk assessment
    -> report and dashboard outputs
```

## Capabilities

- Modular data-fetching and preprocessing components
- Supplier-performance monitoring
- Isolation Forest anomaly detection
- Prophet-based forecasting
- Logistics and market analysis
- Composite risk scoring and risk-factor explanations
- Reusable model-training modules
- Sequential workflow orchestration with shared state
- Streamlit and Plotly-oriented presentation components
- Structured logging and failure handling

## Technology stack

- Python, Pandas, NumPy
- Scikit-learn and Isolation Forest
- Prophet
- PyTorch
- Sentence Transformers
- Streamlit and Plotly
- ChromaDB and OpenAI dependencies for planned retrieval extensions

## Repository structure

```text
.
├── aggregation/
├── analysis/
├── config/
├── dashboard/
├── data_fetching/
├── memory/
├── models/
├── preprocessing/
├── utils/
├── workflow/
├── main.py
└── requirements.txt
```

## Running locally

```bash
python -m venv .venv
source .venv/bin/activate        # macOS/Linux
# .venv\Scripts\Activate.ps1   # Windows PowerShell
pip install -r requirements.txt
python main.py --help
python main.py
```

Review the configuration and data-source modules before running external integrations.

## Implementation accuracy

The current workflow is a custom Python orchestration layer built around a shared state and sequential nodes. It should not be described as a LangGraph implementation unless the repository is explicitly migrated to and tested with LangGraph.

OpenAI, ChromaDB, and sentence-transformer packages are included for planned semantic retrieval and memory capabilities. Portfolio claims should distinguish implemented functionality from roadmap items.

## Evaluation plan

A credible risk platform should be evaluated at multiple levels:

| Component | Suggested evidence |
|---|---|
| Forecasting | MAE, RMSE, MAPE and backtesting windows |
| Anomaly detection | Precision/recall on labeled or injected incidents |
| Supplier risk | Calibration, ranking quality and threshold sensitivity |
| Workflow | Failure recovery, latency and deterministic fixtures |
| Business usefulness | Lead time, false-alert rate and analyst review |

No production-impact percentage is claimed until supporting data and reproducible evaluation artifacts are committed.

## Current limitations

- Included workflows are portfolio-scale and require production data contracts for real deployment.
- Automated unit and integration tests are limited.
- External data availability and credentials affect reproducibility.
- Retrieval and agentic extensions are roadmap work unless demonstrated in source and tests.
- Generated outputs must not be interpreted as operational recommendations without domain review.

## Roadmap

- Add fixture-based tests for every analysis component
- Add time-series backtesting and model comparison
- Add schema validation and data-quality thresholds
- Add a tested LangGraph workflow or keep the custom orchestration terminology
- Add Docker and CI
- Add model and data lineage
- Add a sanitized end-to-end demonstration dataset

## Author

**Purnendu Kale**  
[LinkedIn](https://www.linkedin.com/in/purnendukale/) · [GitHub](https://github.com/ipurnendu26)
