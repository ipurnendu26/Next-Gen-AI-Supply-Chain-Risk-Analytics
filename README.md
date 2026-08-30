# Supply Chain Risk Analytics Prototype

A modular Python portfolio project for exploring how heterogeneous signals can be prepared, analyzed and combined into supply-chain risk indicators. The repository demonstrates workflow orchestration, anomaly detection, forecasting interfaces, retrieval components, reporting and alerting.

## Data-source transparency

The current implementation intentionally mixes live and demonstration sources:

| Source | Current mode |
|---|---|
| Weather | Live Open-Meteo API |
| News | Live NewsData.io when NEWS_API_KEY is configured |
| Supplier KPIs | Deterministic simulated data |
| Logistics indicators | Deterministic simulated data |
| Financial indicators | Deterministic simulated data |

Simulated values are marked with data_mode = simulated in returned records. They must not be interpreted as live operational or market data.

## Pipeline

Data collection → validation → preprocessing → feature engineering → risk analysis → aggregation → recommendations → reports and alerts.

The workflow fails fast when a node raises an exception, preventing partial results from being reported as a successful run.

## Analytical components

- Isolation Forest interface for anomaly detection
- Prophet interface for time-series forecasting
- supplier, logistics and market scoring modules
- embeddings and vector-memory components
- sequential workflow orchestration
- Streamlit dashboard, HTML reporting and alert adapters

These components are a modular engineering prototype. The repository does not claim a validated production risk model or measured disruption-prediction improvement.

## Run a reproducible demo

    git clone https://github.com/ipurnendu26/Next-Gen-AI-Supply-Chain-Risk-Analytics.git
    cd Next-Gen-AI-Supply-Chain-Risk-Analytics
    python -m venv .venv
    source .venv/bin/activate
    pip install -r requirements.txt
    cp .env.example .env
    python main.py --no-news --no-weather --save-json output/demo.json

On Windows, activate with .venv\Scripts\activate. The no-news and no-weather flags produce an offline run using the clearly labeled simulated supplier, logistics and finance inputs.

## Optional live inputs

Add NEWS_API_KEY to .env to enable NewsData.io. Open-Meteo does not require a key. OPENAI_API_KEY and SLACK_WEBHOOK_URL are optional and should never be committed.

## Quality checks

    pip install pytest
    pytest -q
    python -m compileall aggregation analysis config data_fetching memory models output preprocessing utils workflow

GitHub Actions runs the lightweight collector tests and syntax checks on pushes and pull requests.

## Repository structure

- data_fetching/ — live and simulated connectors plus concurrent ingestion
- preprocessing/ — cleaning, features and embeddings
- analysis/ — risk, anomaly, forecasting and monitoring modules
- aggregation/ — validation and recommendations
- workflow/ — orchestration graph and nodes
- memory/ — similarity-search interfaces
- dashboard/ — Streamlit presentation
- output/ — reporting, alerts and history
- models/ — classical and deep-learning interfaces

## Limitations and next steps

Production use would require authenticated supplier systems, licensed market feeds, historical labeled disruptions, calibrated evaluation, persistence, observability, access control and deployment infrastructure. Those capabilities are not represented as complete here.

## License

MIT
