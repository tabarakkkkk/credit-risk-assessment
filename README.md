# Credit Risk Assessment

A local educational credit-risk assessment application built with Streamlit and an XGBoost machine-learning pipeline. The application accepts applicant and loan information, validates the inputs, and returns a default probability, predicted class, risk category, and classification threshold.

> **Decision support only:** this tool provides an estimate, not a lending decision. It does not approve or reject applications and is not a lending, underwriting, or compliance system.

## Current `main` application

The current `main` branch contains:

- A Streamlit applicant-assessment interface in `app/main.py`
- Input validation in `src/validation.py`
- A complete preprocessing and XGBoost pipeline loaded from `src/predict.py`
- A saved model artifact at `models/credit_risk_xgboost.joblib`
- Optional Neo4j graph-building and graph-query utilities
- Unit and graph integration tests

The main application is not a LangGraph, ChromaDB, or agent-chat implementation. Those components are available only on the separate [`langgraph-agent` branch](https://github.com/tabarakkkkk/credit-risk-assessment/tree/langgraph-agent).

## Application features

### Streamlit assessment

The assessment form collects:

- Age
- Annual income
- Home ownership
- Employment length, or an unknown value
- Loan purpose
- Loan amount
- Loan-to-income ratio, calculated automatically
- Previous-default status
- Credit-history length

It returns:

- Estimated default probability
- `Default` or `Non-default` predicted class
- `Higher Risk` or `Lower Risk` category
- The model's decision threshold

The model estimate has not been independently calibrated for every real-world lending context, and the UI explicitly identifies it as informational rather than a lending decision.

### Optional Neo4j graph component

The Neo4j component is a knowledge-graph view of the project. It can model:

- Six loan products
- A-G loan grades
- Illustrative documents and eligibility conditions
- Illustrative policies
- Dataset-derived product and grade statistics

The relationship and node counts in the graph are determined by `src/graph_build.py`. Product and grade statistics are calculated from `data/processed/credit_risk_cleaned.csv`; documents, eligibility conditions, and policies are educational example content. They are not real bank requirements or legal lending rules.

See [README_neo4j.md](README_neo4j.md) for Neo4j-specific setup and usage.

## Setup

### Prerequisites

- Windows, macOS, or Linux
- Python 3
- PowerShell, or another shell with the commands adjusted for the active environment

### Create an environment and install dependencies

From the repository root:

```powershell
py -3 -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

On macOS or Linux, activate the environment with the appropriate command for the shell and run `python -m pip install -r requirements.txt`.

### Run the Streamlit app

```powershell
.\.venv\Scripts\python.exe -m streamlit run app/main.py
```

Open the local address printed by Streamlit.

The saved model artifact is checked in at `models/credit_risk_xgboost.joblib`, so ordinary inference does not require the raw dataset.

## Model and data workflow

The training scripts expect the following paths:

| File | Purpose | Repository status |
|---|---|---|
| `data/raw/credit_risk_dataset.csv` | Original source dataset | Not included in this checkout |
| `data/processed/credit_risk_cleaned.csv` | Cleaned dataset used for preprocessing and graph statistics | Not included in this checkout |
| `models/credit_risk_xgboost.joblib` | Saved complete preprocessing and XGBoost pipeline | Included |

The `.gitignore` rules exclude the raw and processed data directories. After obtaining the source dataset and placing it at `data/raw/credit_risk_dataset.csv`, run:

```powershell
.\.venv\Scripts\python.exe -m src.cleaning
.\.venv\Scripts\python.exe -m src.train
```

Cleaning removes exact duplicates and implausible ages and replaces employment-length values that exceed age with missing values. Training uses the existing train/test split and saves the complete pipeline to `models/credit_risk_xgboost.joblib`.

No performance or validation metrics are claimed here because the source dataset and clean evaluation evidence are not included in this checkout.

## Optional Neo4j setup

Neo4j is not required to run the Streamlit credit-risk assessment.

Copy `.env.example` to `.env`, then configure the local instance:

```env
NEO4J_URI=bolt://localhost:7687
NEO4J_USER=neo4j
NEO4J_PASSWORD=your_password_here
NEO4J_DATABASE=neo4j
```

Do not commit `.env`. The graph also requires `data/processed/credit_risk_cleaned.csv`, produced by `python -m src.cleaning` after the source dataset is supplied.

Build the graph from the repository root:

```powershell
.\.venv\Scripts\python.exe -m src.graph_build
```

> **Graph reset warning:** `src/graph_build.py` defaults to deleting all nodes in the configured Neo4j database before rebuilding. Use a dedicated, disposable database. Do not run the reset against a database containing unrelated data.

The builder creates illustrative documents, eligibility conditions, policies, and dataset-derived product and grade relationships. It does not create real lender rules or establish that a policy causes a default outcome.

Query the graph tool:

```powershell
.\.venv\Scripts\python.exe -m src.graph_tool
```

The tool supports:

- Listing loan products
- Reading product requirements
- Reading product policies
- Comparing products
- Reading grade information
- Ranking products by dataset-derived default rate

In Neo4j Browser, the full graph can be inspected with:

```cypher
MATCH (n)-[r]->(m)
RETURN n, r, m
```

## Testing

Run the tests from the repository root:

```powershell
.\.venv\Scripts\python.exe -m pytest -q
```

The Neo4j tests probe for a reachable database and skip when Neo4j is unavailable or the graph has not been built. These tests validate code behavior and integration assumptions; they do not measure real-world lending performance.

## Branch-specific agent implementation

The [`langgraph-agent` branch](https://github.com/tabarakkkkk/credit-risk-assessment/tree/langgraph-agent) contains a separate implementation described below for branch users only. It is not integrated into or claimed as part of `main`.

That branch includes:

- A LangGraph conversational assistant
- Local Ollama LLM integration
- ChromaDB policy retrieval
- Agent chat integrated into the Streamlit interface
- SQLite account and application-history support
- Tests for the agent workflow and integrations

This branch-specific environment uses additional dependencies and local services. Use the branch README for the exact branch setup. Do not apply branch-specific run instructions or environment variables to `main`.

For example, where the branch implementation may require Ollama and may use Neo4j and ChromaDB, `main` does not provide those agent-chat features. Neo4j remains optional and separate on `main`.

## Repository layout

```text
app/                  Streamlit application
models/               Saved model artifact
src/                  Prediction, validation, training, cleaning, and Neo4j utilities
tests/                Prediction, validation, and graph tests
README_neo4j.md       Neo4j component documentation
requirements.txt      Python dependencies
.env.example          Optional Neo4j environment-variable template
```

## Limitations

- The source CSV is absent, so retraining and graph rebuilding cannot be performed until it is supplied.
- The graph uses sample policy and eligibility content, not real institutional rules.
- The saved model is an educational risk estimate, not an independently calibrated lending decision.
- No hosted API is needed for the current `main` Streamlit application.