# CreditLens | Credit Risk Assessment Assistant

CreditLens is a local, educational credit-risk assessment application. It combines a Streamlit applicant workspace, a saved XGBoost model, sample-policy retrieval, a Neo4j loan knowledge graph, and a LangGraph conversational assistant.

> **Decision support only:** a model score is an estimate, not a loan approval or rejection. This project is not a lending, underwriting, or compliance system.

## What is in this branch

The `langgraph-agent` line builds on the current `main` application: it includes the Streamlit UI, XGBoost assessment pipeline, SQLite account/application history, and Neo4j graph integration. It adds the LangGraph agent, local Ollama integration, ChromaDB policy retrieval, and their tests. `Phase_2` contains earlier RAG work that predates the current Neo4j implementation; this line carries the RAG integration forward alongside the current application, so you do not need to check out `Phase_2`.

## Capabilities

- **Applicant assessment:** a guided, three-step form validates applicant data and uses the saved XGBoost pipeline to return a probability estimate, predicted class, risk category, and decision threshold.
- **Accounts and history:** sign-up/sign-in and submitted application records are stored locally in SQLite. Users can review previous submissions; submitted applications cannot be edited.
- **Conversational assistant:** a LangGraph workflow chooses among three tools based on the question:
  - `credit_risk_prediction` calls the existing model and requires all nine model features: age, income, home ownership, employment length, loan purpose, loan amount, loan-to-income ratio, prior-default indicator, and credit-history length.
  - `search_lending_policies` searches sample policy Markdown documents in ChromaDB.
  - `query_lending_graph` queries Neo4j for loan products, requirements, policies, comparisons, grade information, and dataset-derived product risk statistics.
- **Grounded tool loop:** LangGraph tracks messages, tool results, execution logs, and the tool-round count. Conditional routing sends tool calls to a tool node and returns results to the LLM. The workflow allows up to five tool rounds, then requests a final response without more tools.
- **Streamlit chat:** the chatbot is part of the application and can use the current submitted assessment and the signed-in user's saved application history when relevant.

## Architecture

```mermaid
flowchart LR
    U[Applicant or analyst] --> UI[Streamlit workspace]
    UI -->|assessment| ML[XGBoost pipeline]
    UI -->|account and application history| DB[(SQLite)]
    UI -->|chat| LG[LangGraph state graph]
    LG --> LLM[Ollama chat model]
    LLM -->|conditional tool calls| TN[LangGraph tool node]
    TN --> ML
    TN --> RAG[ChromaDB policy retrieval]
    TN --> KG[Neo4j knowledge graph]
    TN -->|tool results and logs| LG
    LG -->|final answer| UI
```

The Neo4j graph models loan products, illustrative documents, eligibility conditions, policies, and grade relationships. Product/grade statistics are calculated from the cleaned credit-risk dataset; the graph's policy, document, and eligibility content is educational example data.

## Setup

### Prerequisites

- Windows with Python 3 and PowerShell (commands below use the project virtual environment directly).
- Ollama running locally for chatbot responses.
- A Neo4j instance only if you want to use graph queries or build the graph.

The saved model artifact is included, so ordinary model inference does not require the raw training CSV. The raw and processed CSV files are excluded or absent from this checkout; model retraining and graph rebuilding require obtaining the source dataset first (see [Model and data workflow](#model-and-data-workflow)).

### Install Python dependencies

From the repository root:

```powershell
py -3 -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m pip install -r requirements-agent.txt
```

`requirements.txt` contains the base application and ML dependencies. `requirements-agent.txt` contains the additional LangGraph, Ollama integration, ChromaDB, and related packages; install it after the base requirements.

### Configure local services

Copy the supplied environment template and edit the values for your local services:

```powershell
Copy-Item .env.example .env
```

Configure these variables in `.env` as needed:

| Variable | Purpose |
|---|---|
| `OLLAMA_BASE_URL` | Ollama server URL; the template uses `http://localhost:11434`. |
| `OLLAMA_MODEL` | Model tag available in your Ollama installation; the template uses `llama3.2:1b`. |
| `NEO4J_URI` | Neo4j Bolt connection URI. |
| `NEO4J_USER` | Neo4j username. |
| `NEO4J_PASSWORD` | Password for that Neo4j user. |
| `NEO4J_DATABASE` | Database used for graph queries and graph builds. |
| `CREDITLENS_SEEDED_EMAIL` | Optional email for the app's local seed account. |
| `CREDITLENS_SEEDED_PASSWORD` | Optional password for the app's local seed account. |

Set your own Neo4j credentials; do not rely on code defaults for a shared or production database. The seed-account variables are used when the local SQLite database does not already contain that account. The application also provides a sign-up flow. Keep `.env` out of version control.

Install/start [Ollama](https://ollama.com), then download the configured model once:

```powershell
ollama pull llama3.2:1b
```

No hosted LLM API key is required by the current Ollama implementation. The Ollama service and model must be available when you use the chatbot; the Streamlit application and standalone ML/RAG functions can be used without a live LLM.

For Neo4j features, start a Neo4j instance, create or select a database, and configure the connection variables above. Neo4j is optional for the main application; graph tool calls will need a reachable database with the graph built.

### Run the application

```powershell
.\.venv\Scripts\python.exe -m streamlit run app/main.py
```

Open the local address printed by Streamlit. Create an account in the sign-up screen or use the locally seeded account configured for your environment.

## Model and data workflow

The project expects the original dataset at `data/raw/credit_risk_dataset.csv`. Cleaning writes `data/processed/credit_risk_cleaned.csv`; training saves the complete preprocessing and XGBoost pipeline to `models/credit_risk_xgboost.joblib`.

After obtaining the source dataset, run:

```powershell
.\.venv\Scripts\python.exe -m src.cleaning
.\.venv\Scripts\python.exe -m src.train
```

Both CSV paths are currently missing from this checkout. The existing model artifact supports inference, but training cannot be repeated until the source data is supplied. The project records historical model metrics in [docs/metrics.md](docs/metrics.md); those results describe the dataset and evaluation recorded there, not a guarantee of future performance.

## Optional: build the Neo4j graph

Graph construction requires a running Neo4j instance, valid `.env` connection settings, and `data/processed/credit_risk_cleaned.csv` (generated by the cleaning step above). Use a dedicated, disposable database for this project: **the graph builder defaults to `reset=True` and deletes every node in the selected database before rebuilding it.**

```powershell
.\.venv\Scripts\python.exe -m src.graph_build
```

The graph's aggregate product and grade statistics reflect the dataset used to build it. Documents, conditions, and policy relationships are illustrative examples, not official lender requirements.

## Optional: policy retrieval

Policy source files are in `policies/data/rag/`. To build or refresh the persistent ChromaDB collection:

```powershell
.\.venv\Scripts\python.exe -m rag.ingest
```

Search without running the Streamlit app or the LLM:

```powershell
.\.venv\Scripts\python.exe -c "from rag.retriever import policies_search; print(policies_search('What guidance is available about debt-to-income ratio?'))"
```

The local embedding function is deterministic token hashing: it hashes tokens into fixed-length vectors and compares them with cosine distance. It is **not** a pretrained semantic embedding model, and its retrieval quality is limited; similar wording or concepts are not guaranteed to match as they would with a trained semantic encoder. No embedding-model download or API key is needed.

## Tests and recorded evidence

Run the automated suite with:

```powershell
.\.venv\Scripts\python.exe -m pytest -q
```

The repository contains a recorded prior test run in `tests/logs/final_test_run.txt` (35 passed, with one XGBoost compatibility warning). This README update did not run the tests. Agent workflow tests use a scripted fake LLM and mocked tool integrations; they cover graph routing, tool logging, and the five-round cap, but **do not establish live Ollama end-to-end behavior**. Neo4j integration tests require a reachable database with the graph built and may be skipped when Neo4j is unavailable. The checked-in `tests/logs/rag_eval.log` records 19 top-three hits on its fixed set of 20 questions; this narrow result is not a general measure of semantic retrieval quality.

## 