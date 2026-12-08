# CreditLens Project Documentation

## Table of Contents

1. [Project Overview](#1-project-overview)
2. [System Architecture](#2-system-architecture)
3. [Data Collection and Understanding](#3-data-collection-and-understanding)
4. [Data Cleaning and Preprocessing](#4-data-cleaning-and-preprocessing)
5. [Machine Learning Pipeline](#5-machine-learning-pipeline)
6. [RAG Pipeline](#6-rag-pipeline)
7. [Vector Database — ChromaDB](#7-vector-database--chromadb)
8. [LLM Agent](#8-llm-agent)
9. [System Integration](#9-system-integration)
10. [Testing and Evaluation](#10-testing-and-evaluation)
11. [Deployment and Execution](#11-deployment-and-execution)
12. [Conclusion and Future Improvements](#12-conclusion-and-future-improvements)
13. [References and Appendices](#13-references-and-appendices)

## 1. Project Overview

CreditLens is a Streamlit credit-risk assessment application with a local LLM assistant. The agent dynamically selects three independently working tools: an ML prediction tool, a ChromaDB policy-search tool, and a Neo4j graph-query tool.

### Problem statement

Credit-risk questions may require numerical prediction, policy-document retrieval, or structured relationship queries. The project routes each request to the appropriate tool and grounds the response in tool results.

### Objectives

- Prepare data and train a classification model.
- Return structured applicant-risk predictions.
- Store and semantically retrieve sample lending policies.
- Build and query a loan-product graph.
- Implement LangGraph state, nodes, routing, logging, error handling, and termination.

### Scope and limitations

This is an educational decision-support project. The prediction is not a lending approval decision. Policies are sample policies, not official banking rules. Neo4j and Ollama must be running for live demonstrations. The local embedding method is optimized for reproducibility rather than maximum retrieval quality.

## 2. System Architecture

```mermaid
flowchart TD
    U[User] --> UI[Streamlit GUI or CLI]
    UI --> A[LangGraph Agent]
    A --> L[LLM Node: Ollama]
    L -->|conditional tool calls| T[LangGraph Tool Node]
    T --> ML[ML Prediction]
    T --> RAG[ChromaDB Search]
    T --> G[Neo4j Query]
    ML --> T
    RAG --> T
    G --> T
    T --> L
    L --> F[Grounded Answer]
    F --> UI
```

| Component | Main locations |
|---|---|
| Streamlit UI and services | `app/main.py`, `app/services/` |
| ML pipeline | `src/cleaning.py`, `src/preprocessing.py`, `src/train.py`, `src/predict.py` |
| RAG pipeline | `rag/ingest.py`, `rag/retriever.py`, `rag/eval.py` |
| ChromaDB | `rag/chroma_db/` |
| Neo4j | `src/graph_build.py`, `src/graph_tool.py` |
| Agent | `src/agent.py`, `src/agent_state.py`, `src/agent_tools.py` |
| Tests and logs | `tests/`, `tests/logs/` |

### Workflow

The LLM node reads the question and state, selects tools, and routes calls to the LangGraph `ToolNode`. Tool results are added to state and logs. The LLM then produces a grounded response. The graph stops early when no more tools are needed and never exceeds five tool rounds. See [architecture.md](architecture.md).

## 3. Data Collection and Understanding

### Source

```text
data/raw/credit_risk_dataset.csv
```

### Features

Numerical features: `person_age`, `person_income`, `person_emp_length`, `loan_amnt`, `loan_percent_income`, and `cb_person_cred_hist_length`.

Categorical features: `person_home_ownership`, `loan_intent`, and `cb_person_default_on_file`.

Target: `loan_status`.

The source also contains fields such as `loan_grade` and `loan_int_rate`; these remain available for the cleaned dataset and graph statistics but are not current ML inputs.

### EDA status

There is no separate EDA notebook. Data understanding is implemented through the cleaning summary, missing-value report, feature definitions, training metrics, and graph statistics in `src/cleaning.py`, `src/preprocessing.py`, and `src/train.py`.

## 4. Data Cleaning and Preprocessing

`src/cleaning.py` removes exact duplicates, removes ages above 100, converts impossible employment lengths to missing, imputes numeric columns with medians, imputes categorical columns with modes, and writes:

```text
data/processed/credit_risk_cleaned.csv
```

`src/preprocessing.py` builds the model transformer:

- Numeric: median imputation and `StandardScaler`
- Categorical: most-frequent imputation and `OneHotEncoder(handle_unknown="ignore")`

The training pipeline fits preprocessing on the training split to avoid evaluation leakage.

Run:

```powershell
python -m src.cleaning
```

The script prints duplicates, invalid values, imputation counts, final rows, and missing values. The current cleaned output is intended to contain zero missing values.

## 5. Machine Learning Pipeline

### Problem and model

The task is binary default-risk classification. `src/train.py` uses an 80/20 stratified split with `random_state=42` and trains an XGBoost `XGBClassifier` with a binary-logistic objective. Class imbalance is handled with `scale_pos_weight`.

Important settings include `n_estimators=300`, `max_depth=5`, `learning_rate=0.05`, `subsample=0.8`, `colsample_bytree=0.8`, and `random_state=42`.

### Artifact and prediction

The complete preprocessing-plus-classifier pipeline is saved to:

```text
models/credit_risk_xgboost.joblib
```

`src/predict.py` validates input and returns `default_probability`, `predicted_class`, `predicted_label`, and `risk_category`. The agent wrapper is `credit_risk_prediction` in `src/agent_tools.py`.

### Evaluation

The training script reports accuracy, precision, recall, F1, ROC-AUC, confusion matrix, and classification report. The latest recorded run was approximately:

```text
Accuracy: 0.8544
Precision: 0.6416
Recall: 0.7574
F1-score: 0.6947
ROC-AUC: 0.9010
```

Run:

```powershell
python -m src.train
python -m pytest tests/test_predict.py -q
```

### Popular questions

- **Why classification?** The target contains default and non-default classes.
- **Why save preprocessing with the model?** Prediction must use the same transformations as training.
- **What happens with missing input?** `src/validation.py` rejects missing required fields; allowed employment missingness is handled by preprocessing.
- **Is this an approval decision?** No; it is an estimate for educational decision support.

## 6. RAG Pipeline

Policy documents are stored in `policies/data/rag/`. `rag/ingest.py` reads the Markdown files, splits them with `RecursiveCharacterTextSplitter` into approximately 700-character chunks with 100-character overlap, adds metadata, creates embeddings, and stores the chunks.

`rag/retriever.py` embeds a query and returns the best passages with source, topic, section, and score. `search_lending_policies` in `src/agent_tools.py` exposes retrieval to the agent.

The response-generation LLM receives structured matches through LangGraph state. The system prompt tells it not to invent policy facts or sources.

The embedding method is `LocalHashEmbeddingFunction` in `rag/ingest.py`: deterministic, offline, 384-dimensional, and requiring no API key or model download.

## 7. Vector Database — ChromaDB

Configuration:

```text
Collection: loan_policies
Storage: rag/chroma_db/
Distance: cosine
```

Each chunk uses a SHA-256 ID, so repeated ingestion skips duplicates. Evaluation questions are in `rag/eval_questions.json`; evaluation is implemented in `rag/eval.py`. The project README records Hit@3 of 95% for the evaluation set.

Commands:

```powershell
python -m rag.ingest
python -c "from rag.retriever import policies_search; print(policies_search('What is the standard DTI range?'))"
python -m rag.eval
```

Popular questions:

- **Why ChromaDB?** It is a local persistent vector store for similarity search.
- **What is semantic search?** It retrieves by meaning and vector similarity instead of exact keywords.
- **How are duplicates prevented?** Stable SHA-256 chunk IDs are checked before insertion.

## 8. LLM Agent

### Model and tools

The agent uses the free local Ollama model `qwen2.5:3b`, configured by `OLLAMA_MODEL` and `OLLAMA_BASE_URL` in `.env`. This model is larger than the previous 1B model and is more reliable for natural-language answers and tool selection.

| Tool | Function | Purpose |
|---|---|---|
| ML | `credit_risk_prediction` | Applicant default-risk prediction |
| ChromaDB | `search_lending_policies` | Policy-document retrieval |
| Neo4j | `query_lending_graph` | Product, requirement, policy, and relationship queries |

### Nodes and state

`src/agent.py` contains the LLM node, LangGraph `ToolNode`, conditional routing, and five-round limit. `src/agent_state.py` stores messages, tool results, logs, final-answer information, and `iteration_count`.

### Routing and termination

`route_after_agent` routes to `tools` when the latest message has tool calls and to `END` when it does not. After tools run, the graph returns to the LLM. One iteration is valid and demonstrates early termination; five is the maximum, not a target.

### Error handling

The agent handles empty questions, missing ML fields, invalid values, unknown graph inputs, unavailable services, and tool exceptions. Tool wrappers return structured `status: ok` or `status: error` dictionaries.

Popular questions:

- **Does it always call all tools?** No, it dynamically selects relevant tools.
- **How does it avoid hallucination?** The system prompt requires tools first and forbids inventing tool results.
- **What happens after five rounds?** It produces a final answer and reports unresolved issues.
- **What is logged?** Iteration, action, tool, input, output, and tool-call ID.

## 9. System Integration

Tool selection is based on the request:

- Complete applicant features → ML
- Policy wording, DTI, repayment, or interest rate → ChromaDB
- Product requirements and relationships → Neo4j
- Combined request → one or more relevant tools

For:

```text
What requirements are connected to an education loan?
```

the agent should call:

```json
{
  "query_type": "product_requirements",
  "product": "EDUCATION"
}
```

The public interface is:

```python
run_agent(question: str, chat_history: list | None = None) -> dict
```

It returns `status`, `answer`, `logs`, and `iterations`.

## 10. Testing and Evaluation

| Area | Location or command |
|---|---|
| Prediction | `tests/test_predict.py` |
| Validation | `tests/test_validation.py` |
| Tool wrappers | `tests/test_agent_tools.py` |
| Neo4j | `tests/test_graph_tool.py` |
| LangGraph | `tests/test_agent.py` |
| RAG evaluation | `rag/eval.py`, `rag/eval_questions.json` |
| Logs | `tests/logs/` |

`tests/test_agent.py` verifies direct answers, routing, multiple tools, log matching, the five-round limit, errors, clean final text, and empty-question handling. It uses a fake model so the graph can be tested without Ollama.

Run the complete suite:

```powershell
python -m pytest -q
```

End-to-end demonstration should include an independent ChromaDB query, independent Neo4j query, ML prediction, live agent questions, missing information, and the execution log.

To save a live log:

```powershell
python -c "from src.agent import run_agent; print(run_agent('What requirements are connected to an education loan?'))" | Tee-Object tests\logs\agent_live_run.txt
```

## 11. Deployment and Execution

From the repository root:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python -m pip install -r requirements-agent.txt
Copy-Item .env.example .env
```

Set the real Neo4j password in `.env`:

```env
NEO4J_URI=bolt://localhost:7687
NEO4J_USER=neo4j
NEO4J_PASSWORD=your_actual_password
NEO4J_DATABASE=neo4j
OLLAMA_MODEL=qwen2.5:3b
OLLAMA_BASE_URL=http://localhost:11434
```

Prepare artifacts:

```powershell
python -m src.cleaning
python -m src.train
python -m rag.ingest
python -m src.graph_build
```

Neo4j Desktop must be running before `graph_build`. Ollama must be running at `http://localhost:11434` and contain the configured model:

```powershell
ollama list
```

Run the application:

```powershell
streamlit run app/main.py
```

Default seeded login:

```text
Email: analyst@creditlens.local
Password: CreditLens@2026
```

## 12. Conclusion and Future Improvements

### Achievements

- Complete cleaning, training, prediction, and saved ML artifact
- Persistent ChromaDB ingestion and semantic retrieval
- Neo4j entities, relationships, setup, and query tool
- LangGraph nodes, state, routing, logging, error handling, and limits
- Independent tests, agent tests, RAG evaluation, logs, README files, and architecture diagram
- Streamlit application and assistant GUI

### Limitations

- Local hash embeddings are simple.
- Small local LLMs may produce malformed tool-call formats; defensive normalization is included.
- Neo4j and Ollama are required for live demonstrations.
- The system is not a production lending-decision platform.

### Future improvements

- Use stronger local sentence-transformer embeddings.
- Add a formal EDA notebook and charts.
- Compare and calibrate multiple ML models.
- Add controlled live-service integration tests.
- Add answer citations linked directly to tool results.
- Add production secret management and access controls.

## 13. References and Appendices

### Project references

- [README.md](../README.md)
- [AGENT_SETUP.md](../AGENT_SETUP.md)
- [README_neo4j.md](../README_neo4j.md)
- [architecture.md](architecture.md)
- [metrics.md](metrics.md)
- [project_requirements_and_discussion_guide.md](project_requirements_and_discussion_guide.md)

### Important directories

```text
app/                    Streamlit application and services
data/raw/               Original dataset
data/processed/         Cleaned dataset
docs/                   Documentation and architecture
ml/                     ML service boundary
models/                 Saved ML artifacts
policies/data/rag/      Policy source documents
rag/                    ChromaDB ingestion, retrieval, evaluation
src/                    ML, graph, and agent implementation
tests/                  Tests and execution logs
```

### Team members

| No. | Student Name (Arabic) | Student ID | Degree /20 |
|---:|---|---|---:|
| 1 |  |  |  |

Complete the team table before submission.
