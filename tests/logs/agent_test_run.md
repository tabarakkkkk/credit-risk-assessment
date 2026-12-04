# Test Evidence

## Automated tests

The completed automated test run produced:

```text
35 passed
```

Breakdown:

- `tests/test_validation.py`: 10 passed
- `tests/test_predict.py`: 5 passed
- `tests/test_agent_tools.py`: 4 passed
- `tests/test_agent.py`: 9 passed
- `tests/test_graph_tool.py`: 7 passed after Neo4j was started

## Independent tool evidence

- ML prediction returned a probability, predicted class, label, risk category,
  and threshold.
- ChromaDB returned passages from `required_documents.md`.
- Neo4j built `36 nodes, 135 relationships` and returned six loan products.

## Live agent evidence

Run the following after starting Ollama and record the response below:

```powershell
python -c "from src.agent import run_agent; print(run_agent('What documents are required for an education loan?'))"
```
