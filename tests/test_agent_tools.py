"""Offline unit tests for the LangGraph tool adapters."""
from unittest.mock import patch

from src.agent_tools import credit_risk_prediction, search_lending_policies, query_lending_graph


def test_ml_tool_calls_existing_prediction_function():
    expected = {"risk_category": "Lower Risk", "default_probability": 0.12}
    with patch("src.predict.predict_credit_risk", return_value=expected):
        result = credit_risk_prediction.invoke({"applicant_data": {"person_age": 30}})
    assert result["status"] == "ok"
    assert result["result"] == expected


def test_rag_tool_calls_existing_retriever():
    expected = [{"text": "Sample policy passage", "source": "sample.md", "score": 0.9}]
    with patch("rag.retriever.policies_search", return_value=expected):
        result = search_lending_policies.invoke({"query": "loan eligibility", "k": 3})
    assert result["status"] == "ok"
    assert result["matches"] == expected


def test_graph_tool_calls_existing_graph_function():
    expected = {"status": "ok", "query_type": "list_products", "result": []}
    with patch("src.graph_tool.query_graph", return_value=expected):
        result = query_lending_graph.invoke({"query_type": "list_products"})
    assert result == expected


def test_empty_rag_query_returns_error():
    result = search_lending_policies.invoke({"query": ""})
    assert result["status"] == "error"
