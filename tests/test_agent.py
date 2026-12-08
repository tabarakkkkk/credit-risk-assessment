"""Offline tests for the LangGraph agent loop in src/agent.py.

These tests do NOT call Ollama (or any LLM) and do NOT need Ollama running or network access.
We replace the LLM with a small FakeChatModel that returns a pre-scripted
sequence of messages, so we can test the actual StateGraph wiring:
routing, the iteration counter, the 5-iteration cap, and the execution log.

Neo4j/ChromaDB calls made by the tools are mocked too, so the whole suite
runs anywhere.

Run with:
    python -m pytest tests/test_agent.py -q
"""
from unittest.mock import patch

import pytest
from langchain_core.messages import AIMessage

from src.agent import run_agent


class FakeChatModel:
    """Stands in for ChatOllama. Returns responses from a queue, in order."""

    def __init__(self, responses):
        self._responses = list(responses)
        self.invoke_calls = 0

    def bind_tools(self, tools):
        # bind_tools() normally returns a new runnable; here the same fake
        # object is reused for both the tool-bound and plain LLM calls made
        # in src/agent.py.
        return self

    def invoke(self, messages):
        self.invoke_calls += 1
        if not self._responses:
            raise AssertionError(
                "FakeChatModel ran out of scripted responses "
                "(the agent asked the LLM more times than the test expected)"
            )
        return self._responses.pop(0)

    @property
    def exhausted(self):
        return len(self._responses) == 0


def _tool_call_message(name, args, call_id):
    return AIMessage(
        content="",
        tool_calls=[{"name": name, "args": args, "id": call_id, "type": "tool_call"}],
    )


def _patched_model(fake):
    return patch("src.agent._model", return_value=fake)


# ---------------------------------------------------------------------------
# Basic routing: no tool needed -> straight to END
# ---------------------------------------------------------------------------

def test_agent_answers_directly_when_no_tool_is_needed():
    fake = FakeChatModel([AIMessage(content="Hello! Ask me about credit risk anytime.")])
    with _patched_model(fake):
        result = run_agent("hi")

    assert result["status"] == "ok"
    assert result["iterations"] == 0
    assert result["logs"] == []
    assert "Hello" in result["answer"]


# ---------------------------------------------------------------------------
# One tool round, then a grounded final answer
# ---------------------------------------------------------------------------

def test_agent_calls_rag_tool_then_answers():
    tool_call = _tool_call_message(
        "search_lending_policies", {"query": "education loan documents", "k": 3}, "call_1"
    )
    final = AIMessage(content="You need an admission letter for an education loan.")
    fake = FakeChatModel([tool_call, final])

    fake_matches = [
        {"text": "An admission letter is required.", "source": "required_documents.md", "score": 0.95}
    ]
    with _patched_model(fake), patch(
        "rag.retriever.policies_search", return_value=fake_matches
    ):
        result = run_agent("What documents do I need for an education loan?")

    assert result["status"] == "ok"
    assert result["iterations"] == 1
    assert len(result["logs"]) == 1

    log = result["logs"][0]
    assert log["tool"] == "search_lending_policies"
    assert log["tool_input"]["query"] == "education loan documents"
    assert log["tool_output"] is not None
    assert "admission letter" in log["tool_output"].lower()
    assert "admission letter" in result["answer"].lower()


# ---------------------------------------------------------------------------
# Two different tools requested in the SAME turn: each call's log must be
# filled in with its own output (regression test for the tool_call_id fix).
# ---------------------------------------------------------------------------

def test_agent_logs_match_output_by_call_id_not_by_name():
    first_call = AIMessage(
        content="",
        tool_calls=[
            {
                "name": "query_lending_graph",
                "args": {"query_type": "list_products"},
                "id": "call_a",
                "type": "tool_call",
            },
            {
                "name": "search_lending_policies",
                "args": {"query": "collateral requirements"},
                "id": "call_b",
                "type": "tool_call",
            },
        ],
    )
    final = AIMessage(content="Here is what I found across both sources.")
    fake = FakeChatModel([first_call, final])

    graph_result = {"status": "ok", "query_type": "list_products", "result": [{"product": "EDUCATION"}]}
    rag_result = [{"text": "Collateral may be required for secured loans.", "source": "collateral_policy.md", "score": 0.8}]

    with _patched_model(fake), patch(
        "src.graph_tool.query_graph", return_value=graph_result
    ), patch("rag.retriever.policies_search", return_value=rag_result):
        result = run_agent("Compare loan products and tell me about collateral rules")

    assert result["status"] == "ok"
    assert result["iterations"] == 1
    assert len(result["logs"]) == 2

    by_tool = {entry["tool"]: entry for entry in result["logs"]}
    assert "EDUCATION" in by_tool["query_lending_graph"]["tool_output"]
    assert "collateral" in by_tool["search_lending_policies"]["tool_output"].lower()
    # Each log entry must carry its own output, not one copied onto the other.
    assert by_tool["query_lending_graph"]["tool_output"] != by_tool["search_lending_policies"]["tool_output"]


# ---------------------------------------------------------------------------
# The agent must stop after at most 5 tool rounds, never loop forever.
# ---------------------------------------------------------------------------

def test_agent_stops_after_five_tool_rounds_and_gives_a_final_answer():
    tool_rounds = [
        _tool_call_message("query_lending_graph", {"query_type": "list_products"}, f"call_{i}")
        for i in range(5)
    ]
    forced_final = AIMessage(
        content="I reached the iteration limit; here is what I found so far, "
                "and X is still unresolved."
    )
    fake = FakeChatModel(tool_rounds + [forced_final])

    graph_result = {"status": "ok", "query_type": "list_products", "result": []}
    with _patched_model(fake), patch("src.graph_tool.query_graph", return_value=graph_result):
        result = run_agent("Keep checking the graph again and again")

    assert result["status"] == "ok"
    assert result["iterations"] == 5
    assert len(result["logs"]) == 5
    assert fake.exhausted  # exactly 6 LLM calls total: 5 tool rounds + 1 forced final
    assert "unresolved" in result["answer"].lower() or "iteration limit" in result["answer"].lower()


# ---------------------------------------------------------------------------
# Tool errors must be captured in the log, not crash the graph.
# ---------------------------------------------------------------------------

def test_agent_survives_a_tool_exception():
    tool_call = _tool_call_message(
        "credit_risk_prediction", {"applicant_data": {"person_age": 30}}, "call_err"
    )
    final = AIMessage(content="I could not compute a prediction; please provide all required fields.")
    fake = FakeChatModel([tool_call, final])

    with _patched_model(fake), patch(
        "src.predict.predict_credit_risk", side_effect=ValueError("missing required field: loan_amnt")
    ):
        result = run_agent("What's my risk if I'm 30 years old?")

    assert result["status"] == "ok"  # the graph itself must not crash
    assert len(result["logs"]) == 1
    log = result["logs"][0]
    assert log["tool"] == "credit_risk_prediction"
    assert "error" in log["tool_output"].lower()


# ---------------------------------------------------------------------------
# Ollama and some other providers may return `content` as a list of blocks
# instead of a plain string, e.g. [{"type": "text", "text": "...",
# "extras": {"signature": "..."}}]. The final answer must be clean text,
# never a dump of that raw structure.
# ---------------------------------------------------------------------------

def test_agent_extracts_clean_text_from_block_style_content():
    block_style_message = AIMessage(
        content=[
            {
                "type": "text",
                "text": "Here is your risk estimate.",
                "extras": {"signature": "deadbeef" * 50},
            }
        ]
    )
    fake = FakeChatModel([block_style_message])
    with _patched_model(fake):
        result = run_agent("what's my risk?")

    assert result["status"] == "ok"
    assert result["answer"] == "Here is your risk estimate."
    assert "signature" not in result["answer"]
    assert "deadbeef" not in result["answer"]


# ---------------------------------------------------------------------------
# Guard clauses that must not even touch the LLM.
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("question", ["", "   ", None])
def test_empty_question_is_rejected_before_calling_the_llm(question):
    fake = FakeChatModel([])  # any invoke() call would raise -> proves LLM wasn't touched
    with _patched_model(fake):
        result = run_agent(question)

    assert result["status"] == "error"
    assert result["iterations"] == 0
    assert fake.invoke_calls == 0
