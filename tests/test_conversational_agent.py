"""Mandatory GUI-agent scenarios exercised without a live Ollama server."""

from unittest.mock import patch

from app.services.service_agent import ask_agent


COMPLETE_APPLICANT = {
    "person_age": 30,
    "person_income": 50000,
    "person_home_ownership": "RENT",
    "person_emp_length": 5,
    "loan_intent": "EDUCATION",
    "loan_amnt": 10000,
    "loan_percent_income": 0.2,
    "cb_person_default_on_file": "N",
    "cb_person_cred_hist_length": 6,
}


def test_early_stop_single_tool_policy_question():
    matches = [{"text": "DTI should remain within the review range.", "source": "dti_policy.md", "score": 0.9}]
    with patch("rag.retriever.policies_search", return_value=matches):
        result = ask_agent("What does the DTI policy say?")

    assert result["status"] == "ok"
    assert result["iterations"] == 1
    assert [entry["tool"] for entry in result["logs"]] == ["search_lending_policies"]
    assert "DTI" in result["message"]


def test_missing_info_clarification_is_conversational():
    result = ask_agent("What is my risk?")

    assert result["status"] == "ok"
    assert "still need" in result["message"]
    assert "age" in result["message"]
    assert "income" in result["message"]


def test_free_text_applicant_details_can_produce_risk():
    history = [{
        "role": "user",
        "content": (
            "I am 30 years old, yearly income 50000, home ownership RENT, "
            "employment length 5 years, education loan amount 10000, "
            "loan-to-income 0.2, previous default N, credit history length 6 years"
        ),
    }]
    result = ask_agent("What is my risk?", chat_history=history)

    assert result["status"] == "ok"
    assert "probability of default" in result["message"]
    assert result["logs"][0]["tool"] == "credit_risk_prediction"


def test_invalid_input_is_reported_and_recoverable():
    invalid = {**COMPLETE_APPLICANT, "person_age": 12}
    result = ask_agent("Predict my risk.", applicant_data=invalid)

    assert result["status"] == "ok"
    assert "invalid" in result["message"].lower() or "between 18 and 100" in result["message"]
