"""Adapter from the Streamlit UI to the LangGraph agent."""

from src.agent import run_agent
from langchain_core.messages import AIMessage, HumanMessage


def ask_agent(question, chat_history=None, applicant_data=None, application_history=None):
    question_lower = question.lower()
    history_terms = (
        "previous", "prior", "last application", "application history",
        "submitted application", "my risk", "previous loan", "old application",
    )
    asks_about_history = any(term in question_lower for term in history_terms)
    if asks_about_history:
        if not application_history:
            return {
                "status": "ok",
                "message": "There are no saved applications in your account history yet.",
                "logs": [],
                "iterations": 0,
            }
        latest = application_history[0]
        message = (
            f"Your latest saved application was submitted on {latest.get('submitted', 'an unknown date')}. "
            f"The loan purpose was {latest.get('loan_purpose', 'not recorded')}, "
            f"the estimated default probability was {latest.get('default_probability', 'not recorded')}, "
            f"and the model category was {latest.get('risk_category', 'not recorded')} "
            f"({latest.get('predicted_label', 'not recorded')}). "
            "This is a model estimate, not a lending approval or rejection."
        )
        return {"status": "ok", "message": message, "logs": [], "iterations": 0}

    messages = []
    for item in chat_history or []:
        if isinstance(item, dict) and item.get("role") == "user":
            messages.append(HumanMessage(content=item.get("content", "")))
        elif isinstance(item, dict) and item.get("role") == "assistant":
            messages.append(AIMessage(content=item.get("content", "")))
    if applicant_data:
        question = (
            f"{question}\n\nThe current submitted applicant data is available for this turn. "
            f"Use it only if the user asks for an assessment: {applicant_data}"
        )
    if asks_about_history and application_history:
        question = (
            f"{question}\n\nThe signed-in user's saved application history is available below. "
            f"Use it only to answer questions about previous applications, and do not invent records: "
            f"{application_history}"
        )
    elif asks_about_history:
        question = (
            f"{question}\n\nThere are no saved applications in the signed-in user's history. "
            "If asked about previous applications, say that no saved history is available."
        )
    result = run_agent(question, chat_history=messages)
    return {
        "status": result.get("status", "error"),
        "message": result.get("answer", "The agent did not return an answer."),
        "logs": result.get("logs", []),
        "iterations": result.get("iterations", 0),
    }
