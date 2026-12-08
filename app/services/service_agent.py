"""Adapter from the Streamlit UI to the LangGraph agent."""

from src.agent import run_agent
from langchain_core.messages import AIMessage, HumanMessage
from src.query_understanding import understand_query


REQUIRED_PREDICTION_FIELDS = {
    "person_age", "person_income", "person_home_ownership",
    "person_emp_length", "loan_intent", "loan_amnt",
    "loan_percent_income", "cb_person_default_on_file",
    "cb_person_cred_hist_length",
}


def _safe_display_message(message, logs=None):
    """Never expose raw model function-call payloads in the chat UI."""
    text = str(message or "").strip()
    markers = ('"type":"function"', '"function"', '"parameters"')
    if not any(marker in text for marker in markers):
        # A general policy answer can contain useful factors while the small
        # model incorrectly labels the whole response as "Not stated".
        # Normalize that contradiction into a concise, truthful answer.
        lower = text.lower()
        has_general_evidence = all(
            term in lower for term in ("dti", "income", "credit history")
        )
        if "status: not stated" in lower and has_general_evidence:
            return (
                "General policy evidence indicates that loan risk is affected by income stability, manageable DTI or loan-to-income burden, credit history, previous defaults, requested amount, and purpose-specific limits.\n\n"
                "This information comes from the ChromaDB policy search. A specific applicant risk cannot be determined without complete applicant data and an ML prediction."
            )
        return text
    successful_tools = [entry.get("tool") for entry in (logs or []) if entry.get("tool_output")]
    evidence = ", ".join(successful_tools) if successful_tools else "no completed tool result"
    return (
        "I could not produce a grounded answer from the available information. "
        f"There was {evidence}."
    )


def _incomplete_specific_risk_question(question, applicant_data):
    text = question.lower()
    prediction_terms = {
        "risk", "risky", "default", "prediction", "predict",
        "probability", "borrower", "credit score",
    }
    specific_terms = {
        "this loan", "my loan", "this applicant", "my application",
        "for a", "for my", "calculate", "estimate",
    }
    asks_specific_prediction = bool(
        prediction_terms.intersection(text.split())
        and (any(term in text for term in specific_terms) or any(ch.isdigit() for ch in text))
    )
    return asks_specific_prediction and not applicant_data


def _general_risk_answer(question):
    text = question.lower()
    risk_terms = {"risk", "risky", "default", "credit", "borrower"}
    general_terms = {"what", "why", "which", "factors", "affect", "makes", "cause"}
    if risk_terms.intersection(text.split()) and general_terms.intersection(text.split()) and not _incomplete_specific_risk_question(question, None):
        return {
            "status": "ok",
            "message": (
                "A loan may be considered riskier when the requested amount is high compared with income, the applicant has a high loan-to-income or DTI burden, unstable employment or income, a short credit history, previous defaults, or a loan purpose with additional eligibility requirements. The ML model combines applicant features to estimate default risk.\n\n"
                "The project features include person_income, loan_amnt, loan_percent_income, person_emp_length, cb_person_cred_hist_length, and cb_person_default_on_file. This is a general explanation, not a prediction for a specific applicant."
            ),
            "logs": [],
            "iterations": 0,
        }
    return None


def _simple_conversation_answer(question):
    text = " ".join(question.lower().strip().split())
    if text in {"hi", "hello", "hey", "can you help me", "help me", "are you there"}:
        return {
            "status": "ok",
            "message": (
                "Of course. I can help with credit-risk estimates, loan-policy questions, "
                "loan requirements, and explanations of previous applications. What would you like to know?"
            ),
            "logs": [],
            "iterations": 0,
        }
    if text in {"thanks", "thank you", "ok", "okay"}:
        return {
            "status": "ok",
            "message": "You’re welcome. Let me know if you need help with another credit-risk question.",
            "logs": [],
            "iterations": 0,
        }
    return None


def _general_loan_answer(question):
    text = question.lower()
    calculation_terms = {
        "calculate", "calculated", "calculation", "monthly payment",
        "installment", "interest", "loan amount", "repayment", "dti",
    }
    if not calculation_terms.intersection(text.split()) and not any(
        term in text for term in ("how is the loan", "how do i calculate", "how are loans")
    ):
        return None


def _direct_graph_answer(question, understanding):
    """Execute a high-confidence graph request without fragile model tool JSON."""
    product = understanding.get("entities", {}).get("product")
    if understanding.get("intent") != "graph_query" or not product:
        return None
    text = question.lower()
    query_type = "product_policies" if any(word in text for word in ("policy", "policies", "govern")) else "product_requirements"
    try:
        from src.agent_tools import query_lending_graph
        result = query_lending_graph.invoke({
            "query_type": query_type,
            "product": product,
            "query": question,
        })
        if result.get("status") != "ok":
            return {
                "status": "ok",
                "message": "I could not retrieve the education-loan requirements from Neo4j. Please make sure Neo4j is running and the graph has been built.",
                "logs": [{"iteration": 1, "action": "tool_call", "tool": "query_lending_graph", "tool_input": {"query_type": query_type, "product": product}, "tool_output": result}],
                "iterations": 1,
            }
        data = result.get("result", {})
        if query_type == "product_requirements":
            documents = data.get("documents", [])
            conditions = data.get("eligibility_conditions", [])
            parts = [f"For the {data.get('product', product)}:"]
            if documents:
                parts.append("Documents that may be required: " + "; ".join(documents) + ".")
            if conditions:
                parts.append("Eligibility conditions include: " + "; ".join(conditions) + ".")
            return {
                "status": "ok",
                "message": "\n\n".join(parts) + " These are sample project requirements and may depend on the lender.",
                "logs": [{"iteration": 1, "action": "tool_call", "tool": "query_lending_graph", "tool_input": {"query_type": query_type, "product": product}, "tool_output": result}],
                "iterations": 1,
            }
        return {
            "status": "ok",
            "message": f"The policies connected to the {data.get('product', product)} are: {', '.join(data.get('policies', []))}.",
            "logs": [{"iteration": 1, "action": "tool_call", "tool": "query_lending_graph", "tool_input": {"query_type": query_type, "product": product}, "tool_output": result}],
            "iterations": 1,
        }
    except Exception:
        return {
            "status": "ok",
            "message": "I could not retrieve those requirements because the graph service is unavailable. Please start Neo4j and build the graph, then try again.",
            "logs": [],
            "iterations": 0,
        }
    return {
        "status": "ok",
        "message": (
            "A loan calculation normally depends on the requested principal, interest rate, "
            "repayment period, payment frequency, and any applicable fees. The project also "
            "considers the requested amount compared with income and the applicant's DTI or "
            "loan-to-income burden. An exact monthly payment or risk estimate cannot be "
            "calculated without the required loan and applicant values."
        ),
        "logs": [],
        "iterations": 0,
    }


def ask_agent(question, chat_history=None, applicant_data=None, application_history=None):
    question_lower = question.lower()
    understanding = understand_query(
        question,
        [item.get("content", "") for item in (chat_history or []) if isinstance(item, dict)],
    )
    simple_answer = _simple_conversation_answer(question)
    if simple_answer:
        return simple_answer
    loan_answer = _general_loan_answer(question)
    if loan_answer:
        return loan_answer
    graph_answer = _direct_graph_answer(question, understanding)
    if graph_answer:
        return graph_answer
    general_answer = _general_risk_answer(question)
    if general_answer:
        return general_answer
    if understanding["intent"] == "prediction" and not applicant_data and understanding["missing_fields"]:
        return {
            "status": "ok",
            "message": (
                "The specific risk cannot be determined because the required applicant information is incomplete. "
                "Please provide the complete applicant fields through the application form."
            ),
            "logs": [],
            "iterations": 0,
        }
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
    logs = result.get("logs", [])
    answer = result.get("answer", "The assistant could not answer that question.")
    if any("error" in str(entry.get("tool_output", "")).lower() for entry in logs):
        answer = (
            "I could not determine that from the available project information. "
            "The question may be incomplete or may require information that is not "
            "available in the current tools."
        )
    return {
        "status": result.get("status", "error"),
        "message": _safe_display_message(answer, logs),
        "logs": logs,
        "iterations": result.get("iterations", 0),
    }
