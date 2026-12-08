"""Conversational adapter from the Streamlit UI to the LangGraph agent."""

import re

from src.agent import run_agent
from langchain_core.messages import AIMessage, HumanMessage
from src.query_understanding import understand_query


REQUIRED_PREDICTION_FIELDS = {
    "person_age", "person_income", "person_home_ownership",
    "person_emp_length", "loan_intent", "loan_amnt",
    "loan_percent_income", "cb_person_default_on_file",
    "cb_person_cred_hist_length",
}

FIELD_LABELS = {
    "person_age": "age",
    "person_income": "yearly income",
    "person_home_ownership": "home ownership (RENT, OWN, MORTGAGE, or OTHER)",
    "person_emp_length": "employment length in years",
    "loan_intent": "loan purpose",
    "loan_amnt": "loan amount",
    "loan_percent_income": "loan-to-income percentage (0–1, for example 0.25)",
    "cb_person_default_on_file": "previous-default flag (Y or N)",
    "cb_person_cred_hist_length": "credit-history length in years",
}


def _number(value):
    return float(str(value).replace(",", "").replace("$", "").strip())


def _extract_applicant_data(text):
    """Extract model fields from ordinary conversational text.

    This is intentionally conservative: values are only added when the user
    labels them, so numbers in a normal question are not silently treated as
    applicant data.
    """
    text = " ".join(str(text or "").split())
    lower = text.lower()
    data = {}

    patterns = {
        "person_age": r"(?:age\s*(?:is|:|=)?\s*(\d{2,3})|(\d{2,3})\s*years?\s*old)",
        "person_income": r"(?:(?:yearly|annual|monthly)?\s*(?:income|salary)\s*(?:is|:|=)?\s*\$?([\d,]+(?:\.\d+)?)|earn(?:s)?\s*\$?([\d,]+(?:\.\d+)?)\s*(?:yearly|annually|per year))",
        "person_emp_length": r"(?:employment|job|work)\s*(?:length|history|experience)?\s*(?:is|:|=)?\s*(\d+(?:\.\d+)?)\s*(?:years?|yrs?)",
        "cb_person_cred_hist_length": r"(?:credit history|credit-history)\s*(?:length|is|:|=)?\s*(\d+(?:\.\d+)?)\s*(?:years?|yrs?)?",
        "loan_amnt": r"(?:loan|borrow|borrowing)\s*(?:amount|value)?\s*(?:is|of|:|=)?\s*\$?([\d,]+(?:\.\d+)?)",
        "loan_percent_income": r"(?:loan[- ]to[- ]income|loan[- ]income|dti)\s*(?:ratio|percentage|is|:|=)?\s*(\d+(?:\.\d+)?)\s*%?",
    }
    for field, pattern in patterns.items():
        match = re.search(pattern, lower)
        if match:
            try:
                value = _number(next(group for group in match.groups() if group is not None))
                if field == "loan_percent_income" and ("%" in match.group(0) or value > 1):
                    value /= 100
                data[field] = int(value) if field in {"person_age", "person_income", "loan_amnt", "cb_person_cred_hist_length"} and value.is_integer() else value
            except (TypeError, ValueError):
                pass

    home_values = {"rent": "RENT", "own": "OWN", "mortgage": "MORTGAGE", "other": "OTHER"}
    home_match = re.search(r"(?:home|housing|ownership)\s*(?:situation|ownership)?\s*(?:is|:|=)?\s*\b(rent|own|mortgage|other)\b", lower)
    if home_match:
        data["person_home_ownership"] = home_values[home_match.group(1)]

    intent_values = {
        "education": "EDUCATION", "student": "EDUCATION", "medical": "MEDICAL",
        "venture": "VENTURE", "business": "VENTURE", "personal": "PERSONAL",
        "debt consolidation": "DEBTCONSOLIDATION", "home improvement": "HOMEIMPROVEMENT",
    }
    for phrase, value in sorted(intent_values.items(), key=lambda item: -len(item[0])):
        if phrase in lower and ("loan" in lower or "purpose" in lower):
            data["loan_intent"] = value
            break

    default_match = re.search(r"(?:previous|prior)\s+default\s*(?:on file|history)?\s*(?:is|:|=)?\s*(yes|no|y|n|true|false)", lower)
    if default_match:
        data["cb_person_default_on_file"] = "Y" if default_match.group(1) in {"yes", "y", "true"} else "N"

    if "loan_percent_income" not in data and "loan_amnt" in data and "person_income" in data and data["person_income"]:
        data["loan_percent_income"] = round(data["loan_amnt"] / data["person_income"], 4)
    return data


def _missing_risk_answer(data):
    missing = sorted(REQUIRED_PREDICTION_FIELDS - set(data))
    labels = ", ".join(FIELD_LABELS[field] for field in missing)
    return {
        "status": "ok",
        "message": (
            "I can calculate the applicant's risk, but I still need: " + labels + ". "
            "You can send the values naturally in one message or several chat messages."
        ),
        "logs": [],
        "iterations": 0,
    }


def _data_collection_answer(data):
    """Acknowledge a free-text data message without inventing an answer."""
    collected = ", ".join(FIELD_LABELS[field] for field in sorted(data))
    missing = REQUIRED_PREDICTION_FIELDS - set(data)
    if missing:
        return {
            "status": "ok",
            "message": (
                f"Got it — I recorded {collected}. To calculate risk, I still need: "
                f"{', '.join(FIELD_LABELS[field] for field in sorted(missing))}. "
                "You can continue in natural language, then ask: ‘What is my risk?’"
            ),
            "logs": [],
            "iterations": 0,
        }
    return {
        "status": "ok",
        "message": "I recorded all required applicant details. Ask ‘What is my risk?’ and I will run the saved credit-risk model.",
        "logs": [],
        "iterations": 0,
    }


def _information_needed_answer(question):
    """Answer conceptual questions about model inputs, not prediction requests."""
    text = question.lower()
    conceptual = any(phrase in text for phrase in (
        "what information", "what data", "which fields", "what do you need",
        "required information", "needed to give", "needed for a reliable",
    ))
    risk_context = any(term in text for term in ("risk", "default", "applicant", "prediction", "estimate"))
    if not (conceptual and risk_context):
        return None
    return {
        "status": "ok",
        "message": (
            "To produce an applicant-specific risk estimate, the model needs nine inputs:\n\n"
            "- Age — the applicant's age.\n"
            "- Yearly income — income used to assess repayment capacity.\n"
            "- Home ownership — RENT, OWN, MORTGAGE, or OTHER.\n"
            "- Employment length — years in employment.\n"
            "- Loan purpose — such as EDUCATION, MEDICAL, PERSONAL, or VENTURE.\n"
            "- Loan amount — the requested principal.\n"
            "- Loan-to-income ratio — the loan amount relative to income, expressed from 0 to 1.\n"
            "- Previous default flag — whether a previous default is recorded (Y or N).\n"
            "- Credit-history length — years of credit history.\n\n"
            "These inputs allow the saved model to estimate default probability. They do not determine approval, and the model cannot give a specific score when required values are missing or invalid."
        ),
        "logs": [],
        "iterations": 0,
    }


def _risk_label_answer(question):
    text = question.lower()
    if "lower risk" in text:
        label = "Lower Risk"
        meaning = "The saved model classified the submitted applicant below its configured default-risk threshold."
    elif "higher risk" in text:
        label = "Higher Risk"
        meaning = "The saved model classified the submitted applicant at or above its configured default-risk threshold."
    else:
        return None
    return {
        "status": "ok",
        "message": (
            f"{label} is a model category, not a loan approval. {meaning} "
            "It is based on the applicant features used by this project, including income, loan amount, loan-to-income ratio, employment length, credit-history length, and previous-default status. "
            "The category is an estimate and should be reviewed with the probability, input data, and applicable lender policy."
        ),
        "logs": [],
        "iterations": 0,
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
    general_terms = {"what", "why", "which", "factors", "affect", "makes", "cause", "explain", "general"}
    product = "education" if "education" in text or "student" in text else None
    if risk_terms.intersection(text.split()) and (
        general_terms.intersection(text.split()) or "risk for" in text or "risk of" in text
    ) and not _incomplete_specific_risk_question(question, None):
        product_note = (
            " For an education loan, the project also considers education-specific eligibility, admission evidence, income stability, credit history, previous defaults, and the loan amount relative to income."
            if product == "education" else ""
        )
        return {
            "status": "ok",
            "message": (
                "A loan may be considered riskier when the requested amount is high compared with income, the applicant has a high loan-to-income or DTI burden, unstable employment or income, a short credit history, previous defaults, or a loan purpose with additional eligibility requirements. The ML model combines applicant features to estimate default risk.\n\n"
                "The project features include person_income, loan_amnt, loan_percent_income, person_emp_length, cb_person_cred_hist_length, and cb_person_default_on_file."
                + product_note + " This is a general explanation, not a prediction for a specific applicant."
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


def _incomplete_question(question):
    """Reject fragments before they can be interpreted as a real request."""
    text = " ".join(str(question or "").lower().split())
    if not text:
        return True
    fragments = {
        "what", "what is", "what are", "what only", "what is only", "how", "how?", "why",
        "which", "tell me", "explain", "only", "and", "then", "this",
        "ما", "ماذا", "كيف", "ليه", "ازاي", "ايه",
    }
    if text.rstrip("?") in fragments:
        return True
    words = text.rstrip("?").split()
    # A one- or two-word WH fragment without a domain noun is not answerable.
    return len(words) <= 2 and words[0] in {"what", "how", "why", "which", "ما", "ماذا", "كيف", "ليه", "ازاي", "ايه"}


def _cannot_determine():
    return {
        "status": "ok",
        "message": "The answer cannot be determined from that question alone. Please include the topic or the specific loan/applicant information you want me to use.",
        "logs": [],
        "iterations": 0,
    }


def _policy_answer(question):
    """Route policy wording directly to ChromaDB, without an LLM decision."""
    try:
        from src.agent_tools import search_lending_policies
        result = search_lending_policies.invoke({"query": question, "k": 4})
        if result.get("status") != "ok":
            return None
        matches = result.get("matches", [])
        if not matches:
            return {
                "status": "ok",
                "message": "The answer cannot be determined from the available policy documents because no relevant policy passage was found.",
                "logs": [{"iteration": 1, "action": "tool_call", "tool": "search_lending_policies", "tool_input": {"query": question, "k": 4}, "tool_output": result}],
                "iterations": 1,
            }
        lines = ["Based on the available project policy documents:"]
        for match in matches[:3]:
            source = match.get("source", "policy document")
            passage = re.sub(r"#{1,6}\s*", "", str(match.get("text", "")))
            passage = re.sub(r"\*{1,2}([^*]+)\*{1,2}", r"\1", passage)
            passage = " ".join(passage.split())
            if len(passage) > 650:
                passage = passage[:650].rsplit(" ", 1)[0] + "…"
            if passage:
                lines.append(f"- {passage}\n  Source: {source}")
        lines.append("These are educational project policies, not official lender rules.")
        return {
            "status": "ok",
            "message": "\n".join(lines),
            "logs": [{"iteration": 1, "action": "tool_call", "tool": "search_lending_policies", "tool_input": {"query": question, "k": 4}, "tool_output": result}],
            "iterations": 1,
        }
    except Exception:
        return None


def _prediction_answer(question, applicant_data):
    if not applicant_data:
        return None
    if REQUIRED_PREDICTION_FIELDS - set(applicant_data):
        return None
    text = question.lower()
    if not any(term in text for term in ("risk", "default", "predict", "probability", "assessment", "score")):
        return None
    try:
        from src.agent_tools import credit_risk_prediction
        result = credit_risk_prediction.invoke({"applicant_data": applicant_data})
        if result.get("status") != "ok":
            return {
                "status": "ok",
                "message": "I could not calculate the risk because the applicant data is invalid. " + str(result.get("message", "Please check the values and try again.")),
                "logs": [{"iteration": 1, "action": "tool_call", "tool": "credit_risk_prediction", "tool_input": {"applicant_data": applicant_data}, "tool_output": result}],
                "iterations": 1,
            }
        data = result["result"]
        return {
            "status": "ok",
            "message": f"For the submitted application, the model estimates a {data['default_probability']:.2%} probability of default. The predicted class is {data['predicted_label']} ({data['risk_category']}). This is an estimate, not an approval or rejection decision.",
            "logs": [{"iteration": 1, "action": "tool_call", "tool": "credit_risk_prediction", "tool_input": {"applicant_data": applicant_data}, "tool_output": result}],
            "iterations": 1,
        }
    except Exception as exc:
        return {
            "status": "ok",
            "message": f"I could not calculate the risk because the model rejected the applicant data: {type(exc).__name__}: {exc}",
            "logs": [],
            "iterations": 0,
        }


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
    return {
        "status": "ok",
        "message": (
            "A loan calculation normally depends on the requested principal, interest rate, "
            "repayment period, payment frequency, and applicable fees. The project also "
            "considers the requested amount compared with income and the applicant's DTI or "
            "loan-to-income burden. An exact payment or risk estimate cannot be calculated "
            "without the required values."
        ),
        "logs": [],
        "iterations": 0,
    }


def _direct_graph_answer(question, understanding):
    """Execute a high-confidence graph request without fragile model tool JSON."""
    product = understanding.get("entities", {}).get("product")
    text = question.lower()
    explicit_product_request = product and any(term in text for term in (
        "eligibility", "eligible", "requirements", "required documents", "documents", "compare",
    ))
    if (understanding.get("intent") != "graph_query" and not explicit_product_request) or not product:
        return None
    product_b = understanding.get("entities", {}).get("product_b", "")
    query_type = (
        "compare_products" if "compare" in text and product_b
        else "product_policies" if any(word in text for word in ("policy", "policies", "govern"))
        else "product_requirements"
    )
    try:
        from src.agent_tools import query_lending_graph
        result = query_lending_graph.invoke({
            "query_type": query_type,
            "product": product,
            "product_b": product_b,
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
        if query_type == "compare_products":
            first = data.get("a", {})
            second = data.get("b", {})
            return {
                "status": "ok",
                "message": (
                    f"Comparison of {first.get('product', product)} and {second.get('product', product_b)}: "
                    f"{first.get('documents', [])} and {second.get('documents', [])} are the listed document requirements. "
                    f"The first product has a default rate of {first.get('stats', {}).get('default_rate', 'not available')}; "
                    f"the second has {second.get('stats', {}).get('default_rate', 'not available')}. "
                    "These are sample project statistics and requirements."
                ),
                "logs": [{"iteration": 1, "action": "tool_call", "tool": "query_lending_graph", "tool_input": {"query_type": query_type, "product": product, "product_b": product_b}, "tool_output": result}],
                "iterations": 1,
            }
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
    if _incomplete_question(question):
        return _cannot_determine()
    question_lower = question.lower()
    user_history = [
        item.get("content", "") for item in (chat_history or [])
        if isinstance(item, dict) and item.get("role") == "user"
    ]
    extracted_data = _extract_applicant_data(" ".join(user_history + [question]))
    # Explicit form data wins over values inferred from chat text.
    conversation_data = {**extracted_data, **(applicant_data or {})}
    understanding = understand_query(
        question,
        [item.get("content", "") for item in (chat_history or []) if isinstance(item, dict)],
    )
    simple_answer = _simple_conversation_answer(question)
    if simple_answer:
        return simple_answer
    explicit_request = any(term in question_lower for term in (
        "?", "what", "how", "why", "explain", "tell", "risk", "default",
        "predict", "calculate", "policy", "document", "require", "eligible",
        "compare", "help",
    ))
    if extracted_data and not explicit_request:
        return _data_collection_answer(conversation_data)
    information_answer = _information_needed_answer(question)
    if information_answer:
        return information_answer
    risk_label_answer = _risk_label_answer(question)
    if risk_label_answer:
        return risk_label_answer
    explicit_policy = any(term in question_lower for term in (
        "policy", "policies", "guidance", "repayment", "interest rate",
        "dti", "collateral", "loan limit", "previous default policy",
    ))
    if explicit_policy:
        policy_answer = _policy_answer(question)
        if policy_answer:
            return policy_answer
    prediction_answer = _prediction_answer(question, conversation_data)
    if prediction_answer:
        return prediction_answer
    graph_answer = _direct_graph_answer(question, understanding)
    if graph_answer:
        return graph_answer
    if understanding["intent"] == "policy_search":
        policy_answer = _policy_answer(question)
        if policy_answer:
            return policy_answer
    if understanding["intent"] == "prediction" and (not conversation_data or REQUIRED_PREDICTION_FIELDS - set(conversation_data)):
        return _missing_risk_answer(conversation_data)
    loan_answer = _general_loan_answer(question)
    if loan_answer:
        return loan_answer
    general_answer = _general_risk_answer(question)
    if general_answer:
        return general_answer
    history_terms = (
        "previous application", "prior application", "last application", "application history",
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
