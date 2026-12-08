"""Model-independent query understanding and routing hints.

This layer deliberately uses concepts and entities rather than memorized full
questions. It gives the current local Ollama model a compact, validated
interpretation and provides safe clarification decisions before tool calls.
"""
import re
import unicodedata


MODEL_FIELDS = {
    "person_age", "person_income", "person_home_ownership",
    "person_emp_length", "loan_intent", "loan_amnt",
    "loan_percent_income", "cb_person_default_on_file",
    "cb_person_cred_hist_length",
}

FIELD_ALIASES = {
    "age": "person_age", "income": "person_income", "salary": "person_income",
    "monthly salary": "person_income", "loan amount": "loan_amnt",
    "amount": "loan_amnt", "employment": "person_emp_length",
    "job length": "person_emp_length", "purpose": "loan_intent",
    "home ownership": "person_home_ownership", "credit history": "cb_person_cred_hist_length",
    "previous default": "cb_person_default_on_file", "default history": "cb_person_default_on_file",
    "dti": "loan_percent_income", "loan to income": "loan_percent_income",
}

CONCEPTS = {
    "prediction": {"risk", "risky", "default", "prediction", "predict", "borrower", "probability", "تعثر", "مخاطر", "خطر"},
    "policy_search": {"policy", "policies", "eligibility", "eligible", "repayment", "interest", "rate", "dti", "collateral", "guidance", "سياسة", "فوائد", "سداد", "شروط"},
    "graph_query": {"relationship", "connected", "requires", "requirement", "documents", "product", "products", "compare", "graph", "علاقة", "متطلبات", "مستندات", "منتج"},
    "general": {"what", "why", "how", "explain", "factor", "factors", "calculate", "calculated", "ايه", "ازاي", "ليه", "اشرح"},
}


def normalize_query(text: str) -> str:
    text = unicodedata.normalize("NFKC", str(text or "")).lower()
    text = text.replace("أ", "ا").replace("إ", "ا").replace("آ", "ا")
    text = re.sub(r"[^\w\s%.-]", " ", text, flags=re.UNICODE)
    return re.sub(r"\s+", " ", text).strip()


def understand_query(question: str, history: list[str] | None = None) -> dict:
    normalized = normalize_query(question)
    context = normalize_query(" ".join(history or []))
    # Route from the current user turn first. Previous turns are context for
    # follow-ups, but must not override a new policy/product question.
    combined = f"{context} {normalized}".strip()
    tokens = set(normalized.split())
    scores = {
        intent: sum(1 for concept in concepts if concept in tokens or concept in combined)
        for intent, concepts in CONCEPTS.items()
    }
    current_scores = {
        intent: sum(1 for concept in concepts if concept in tokens or concept in normalized)
        for intent, concepts in CONCEPTS.items()
    }
    if max(current_scores.values(), default=0) > 0:
        scores = current_scores
    if scores["prediction"] and scores["general"] and not scores["graph_query"]:
        # "risk for an education loan" is a general product question, not a
        # prediction for a named applicant. Require applicant-specific wording
        # or numeric input before treating it as an ML prediction request.
        specific_prediction = any(x in combined for x in (
            "my", "this applicant", "my application", "borrower",
            "calculate", "predict", "probability",
        )) or bool(re.search(r"\b\d+(?:\.\d+)?\b", normalized))
        intent = "prediction" if specific_prediction else "general_risk"
    else:
        intent = max(scores, key=scores.get)
    confidence_key = "general" if intent == "general_risk" else intent
    confidence = scores[confidence_key] / max(1, sum(scores.values()))
    if scores[confidence_key] == 0 or confidence < 0.25:
        intent = "unknown"

    entities = {}
    numbers = [float(value) for value in re.findall(r"\b\d+(?:\.\d+)?\b", normalized)]
    if numbers:
        entities["numbers"] = numbers
    for alias, field in sorted(FIELD_ALIASES.items(), key=lambda item: -len(item[0])):
        if alias in combined:
            entities.setdefault("fields", []).append(field)
    products = []
    for value, canonical in {
        "education": "EDUCATION", "student": "EDUCATION", "medical": "MEDICAL",
        "personal": "PERSONAL", "business": "VENTURE", "venture": "VENTURE",
        "home improvement": "HOMEIMPROVEMENT",
    }.items():
        if value in combined:
            if canonical not in products:
                products.append(canonical)
    if products:
        entities["product"] = products[0]
        entities["products"] = products
        if len(products) > 1:
            entities["product_b"] = products[1]

    missing = sorted(MODEL_FIELDS - set(entities.get("fields", []))) if intent == "prediction" else []
    return {
        "normalized_query": normalized,
        "intent": intent,
        "confidence": round(confidence, 3),
        "entities": entities,
        "missing_fields": missing,
        "needs_clarification": intent == "unknown" or (intent == "prediction" and bool(missing)),
    }
