"""LangChain tool adapters for the existing ML, ChromaDB and Neo4j functions."""
import json
from langchain_core.tools import tool


@tool
def credit_risk_prediction(applicant_data: dict) -> dict:
    """Predict an applicant's credit default risk.

    applicant_data must contain all nine model features:
    person_age, person_income, person_home_ownership, person_emp_length,
    loan_intent, loan_amnt, loan_percent_income,
    cb_person_default_on_file, cb_person_cred_hist_length.
    """
    try:
        from src.predict import predict_credit_risk
        result = predict_credit_risk(applicant_data)
        return {"status": "ok", "tool": "ml_prediction", "result": result}
    except Exception as exc:
        return {"status": "error", "tool": "ml_prediction",
                "message": f"{type(exc).__name__}: {exc}"}


@tool
def search_lending_policies(query: str, k: int = 3) -> dict:
    """Search lending policy and financial guideline documents semantically.

    Use for questions about lending rules, loan requirements, eligibility,
    repayment, interest rates, collateral, debt-to-income, and required documents.
    """
    try:
        from rag.retriever import policies_search
        results = policies_search(query, k=max(1, min(int(k), 8)), min_score=0.0)
        return {"status": "ok", "tool": "chroma_rag", "query": query,
                "matches": results}
    except Exception as exc:
        return {"status": "error", "tool": "chroma_rag",
                "message": f"{type(exc).__name__}: {exc}"}


@tool
def query_lending_graph(
    query_type: str,
    product: str = "",
    product_b: str = "",
    grade: str = "",
) -> dict:
    """Query Neo4j for loan products, eligibility conditions, documents,
    lending policies, loan-grade information, product comparisons, or
    product default-risk statistics.

    query_type must be one of: list_products, product_requirements,
    product_policies, compare_products, grade_info, products_by_default_risk.
    """
    try:
        from src.graph_tool import query_graph
        return query_graph(
            query_type=query_type,
            product=product or None,
            product_b=product_b or None,
            grade=grade or None,
        )
    except Exception as exc:
        return {"status": "error", "tool": "neo4j",
                "message": f"{type(exc).__name__}: {exc}"}


AGENT_TOOLS = [
    credit_risk_prediction,
    search_lending_policies,
    query_lending_graph,
]
TOOLS_BY_NAME = {tool_.name: tool_ for tool_ in AGENT_TOOLS}
