"""Graph query tool (Neo4j) for the credit risk agent.

`query_graph(query_type, ...)` always returns a JSON-serializable dict:
  {"status": "ok", "query_type": ..., "result": ...}   or
  {"status": "error", "message": ...}
It never raises, so the agent loop will not crash on bad input or DB errors.
"""

from src.graph_config import NEO4J_DATABASE, get_driver

_driver = None

QUERY_TYPES = [
    "list_products",
    "product_requirements",
    "product_policies",
    "compare_products",
    "grade_info",
    "products_by_default_risk",
]

PRODUCT_ALIASES = {
    "EDUCATION": "EDUCATION", "STUDENT": "EDUCATION",
    "MEDICAL": "MEDICAL",
    "VENTURE": "VENTURE", "BUSINESS": "VENTURE",
    "PERSONAL": "PERSONAL",
    "DEBTCONSOLIDATION": "DEBTCONSOLIDATION", "DEBT_CONSOLIDATION": "DEBTCONSOLIDATION",
    "HOMEIMPROVEMENT": "HOMEIMPROVEMENT", "HOME_IMPROVEMENT": "HOMEIMPROVEMENT",
}


def _run(cypher, **params):
    global _driver
    if _driver is None:
        _driver = get_driver()
    with _driver.session(database=NEO4J_DATABASE) as s:
        return [r.data() for r in s.run(cypher, **params)]


def _norm_product(name):
    if not isinstance(name, str) or not name.strip():
        return None
    key = name.strip().upper().replace(" ", "_").replace("-", "_")
    return PRODUCT_ALIASES.get(key) or PRODUCT_ALIASES.get(key.replace("_", ""))


def _requirements(intent):
    rows = _run("""
        MATCH (p:LoanProduct {intent: $i})
        RETURN p.name AS product,
          [(p)-[:REQUIRES_DOCUMENT]->(d) | d.description] AS documents,
          [(p)-[:HAS_CONDITION]->(c) | c.description] AS eligibility_conditions
    """, i=intent)
    return rows[0] if rows else None


def _policies(intent):
    return _run("""
        MATCH (p:LoanProduct {intent: $i})-[:GOVERNED_BY]->(po:Policy)
        RETURN po.name AS policy, po.description AS description,
               [(po)-[:ENFORCES]->(c) | c.description] AS enforces
    """, i=intent)


def query_graph(query_type, product=None, product_b=None, grade=None):
    try:
        if query_type not in QUERY_TYPES:
            return {"status": "error",
                    "message": f"Unknown query_type '{query_type}'. Valid: {QUERY_TYPES}"}

        if query_type == "list_products":
            result = _run("""MATCH (p:LoanProduct)
                             RETURN p.intent AS intent, p.name AS name,
                                    p.applications AS applications, p.avg_amount AS avg_amount,
                                    p.avg_interest_rate AS avg_interest_rate,
                                    p.default_rate AS default_rate
                             ORDER BY p.name""")

        elif query_type in ("product_requirements", "product_policies"):
            intent = _norm_product(product)
            if not intent:
                return {"status": "error",
                        "message": f"Unknown or missing product '{product}'. "
                                   f"Valid: {sorted(set(PRODUCT_ALIASES.values()))}"}
            result = (_requirements(intent) if query_type == "product_requirements"
                      else _policies(intent))
            if not result:
                return {"status": "error", "message": f"No data found for '{intent}'. "
                                                      "Has the graph been built?"}

        elif query_type == "compare_products":
            a, b = _norm_product(product), _norm_product(product_b)
            if not a or not b:
                return {"status": "error",
                        "message": "compare_products needs two valid products "
                                   "(product, product_b)."}
            result = {"a": _requirements(a), "b": _requirements(b)}
            result["a"]["stats"] = _run(
                "MATCH (p:LoanProduct {intent:$i}) RETURN p.default_rate AS default_rate, "
                "p.avg_amount AS avg_amount, p.avg_interest_rate AS avg_interest_rate", i=a)[0]
            result["b"]["stats"] = _run(
                "MATCH (p:LoanProduct {intent:$i}) RETURN p.default_rate AS default_rate, "
                "p.avg_amount AS avg_amount, p.avg_interest_rate AS avg_interest_rate", i=b)[0]

        elif query_type == "grade_info":
            g = grade.strip().upper() if isinstance(grade, str) else ""
            if g not in list("ABCDEFG"):
                return {"status": "error", "message": "grade must be one of A-G."}
            rows = _run("""MATCH (g:LoanGrade {grade:$g})
                           RETURN g.grade AS grade, g.applications AS applications,
                                  g.avg_interest_rate AS avg_interest_rate,
                                  g.default_rate AS default_rate""", g=g)
            if not rows:
                return {"status": "error", "message": f"Grade {g} not found in graph."}
            result = rows[0]
            result["products"] = _run("""
                MATCH (p:LoanProduct)-[x:COMMON_GRADE]->(:LoanGrade {grade:$g})
                RETURN p.name AS product, x.count AS applications, x.default_rate AS default_rate
                ORDER BY x.count DESC""", g=g)

        else:  # products_by_default_risk
            result = _run("""MATCH (p:LoanProduct)
                             RETURN p.name AS product, p.default_rate AS default_rate
                             ORDER BY p.default_rate DESC""")

        return {"status": "ok", "query_type": query_type, "result": result}

    except Exception as e:  # DB down, bad credentials, etc.
        return {"status": "error", "message": f"Graph query failed: {type(e).__name__}: {e}"}


if __name__ == "__main__":
    import json
    print(json.dumps(query_graph("product_requirements", product="education"), indent=2))
