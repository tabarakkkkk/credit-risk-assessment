"""Neo4j graph tool tests. Require a running Neo4j with the graph built
(python -m src.graph_build). Skipped automatically if Neo4j is unreachable."""

import pytest

from src.graph_tool import query_graph

_probe = query_graph("list_products")
pytestmark = pytest.mark.skipif(
    _probe["status"] != "ok",
    reason=f"Neo4j not reachable: {_probe.get('message')}",
)


def test_list_products_has_six():
    r = query_graph("list_products")
    assert r["status"] == "ok"
    assert len(r["result"]) == 6


def test_product_requirements():
    r = query_graph("product_requirements", product="education")
    assert r["status"] == "ok"
    assert any("Admission" in d for d in r["result"]["documents"])
    assert r["result"]["eligibility_conditions"]


def test_product_policies():
    r = query_graph("product_policies", product="HOMEIMPROVEMENT")
    assert r["status"] == "ok"
    assert len(r["result"]) >= 2


def test_compare_products():
    r = query_graph("compare_products", product="MEDICAL", product_b="VENTURE")
    assert r["status"] == "ok"
    assert r["result"]["a"]["stats"]["default_rate"] is not None


def test_grade_info():
    r = query_graph("grade_info", grade="d")
    assert r["status"] == "ok"
    assert r["result"]["products"]


def test_default_risk_ranking_is_sorted():
    rates = [x["default_rate"] for x in query_graph("products_by_default_risk")["result"]]
    assert rates == sorted(rates, reverse=True)


def test_invalid_inputs_do_not_crash():
    assert query_graph("nonsense")["status"] == "error"
    assert query_graph("product_requirements", product="spaceship")["status"] == "error"
    assert query_graph("product_requirements")["status"] == "error"
    assert query_graph("grade_info", grade="Z")["status"] == "error"
