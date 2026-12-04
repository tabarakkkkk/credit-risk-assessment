"""Adapter from the Streamlit UI to Neo4j graph queries."""

from src.graph_tool import query_graph as _query_graph


def query_graph(query_type, product=None, product_b=None, grade=None):
    return _query_graph(query_type, product=product, product_b=product_b, grade=grade)
