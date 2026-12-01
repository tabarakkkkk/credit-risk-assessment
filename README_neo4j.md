# Neo4j Graph Component — Credit Risk Assessment

This component builds a small knowledge graph about loan products in Neo4j and exposes it to the agent as a query tool (`query_graph`).

> **Important limitation:** the dataset has no real bank products, rules, documents or policies. Product and grade **statistics** (application counts, average amount, average interest rate, default rate) are computed from `credit_risk_cleaned.csv`. The **documents, eligibility conditions and policies** are illustrative content written for this educational project, not real lending rules. The graph describes patterns in this dataset only. It does not prove causation and must not be used to make lending decisions.

## Graph model

Nodes: `LoanProduct` (6, one per `loan_intent`), `LoanGrade` (7, A–G), `Document` (10), `EligibilityCondition` (9), `Policy` (4). Total: 36 nodes.

Relationships (135 in total):

- `(LoanProduct)-[:REQUIRES_DOCUMENT]->(Document)`
- `(LoanProduct)-[:HAS_CONDITION]->(EligibilityCondition)`
- `(LoanProduct)-[:GOVERNED_BY]->(Policy)`
- `(Policy)-[:ENFORCES]->(EligibilityCondition)`
- `(LoanProduct)-[:COMMON_GRADE {count, default_rate}]->(LoanGrade)`

## Setup

1. Install dependencies:

   ```powershell
   pip install neo4j python-dotenv
   ```

2. In Neo4j Desktop, create a Local DBMS, set a password, and Start it until it shows Running.

3. Copy `.env.example` to `.env` in the repository root and fill in your password:

   ```env
   NEO4J_URI=bolt://localhost:7687
   NEO4J_USER=neo4j
   NEO4J_PASSWORD=your_password_here
   NEO4J_DATABASE=neo4j
   ```

   Do not commit `.env`.

4. Make sure the cleaned file exists at `data/processed/credit_risk_cleaned.csv`. If not, run `python -m src.cleaning` first.

## Build the graph

Run from the repository root:

```powershell
python -m src.graph_build
```

Expected output: `Graph built: 36 nodes, 135 relationships`.

> **Warning:** the build script deletes **all** nodes in the target database before rebuilding. Use a database dedicated to this project.

## Query tool

`query_graph(query_type, product=None, product_b=None, grade=None)` in `src/graph_tool.py`.

| query_type | Parameters | Returns |
|---|---|---|
| `list_products` | none | all products with their statistics |
| `product_requirements` | `product` | required documents and eligibility conditions |
| `product_policies` | `product` | policies governing the product and the conditions they enforce |
| `compare_products` | `product`, `product_b` | requirements and statistics of both products |
| `grade_info` | `grade` (A–G) | grade statistics and the products that use it |
| `products_by_default_risk` | none | products sorted by default rate, highest first |

Valid products: `EDUCATION`, `MEDICAL`, `VENTURE`, `PERSONAL`, `DEBTCONSOLIDATION`, `HOMEIMPROVEMENT` (case-insensitive; `student`, `business`, `home_improvement` and `debt_consolidation` also work).

The function never raises. It always returns a dict:

```json
{"status": "ok", "query_type": "...", "result": "..."}
{"status": "error", "message": "..."}
```

Quick manual check:

```powershell
python -m src.graph_tool
```

## Testing

```powershell
python -m pytest tests/test_graph_tool.py -v
```

All 7 tests should show `PASSED`. If they show `SKIPPED`, Neo4j is not reachable: check that the DBMS is running and that the password in `.env` is correct.

## Viewing the graph

In Neo4j Desktop click **Open** on the running DBMS, then run:

```cypher
MATCH (n)-[r]->(m) RETURN n, r, m
```

For a single product:

```cypher
MATCH (p:LoanProduct {intent:'EDUCATION'})-[r]->(x) RETURN p, r, x
```

## What this graph can and cannot tell us

It can show which documents, conditions and policies are linked to each loan product in this project, and how default rates vary by product and grade in the historical dataset.

It cannot tell us what a real bank requires, whether an applicant is eligible, why a loan defaulted, or whether a new applicant should be approved.
