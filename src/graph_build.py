"""Build the Neo4j knowledge graph for the credit risk assistant.

Graph schema:
  (LoanProduct)-[:REQUIRES_DOCUMENT]->(Document)
  (LoanProduct)-[:HAS_CONDITION]->(EligibilityCondition)
  (LoanProduct)-[:GOVERNED_BY]->(Policy)
  (Policy)-[:ENFORCES]->(EligibilityCondition)
  (LoanProduct)-[:COMMON_GRADE {count, default_rate}]->(LoanGrade)

LoanProduct and LoanGrade statistics come from the cleaned dataset.
Documents, conditions and policies are illustrative domain knowledge.

Run:  python -m src.graph_build
"""

from pathlib import Path

import pandas as pd

from src.graph_config import NEO4J_DATABASE, get_driver

DATA_PATH = Path("data/processed/credit_risk_cleaned.csv")

PRODUCTS = {
    "EDUCATION": "Education Loan",
    "MEDICAL": "Medical Loan",
    "VENTURE": "Venture / Business Loan",
    "PERSONAL": "Personal Loan",
    "DEBTCONSOLIDATION": "Debt Consolidation Loan",
    "HOMEIMPROVEMENT": "Home Improvement Loan",
}

DOCUMENTS = {
    "ID": "National ID or passport",
    "INCOME_PROOF": "Proof of income (payslips or tax return)",
    "BANK_STATEMENTS": "Last 6 months of bank statements",
    "ADDRESS_PROOF": "Proof of address",
    "ADMISSION_LETTER": "Admission letter from the educational institution",
    "MEDICAL_ESTIMATE": "Medical cost estimate from the provider",
    "BUSINESS_PLAN": "Business plan and registration documents",
    "DEBT_STATEMENTS": "Statements of the debts to be consolidated",
    "CONTRACTOR_QUOTE": "Contractor quote for the renovation",
    "PROPERTY_PROOF": "Proof of property ownership",
}

CONDITIONS = {
    "MIN_AGE": "Applicant must be at least 18 years old",
    "STABLE_INCOME": "Applicant must have a verifiable stable income",
    "MAX_LOAN_INCOME_RATIO": "Loan amount should not exceed 50% of annual income",
    "NO_RECENT_DEFAULT": "No recent default on the credit bureau file",
    "MIN_CREDIT_HISTORY": "At least 2 years of credit history",
    "MIN_EMPLOYMENT": "At least 1 year in current employment",
    "PROPERTY_OWNER": "Applicant must own the property being improved",
    "ENROLLED_STUDENT": "Applicant or dependent must be enrolled in an accredited institution",
    "EXISTING_DEBTS": "Applicant must have existing debts to consolidate",
}

POLICIES = {
    "RESPONSIBLE_LENDING": (
        "Responsible Lending Policy",
        "Lenders must assess affordability before offering any loan.",
        ["MIN_AGE", "STABLE_INCOME", "MAX_LOAN_INCOME_RATIO"],
    ),
    "CREDIT_HISTORY": (
        "Credit History Policy",
        "Applicants are checked against the credit bureau for past defaults.",
        ["NO_RECENT_DEFAULT", "MIN_CREDIT_HISTORY"],
    ),
    "EMPLOYMENT": (
        "Employment Verification Policy",
        "Employment and income stability must be verified.",
        ["MIN_EMPLOYMENT"],
    ),
    "SECURED_PURPOSE": (
        "Purpose Verification Policy",
        "The loan purpose must be supported by documents.",
        ["PROPERTY_OWNER", "ENROLLED_STUDENT", "EXISTING_DEBTS"],
    ),
}

COMMON_DOCS = ["ID", "INCOME_PROOF", "BANK_STATEMENTS", "ADDRESS_PROOF"]
COMMON_CONDITIONS = ["MIN_AGE", "STABLE_INCOME", "MAX_LOAN_INCOME_RATIO",
                     "NO_RECENT_DEFAULT", "MIN_CREDIT_HISTORY"]
COMMON_POLICIES = ["RESPONSIBLE_LENDING", "CREDIT_HISTORY"]

# Extra, product-specific links on top of the common ones above.
PRODUCT_EXTRA = {
    "EDUCATION": (["ADMISSION_LETTER"], ["ENROLLED_STUDENT"], ["SECURED_PURPOSE"]),
    "MEDICAL": (["MEDICAL_ESTIMATE"], [], ["SECURED_PURPOSE"]),
    "VENTURE": (["BUSINESS_PLAN"], ["MIN_EMPLOYMENT"], ["EMPLOYMENT", "SECURED_PURPOSE"]),
    "PERSONAL": ([], ["MIN_EMPLOYMENT"], ["EMPLOYMENT"]),
    "DEBTCONSOLIDATION": (["DEBT_STATEMENTS"], ["EXISTING_DEBTS"], ["SECURED_PURPOSE"]),
    "HOMEIMPROVEMENT": (["CONTRACTOR_QUOTE", "PROPERTY_PROOF"], ["PROPERTY_OWNER"],
                        ["SECURED_PURPOSE"]),
}


def product_stats(df):
    rows = []
    for intent, g in df.groupby("loan_intent"):
        rows.append({
            "intent": intent,
            "name": PRODUCTS[intent],
            "applications": int(len(g)),
            "avg_amount": round(float(g["loan_amnt"].mean()), 2),
            "avg_interest_rate": round(float(g["loan_int_rate"].mean()), 2),
            "default_rate": round(float(g["loan_status"].mean()), 4),
        })
    return rows


def grade_stats(df):
    rows = []
    for grade, g in df.groupby("loan_grade"):
        rows.append({
            "grade": grade,
            "applications": int(len(g)),
            "avg_interest_rate": round(float(g["loan_int_rate"].mean()), 2),
            "default_rate": round(float(g["loan_status"].mean()), 4),
        })
    return rows


def product_grade_links(df):
    g = (df.groupby(["loan_intent", "loan_grade"])["loan_status"]
         .agg(["count", "mean"]).reset_index())
    return [{"intent": r.loan_intent, "grade": r.loan_grade,
             "count": int(r["count"]), "default_rate": round(float(r["mean"]), 4)}
            for _, r in g.iterrows()]


def build_graph(data_path=DATA_PATH, reset=True):
    df = pd.read_csv(data_path)

    driver = get_driver()
    with driver, driver.session(database=NEO4J_DATABASE) as s:
        if reset:
            s.run("MATCH (n) DETACH DELETE n")

        for stmt in [
            "CREATE CONSTRAINT product_intent IF NOT EXISTS FOR (n:LoanProduct) REQUIRE n.intent IS UNIQUE",
            "CREATE CONSTRAINT grade_id IF NOT EXISTS FOR (n:LoanGrade) REQUIRE n.grade IS UNIQUE",
            "CREATE CONSTRAINT document_id IF NOT EXISTS FOR (n:Document) REQUIRE n.id IS UNIQUE",
            "CREATE CONSTRAINT condition_id IF NOT EXISTS FOR (n:EligibilityCondition) REQUIRE n.id IS UNIQUE",
            "CREATE CONSTRAINT policy_id IF NOT EXISTS FOR (n:Policy) REQUIRE n.id IS UNIQUE",
        ]:
            s.run(stmt)

        s.run("UNWIND $rows AS r MERGE (p:LoanProduct {intent: r.intent}) SET p += r",
              rows=product_stats(df))
        s.run("UNWIND $rows AS r MERGE (g:LoanGrade {grade: r.grade}) SET g += r",
              rows=grade_stats(df))
        s.run("UNWIND $rows AS r MERGE (d:Document {id: r.id}) SET d.description = r.d",
              rows=[{"id": k, "d": v} for k, v in DOCUMENTS.items()])
        s.run("UNWIND $rows AS r MERGE (c:EligibilityCondition {id: r.id}) SET c.description = r.d",
              rows=[{"id": k, "d": v} for k, v in CONDITIONS.items()])
        s.run("UNWIND $rows AS r MERGE (p:Policy {id: r.id}) SET p.name = r.name, p.description = r.d",
              rows=[{"id": k, "name": v[0], "d": v[1]} for k, v in POLICIES.items()])

        s.run("""
            UNWIND $rows AS r
            MATCH (p:LoanProduct {intent: r.intent}), (g:LoanGrade {grade: r.grade})
            MERGE (p)-[x:COMMON_GRADE]->(g)
            SET x.count = r.count, x.default_rate = r.default_rate
        """, rows=product_grade_links(df))

        s.run("""
            UNWIND $rows AS r
            MATCH (po:Policy {id: r.policy}), (c:EligibilityCondition {id: r.cond})
            MERGE (po)-[:ENFORCES]->(c)
        """, rows=[{"policy": pid, "cond": c}
                   for pid, v in POLICIES.items() for c in v[2]])

        docs, conds, pols = [], [], []
        for intent, (xd, xc, xp) in PRODUCT_EXTRA.items():
            docs += [{"intent": intent, "id": d} for d in COMMON_DOCS + xd]
            conds += [{"intent": intent, "id": c} for c in COMMON_CONDITIONS + xc]
            pols += [{"intent": intent, "id": p} for p in COMMON_POLICIES + xp]

        s.run("""UNWIND $rows AS r
                 MATCH (p:LoanProduct {intent: r.intent}), (d:Document {id: r.id})
                 MERGE (p)-[:REQUIRES_DOCUMENT]->(d)""", rows=docs)
        s.run("""UNWIND $rows AS r
                 MATCH (p:LoanProduct {intent: r.intent}), (c:EligibilityCondition {id: r.id})
                 MERGE (p)-[:HAS_CONDITION]->(c)""", rows=conds)
        s.run("""UNWIND $rows AS r
                 MATCH (p:LoanProduct {intent: r.intent}), (po:Policy {id: r.id})
                 MERGE (p)-[:GOVERNED_BY]->(po)""", rows=pols)

        nodes = s.run("MATCH (n) RETURN count(n) AS c").single()["c"]
        rels = s.run("MATCH ()-[r]->() RETURN count(r) AS c").single()["c"]
    print(f"Graph built: {nodes} nodes, {rels} relationships")


if __name__ == "__main__":
    build_graph()
