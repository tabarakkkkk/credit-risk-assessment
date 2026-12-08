from src.query_understanding import understand_query


def test_unseen_english_prediction_is_understood_without_exact_question_match():
    result = understand_query("Could this borrower default on a large loan?")
    assert result["intent"] == "prediction"
    assert result["needs_clarification"] is True


def test_arabic_policy_query_is_understood():
    result = understand_query("ايه شروط السداد والفوايد؟")
    assert result["intent"] == "policy_search"


def test_graph_query_extracts_product_entity():
    result = understand_query("Which documents does an education product require?")
    assert result["intent"] == "graph_query"
    assert result["entities"]["product"] == "EDUCATION"


def test_follow_up_uses_previous_context():
    result = understand_query("What about its documents?", ["Tell me about the education loan product"])
    assert result["intent"] == "graph_query"


def test_unrelated_question_is_not_forced_into_a_tool():
    result = understand_query("Who won yesterday's match?")
    assert result["intent"] == "unknown"
