"""
Tests for the Finance Analyzer module.
Run with: pytest tests/test_finance.py -v
"""
from app.core.finance import detect_exceptions, get_summary


def test_returns_a_list():
    result = detect_exceptions("data/sample_transactions.csv")
    assert isinstance(result, list)


def test_finds_at_least_one_exception():
    result = detect_exceptions("data/sample_transactions.csv")
    assert len(result) > 0


def test_detects_missing_authorization():
    result = detect_exceptions("data/sample_transactions.csv")
    rules  = [f["rule_triggered"] for f in result]
    assert "MISSING_AUTHORIZATION" in rules, "Should flag TXN003 / TXN007 / TXN011"


def test_detects_future_dated_transaction():
    result = detect_exceptions("data/sample_transactions.csv")
    rules  = [f["rule_triggered"] for f in result]
    assert "FUTURE_DATED_TRANSACTION" in rules, "Should flag TXN008 (year 2027)"


def test_detects_duplicates():
    result = detect_exceptions("data/sample_transactions.csv")
    rules  = [f["rule_triggered"] for f in result]
    assert "DUPLICATE_TRANSACTION" in rules, "Should flag TXN003 and TXN010"


def test_each_flag_has_required_fields():
    result = detect_exceptions("data/sample_transactions.csv")
    required_fields = {"transaction_id", "vendor", "amount", "rule_triggered", "severity", "reason"}
    for flag in result:
        assert required_fields.issubset(flag.keys()), f"Missing fields in: {flag}"


def test_summary_structure():
    result  = detect_exceptions("data/sample_transactions.csv")
    summary = get_summary(result)
    assert "total_flags"          in summary
    assert "high_severity"        in summary
    assert "medium_severity"      in summary
    assert "total_flagged_amount" in summary
    assert summary["total_flags"] == summary["high_severity"] + summary["medium_severity"]