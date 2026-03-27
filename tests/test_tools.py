"""Tests for agentic_rag.agents.tools — 22 test cases.

Strategy:
- _serialize / _validate_sql: pure unit tests
- get_company_info / list_available_metrics / query_financials: real temp DuckDB
  via tmp_path fixture, monkeypatched singleton
- search_filings: mocked Embedder + VectorStore to avoid API calls
"""
from __future__ import annotations

import datetime
from pathlib import Path
from unittest.mock import MagicMock

import pytest

import agentic_rag.agents.tools as tools_mod
from agentic_rag.agents.tools import _serialize, _validate_sql
from agentic_rag.storage.duckdb_store import DuckDBStore


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


@pytest.fixture()
def db(tmp_path: Path) -> DuckDBStore:
    """Return a fresh DuckDBStore backed by a temp file."""
    return DuckDBStore(tmp_path / "test.duckdb")


@pytest.fixture()
def populated_db(db: DuckDBStore) -> DuckDBStore:
    """DuckDBStore with one company, one filing, and two metrics."""
    db.upsert_company(cik="0000320193", ticker="AAPL", company_name="Apple Inc.")
    filing_id = db.upsert_filing(
        cik="0000320193",
        filing_type="10-K",
        period_end_date="2024-09-28",
        fiscal_year=2024,
        fiscal_quarter=None,
        filed_date="2024-11-01",
    )
    db.upsert_metric(
        filing_id=filing_id,
        cik="0000320193",
        statement_type="income_statement",
        metric_name="revenue",
        xbrl_tag=None,
        value=391_035_000_000.0,
        unit="USD",
        period_start_date="2023-10-01",
        period_end_date="2024-09-28",
    )
    db.upsert_metric(
        filing_id=filing_id,
        cik="0000320193",
        statement_type="income_statement",
        metric_name="net_income",
        xbrl_tag=None,
        value=93_736_000_000.0,
        unit="USD",
        period_start_date="2023-10-01",
        period_end_date="2024-09-28",
    )
    return db


# ---------------------------------------------------------------------------
# _serialize tests
# ---------------------------------------------------------------------------


def test_serialize_date():
    d = datetime.date(2024, 9, 28)
    assert _serialize(d) == "2024-09-28"


def test_serialize_nested_dict():
    obj = {"date": datetime.date(2024, 1, 1), "value": 42}
    result = _serialize(obj)
    assert result == {"date": "2024-01-01", "value": 42}


def test_serialize_list():
    obj = [datetime.date(2024, 1, 1), "hello", 99]
    result = _serialize(obj)
    assert result == ["2024-01-01", "hello", 99]


# ---------------------------------------------------------------------------
# _validate_sql tests
# ---------------------------------------------------------------------------


def test_validate_sql_select_ok():
    sql = "SELECT 1"
    assert _validate_sql(sql) == "SELECT 1"


def test_validate_sql_with_ok():
    sql = "WITH t AS (SELECT 1) SELECT * FROM t"
    assert _validate_sql(sql) == sql


def test_validate_sql_insert_rejected():
    with pytest.raises(ValueError, match="Only SELECT or WITH"):
        _validate_sql("INSERT INTO foo VALUES (1)")


def test_validate_sql_semicolon_rejected():
    with pytest.raises(ValueError, match="disallowed keyword or pattern"):
        _validate_sql("SELECT 1; DROP TABLE companies")


def test_validate_sql_copy_rejected():
    with pytest.raises(ValueError, match="disallowed keyword or pattern"):
        _validate_sql("SELECT COPY(foo) FROM bar")


def test_validate_sql_information_schema_rejected():
    with pytest.raises(ValueError, match="disallowed keyword or pattern"):
        _validate_sql("SELECT * FROM information_schema.tables")


def test_validate_sql_duckdb_tables_rejected():
    with pytest.raises(ValueError, match="disallowed keyword or pattern"):
        _validate_sql("SELECT * FROM duckdb_tables()")


def test_validate_sql_read_csv_rejected():
    with pytest.raises(ValueError, match="disallowed keyword or pattern"):
        _validate_sql("SELECT * FROM read_csv('file.csv')")


def test_validate_sql_line_comment_rejected():
    with pytest.raises(ValueError, match="disallowed keyword or pattern"):
        _validate_sql("SELECT 1 -- comment")


def test_validate_sql_empty_rejected():
    with pytest.raises(ValueError, match="empty"):
        _validate_sql("   ")


def test_validate_sql_too_long_rejected():
    with pytest.raises(ValueError, match="exceeds maximum length"):
        _validate_sql("SELECT " + "x" * 4001)


# ---------------------------------------------------------------------------
# get_company_info tests
# ---------------------------------------------------------------------------


def test_get_company_info_by_ticker(populated_db: DuckDBStore, monkeypatch):
    monkeypatch.setattr(tools_mod, "_db_store", populated_db)
    result = tools_mod.get_company_info("AAPL")
    assert result["ticker"] == "AAPL"
    assert result["cik"] == "0000320193"


def test_get_company_info_by_lowercase_ticker(populated_db: DuckDBStore, monkeypatch):
    monkeypatch.setattr(tools_mod, "_db_store", populated_db)
    result = tools_mod.get_company_info("aapl")
    assert result["ticker"] == "AAPL"


def test_get_company_info_by_unpadded_cik(populated_db: DuckDBStore, monkeypatch):
    monkeypatch.setattr(tools_mod, "_db_store", populated_db)
    result = tools_mod.get_company_info("320193")
    assert result["ticker"] == "AAPL"


def test_get_company_info_not_found(populated_db: DuckDBStore, monkeypatch):
    monkeypatch.setattr(tools_mod, "_db_store", populated_db)
    result = tools_mod.get_company_info("ZZZZ")
    assert "error" in result


# ---------------------------------------------------------------------------
# list_available_metrics tests
# ---------------------------------------------------------------------------


def test_list_available_metrics_populated(populated_db: DuckDBStore, monkeypatch):
    monkeypatch.setattr(tools_mod, "_db_store", populated_db)
    result = tools_mod.list_available_metrics("AAPL")
    assert result["metric_count"] == 2
    # date fields should have been serialized to strings
    for m in result["metrics"]:
        assert isinstance(m["earliest"], str)
        assert isinstance(m["latest"], str)


def test_list_available_metrics_missing_company(populated_db: DuckDBStore, monkeypatch):
    monkeypatch.setattr(tools_mod, "_db_store", populated_db)
    result = tools_mod.list_available_metrics("ZZZZ")
    assert "error" in result


# ---------------------------------------------------------------------------
# query_financials tests
# ---------------------------------------------------------------------------


def test_query_financials_valid(populated_db: DuckDBStore, monkeypatch):
    monkeypatch.setattr(tools_mod, "_db_store", populated_db)
    result = tools_mod.query_financials("SELECT * FROM companies")
    assert result["row_count"] == 1
    assert result["rows"][0]["ticker"] == "AAPL"


def test_query_financials_semicolon_injection(populated_db: DuckDBStore, monkeypatch):
    monkeypatch.setattr(tools_mod, "_db_store", populated_db)
    result = tools_mod.query_financials("SELECT 1; DROP TABLE companies")
    assert "error" in result
    assert result["row_count"] == 0


def test_query_financials_information_schema_injection(
    populated_db: DuckDBStore, monkeypatch
):
    monkeypatch.setattr(tools_mod, "_db_store", populated_db)
    result = tools_mod.query_financials("SELECT * FROM information_schema.tables")
    assert "error" in result


def test_query_financials_row_structure(populated_db: DuckDBStore, monkeypatch):
    monkeypatch.setattr(tools_mod, "_db_store", populated_db)
    result = tools_mod.query_financials(
        "SELECT ticker, company_name FROM companies WHERE ticker = 'AAPL'"
    )
    assert result["row_count"] == 1
    row = result["rows"][0]
    assert set(row.keys()) == {"ticker", "company_name"}


# ---------------------------------------------------------------------------
# search_filings tests
# ---------------------------------------------------------------------------


def _make_mock_result(chunk_id: str = "c1") -> dict:
    return {
        "chunk_id": chunk_id,
        "text": "Some text",
        "distance": 0.1,
        "company_ticker": "AAPL",
        "filing_type": "10-K",
        "fiscal_year": 2024,
        "fiscal_quarter": 0,
        "section_type": "risk_factors",
        "filing_date": "2024-11-01",
        "chunk_index": 0,
        "total_chunks": 10,
    }


@pytest.fixture()
def mock_search_deps(monkeypatch):
    """Monkeypatch _embedder and _vector_store singletons."""
    fake_embedder = MagicMock()
    fake_embedder.embed_texts.return_value = [[0.1, 0.2, 0.3]]

    fake_vs = MagicMock()
    fake_vs.search.return_value = [_make_mock_result()]

    monkeypatch.setattr(tools_mod, "_embedder", fake_embedder)
    monkeypatch.setattr(tools_mod, "_vector_store", fake_vs)

    return fake_embedder, fake_vs


def test_search_filings_no_filters(mock_search_deps):
    fake_embedder, fake_vs = mock_search_deps
    result = tools_mod.search_filings("revenue risks")
    assert result["count"] == 1
    fake_vs.search.assert_called_once_with(
        query_embedding=[0.1, 0.2, 0.3],
        n_results=5,
        filters=None,
    )


def test_search_filings_single_filter(mock_search_deps):
    fake_embedder, fake_vs = mock_search_deps
    tools_mod.search_filings("revenue risks", ticker="aapl")
    call_kwargs = fake_vs.search.call_args.kwargs
    # Single condition -> flat dict, NOT $and
    assert call_kwargs["filters"] == {"company_ticker": {"$eq": "AAPL"}}


def test_search_filings_multi_filter(mock_search_deps):
    fake_embedder, fake_vs = mock_search_deps
    tools_mod.search_filings("revenue risks", ticker="AAPL", filing_type="10-K")
    call_kwargs = fake_vs.search.call_args.kwargs
    assert "$and" in call_kwargs["filters"]
    assert len(call_kwargs["filters"]["$and"]) == 2


def test_search_filings_invalid_filing_type(mock_search_deps):
    fake_embedder, fake_vs = mock_search_deps
    result = tools_mod.search_filings("query", filing_type="8-K")
    assert "error" in result
    fake_vs.search.assert_not_called()


def test_search_filings_n_results_clamped(mock_search_deps):
    fake_embedder, fake_vs = mock_search_deps
    tools_mod.search_filings("query", n_results=999)
    call_kwargs = fake_vs.search.call_args.kwargs
    assert call_kwargs["n_results"] == 20
