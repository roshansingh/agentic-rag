"""Tests for DuckDBStore - runs against an in-memory database.

Run with: pytest tests/test_duckdb_store.py -v
"""

from __future__ import annotations

import pytest

from agentic_rag.storage.duckdb_store import DuckDBStore

# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


@pytest.fixture
def store() -> DuckDBStore:
    s = DuckDBStore(":memory:")
    yield s
    s.close()


@pytest.fixture
def store_with_aapl(store: DuckDBStore) -> DuckDBStore:
    store.upsert_company(cik="0000320193", ticker="AAPL", company_name="Apple Inc.")
    return store


@pytest.fixture
def store_with_filing(store_with_aapl: DuckDBStore) -> tuple[DuckDBStore, str]:
    fid = store_with_aapl.upsert_filing(
        cik="0000320193",
        filing_type="10-K",
        period_end_date="2024-09-28",
        fiscal_year=2024,
        fiscal_quarter=None,
        filed_date="2024-11-01",
    )
    return store_with_aapl, fid


# ---------------------------------------------------------------------------
# Category 1: Schema initialization (2 tests)
# ---------------------------------------------------------------------------


def test_schema_creates_all_tables(store: DuckDBStore) -> None:
    result = store._fetch_dicts("SHOW TABLES")
    table_names = {row["name"] for row in result}
    assert {"companies", "filings", "financial_metrics"} <= table_names


def test_schema_idempotent(store: DuckDBStore) -> None:
    store._init_schema()


# ---------------------------------------------------------------------------
# Category 2: Company CRUD (7 tests)
# ---------------------------------------------------------------------------


def test_upsert_company_insert(store: DuckDBStore) -> None:
    store.upsert_company(cik="0000320193", ticker="AAPL", company_name="Apple Inc.")
    result = store.get_company("0000320193")
    assert result is not None
    assert result["ticker"] == "AAPL"
    assert result["company_name"] == "Apple Inc."


def test_upsert_company_update_keeps_one_row(store: DuckDBStore) -> None:
    store.upsert_company(cik="0000320193", ticker="AAPL", company_name="Apple Inc.")
    store.upsert_company(cik="0000320193", ticker="AAPL", company_name="Apple Inc. (Updated)")
    rows = store._fetch_dicts("SELECT COUNT(*) AS n FROM companies WHERE cik = '0000320193'")
    assert rows[0]["n"] == 1
    assert store.get_company("0000320193")["company_name"] == "Apple Inc. (Updated)"


def test_upsert_company_update_ticker(store: DuckDBStore) -> None:
    store.upsert_company(cik="0000320193", ticker="AAPL", company_name="Apple Inc.")
    store.upsert_company(cik="0000320193", ticker="AAPL2", company_name="Apple Inc.")
    assert store.get_company("0000320193")["ticker"] == "AAPL2"


def test_get_company_by_ticker(store_with_aapl: DuckDBStore) -> None:
    result = store_with_aapl.get_company_by_ticker("aapl")  # tests case-insensitivity
    assert result is not None
    assert result["cik"] == "0000320193"


def test_get_company_missing_returns_none(store: DuckDBStore) -> None:
    assert store.get_company("0000000000") is None


def test_list_companies_sorted_by_ticker(store: DuckDBStore) -> None:
    store.upsert_company(cik="0001018724", ticker="AMZN", company_name="Amazon.com Inc.")
    store.upsert_company(cik="0000320193", ticker="AAPL", company_name="Apple Inc.")
    companies = store.list_companies()
    assert companies[0]["ticker"] == "AAPL"
    assert companies[1]["ticker"] == "AMZN"


def test_upsert_company_ticker_unique_index(store: DuckDBStore) -> None:
    store.upsert_company(cik="0000320193", ticker="AAPL", company_name="Apple Inc.")
    import duckdb

    with pytest.raises(duckdb.Error):
        store.upsert_company(cik="9999999999", ticker="AAPL", company_name="Fake Apple")


# ---------------------------------------------------------------------------
# Category 3: Filing CRUD (5 tests)
# ---------------------------------------------------------------------------


def test_upsert_filing_returns_id(store_with_aapl: DuckDBStore) -> None:
    fid = store_with_aapl.upsert_filing(
        cik="0000320193",
        filing_type="10-K",
        period_end_date="2024-09-28",
        fiscal_year=2024,
        fiscal_quarter=None,
        filed_date="2024-11-01",
    )
    assert isinstance(fid, str)
    assert len(fid) == 36  # UUID format


def test_upsert_filing_idempotent_returns_same_id(store_with_aapl: DuckDBStore) -> None:
    kwargs = dict(
        cik="0000320193",
        filing_type="10-K",
        period_end_date="2024-09-28",
        fiscal_year=2024,
        fiscal_quarter=None,
        filed_date="2024-11-01",
    )
    fid1 = store_with_aapl.upsert_filing(**kwargs)
    fid2 = store_with_aapl.upsert_filing(**kwargs)
    assert fid1 == fid2


def test_upsert_filing_updates_fiscal_year(store_with_aapl: DuckDBStore) -> None:
    kwargs = dict(
        cik="0000320193",
        filing_type="10-K",
        period_end_date="2024-09-28",
        fiscal_year=2024,
        fiscal_quarter=None,
        filed_date="2024-11-01",
    )
    store_with_aapl.upsert_filing(**kwargs)
    store_with_aapl.upsert_filing(**{**kwargs, "fiscal_year": 2025})
    rows = store_with_aapl._fetch_dicts("SELECT fiscal_year FROM filings WHERE cik = '0000320193'")
    assert rows[0]["fiscal_year"] == 2025


def test_get_filing_history_filters_by_type(store_with_aapl: DuckDBStore) -> None:
    store_with_aapl.upsert_filing(
        cik="0000320193",
        filing_type="10-K",
        period_end_date="2024-09-28",
        fiscal_year=2024,
        fiscal_quarter=None,
        filed_date="2024-11-01",
    )
    store_with_aapl.upsert_filing(
        cik="0000320193",
        filing_type="10-Q",
        period_end_date="2024-06-29",
        fiscal_year=2024,
        fiscal_quarter=3,
        filed_date="2024-08-02",
    )
    annual = store_with_aapl.get_filing_history("0000320193", filing_type="10-K")
    assert len(annual) == 1
    assert annual[0]["filing_type"] == "10-K"


def test_get_filing_by_id_and_missing(store_with_filing: tuple) -> None:
    store, fid = store_with_filing
    result = store.get_filing(fid)
    assert result is not None
    assert result["filing_id"] == fid
    assert store.get_filing("00000000-0000-0000-0000-000000000000") is None


# ---------------------------------------------------------------------------
# Category 4: Financial metrics (8 tests)
# ---------------------------------------------------------------------------


def test_upsert_metric_returns_id(store_with_filing: tuple) -> None:
    store, fid = store_with_filing
    mid = store.upsert_metric(
        filing_id=fid,
        cik="0000320193",
        statement_type="income_statement",
        metric_name="revenue",
        xbrl_tag="us-gaap:Revenues",
        value=391035000000.0,
        unit="USD",
        period_start_date="2023-10-01",
        period_end_date="2024-09-28",
        is_quarterly=False,
    )
    assert isinstance(mid, str) and len(mid) == 36


def test_upsert_metric_deduplicates_consolidated(store_with_filing: tuple) -> None:
    store, fid = store_with_filing
    kwargs = dict(
        filing_id=fid,
        cik="0000320193",
        statement_type="income_statement",
        metric_name="revenue",
        xbrl_tag=None,
        value=391035000000.0,
        unit="USD",
        period_start_date=None,
        period_end_date="2024-09-28",
        segment_name=None,
    )
    store.upsert_metric(**kwargs)
    store.upsert_metric(**{**kwargs, "value": 999.0})
    rows = store._fetch_dicts(
        "SELECT COUNT(*) AS n, MAX(value) AS v FROM financial_metrics WHERE filing_id = ?",
        [fid],
    )
    assert rows[0]["n"] == 1
    assert rows[0]["v"] == 999.0


def test_upsert_metric_deduplicates_named_segment(store_with_filing: tuple) -> None:
    store, fid = store_with_filing
    kwargs = dict(
        filing_id=fid,
        cik="0000320193",
        statement_type="income_statement",
        metric_name="revenue",
        xbrl_tag=None,
        value=100.0,
        unit="USD",
        period_start_date=None,
        period_end_date="2024-09-28",
        segment_name="Services",
    )
    store.upsert_metric(**kwargs)
    store.upsert_metric(**{**kwargs, "value": 200.0})
    rows = store._fetch_dicts(
        "SELECT COUNT(*) AS n FROM financial_metrics WHERE segment_name = 'Services'",
    )
    assert rows[0]["n"] == 1


def test_upsert_metric_consolidated_and_segment_coexist(store_with_filing: tuple) -> None:
    store, fid = store_with_filing
    base = dict(
        filing_id=fid,
        cik="0000320193",
        statement_type="income_statement",
        metric_name="revenue",
        xbrl_tag=None,
        unit="USD",
        period_start_date=None,
        period_end_date="2024-09-28",
    )
    store.upsert_metric(**base, value=391035000000.0, segment_name=None)
    store.upsert_metric(**base, value=96169000000.0, segment_name="Services")
    rows = store._fetch_dicts(
        "SELECT COUNT(*) AS n FROM financial_metrics WHERE filing_id = ?", [fid]
    )
    assert rows[0]["n"] == 2


def test_insert_metrics_batch_no_duplicates_on_rerun(store_with_filing: tuple) -> None:
    store, fid = store_with_filing
    batch = [
        dict(
            filing_id=fid,
            cik="0000320193",
            statement_type="income_statement",
            metric_name="revenue",
            value=391035000000.0,
            unit="USD",
            period_end_date="2024-09-28",
        ),
        dict(
            filing_id=fid,
            cik="0000320193",
            statement_type="income_statement",
            metric_name="gross_profit",
            value=170782000000.0,
            unit="USD",
            period_end_date="2024-09-28",
        ),
        dict(
            filing_id=fid,
            cik="0000320193",
            statement_type="income_statement",
            metric_name="net_income",
            value=93736000000.0,
            unit="USD",
            period_end_date="2024-09-28",
        ),
    ]
    store.insert_metrics_batch(batch)
    store.insert_metrics_batch(batch)  # second run - should not duplicate
    rows = store._fetch_dicts(
        "SELECT COUNT(*) AS n FROM financial_metrics WHERE filing_id = ?", [fid]
    )
    assert rows[0]["n"] == 3


def test_get_metrics_filter_by_name(store_with_filing: tuple) -> None:
    store, fid = store_with_filing
    for name, val in [("revenue", 391035000000.0), ("net_income", 93736000000.0)]:
        store.upsert_metric(
            filing_id=fid,
            cik="0000320193",
            statement_type="income_statement",
            metric_name=name,
            xbrl_tag=None,
            value=val,
            unit="USD",
            period_start_date=None,
            period_end_date="2024-09-28",
        )
    results = store.get_metrics("0000320193", metric_names=["revenue"])
    assert len(results) == 1
    assert results[0]["metric_name"] == "revenue"


def test_get_metrics_date_range(store_with_filing: tuple) -> None:
    store, fid = store_with_filing
    store.upsert_metric(
        filing_id=fid,
        cik="0000320193",
        statement_type="income_statement",
        metric_name="revenue",
        xbrl_tag=None,
        value=391035000000.0,
        unit="USD",
        period_start_date=None,
        period_end_date="2024-09-28",
    )
    results = store.get_metrics("0000320193", start_date="2024-01-01", end_date="2024-12-31")
    assert len(results) == 1
    results = store.get_metrics("0000320193", start_date="2025-01-01")
    assert len(results) == 0


def test_get_available_metrics_summary(store_with_filing: tuple) -> None:
    store, fid = store_with_filing
    store.upsert_metric(
        filing_id=fid,
        cik="0000320193",
        statement_type="income_statement",
        metric_name="revenue",
        xbrl_tag=None,
        value=391035000000.0,
        unit="USD",
        period_start_date=None,
        period_end_date="2024-09-28",
    )
    summary = store.get_available_metrics("0000320193")
    assert len(summary) == 1
    assert summary[0]["metric_name"] == "revenue"
    assert summary[0]["data_points"] == 1
    assert str(summary[0]["earliest"]) == "2024-09-28"
    assert str(summary[0]["latest"]) == "2024-09-28"


# ---------------------------------------------------------------------------
# Category 5: query_financials safety (4 tests)
# ---------------------------------------------------------------------------


def test_query_financials_select_works(store_with_aapl: DuckDBStore) -> None:
    results = store_with_aapl.query_financials("SELECT ticker FROM companies")
    assert len(results) == 1
    assert results[0]["ticker"] == "AAPL"


def test_query_financials_with_cte_works(store_with_aapl: DuckDBStore) -> None:
    results = store_with_aapl.query_financials(
        "WITH c AS (SELECT ticker FROM companies) SELECT * FROM c"
    )
    assert results[0]["ticker"] == "AAPL"


def test_query_financials_rejects_insert(store: DuckDBStore) -> None:
    with pytest.raises(ValueError, match="SELECT/WITH"):
        store.query_financials("INSERT INTO companies VALUES ('x', 'X', 'X Corp')")


def test_query_financials_rejects_drop(store: DuckDBStore) -> None:
    with pytest.raises(ValueError, match="SELECT/WITH"):
        store.query_financials("DROP TABLE companies")
