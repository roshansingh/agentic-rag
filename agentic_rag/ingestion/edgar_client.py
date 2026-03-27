"""EDGAR ingestion client for SEC financial filings.

This is Step 2 of the agentic RAG pipeline. It fetches 10-K and 10-Q filings
for a given ticker using edgartools, extracts structured financial metrics, and
stores them in DuckDB via DuckDBStore.

Step 3 (ChromaDB narrative ingestion) will reuse the filing.obj() access pattern
established here for risk factors and MD&A text.
"""

from __future__ import annotations

import logging
from datetime import date, datetime
from typing import Any

from edgar import Company, set_identity

from agentic_rag.config import (
    EDGAR_IDENTITY,
    EDGAR_QUARTERS_RECENT,
    EDGAR_YEARS_ANNUAL,
)
from agentic_rag.storage.duckdb_store import DuckDBStore

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# XBRL concept → canonical metric name mapping
#
# Each key is our canonical metric name (matches financial_metrics.metric_name).
# Each value is a list of XBRL concept names in priority order (first match wins).
# edgartools strips the "us-gaap:" namespace prefix in DataFrame column names.
# ---------------------------------------------------------------------------

STATEMENT_MAP: dict[str, str] = {
    "revenue": "income_statement",
    "cost_of_revenue": "income_statement",
    "gross_profit": "income_statement",
    "operating_income": "income_statement",
    "net_income": "income_statement",
    "basic_eps": "income_statement",
    "diluted_eps": "income_statement",
    "total_assets": "balance_sheet",
    "total_liabilities": "balance_sheet",
    "total_equity": "balance_sheet",
    "cash": "balance_sheet",
    "total_debt": "balance_sheet",
    "operating_cash_flow": "cash_flow",
    "capex": "cash_flow",
    "free_cash_flow": "cash_flow",  # computed, not directly mapped
}

UNIT_MAP: dict[str, str] = {
    "basic_eps": "USD/share",
    "diluted_eps": "USD/share",
}

XBRL_CONCEPT_PRIORITY: dict[str, list[tuple[str, str]]] = {
    # income statement
    "revenue": [
        ("Revenues", "us-gaap:Revenues"),
        (
            "RevenueFromContractWithCustomerExcludingAssessedTax",
            "us-gaap:RevenueFromContractWithCustomerExcludingAssessedTax",
        ),
        ("SalesRevenueNet", "us-gaap:SalesRevenueNet"),
        (
            "RevenueFromContractWithCustomerIncludingAssessedTax",
            "us-gaap:RevenueFromContractWithCustomerIncludingAssessedTax",
        ),
        ("NetRevenues", "us-gaap:NetRevenues"),
    ],
    "cost_of_revenue": [
        ("CostOfRevenue", "us-gaap:CostOfRevenue"),
        ("CostOfGoodsAndServicesSold", "us-gaap:CostOfGoodsAndServicesSold"),
        ("CostOfGoodsSold", "us-gaap:CostOfGoodsSold"),
    ],
    "gross_profit": [
        ("GrossProfit", "us-gaap:GrossProfit"),
    ],
    "operating_income": [
        ("OperatingIncomeLoss", "us-gaap:OperatingIncomeLoss"),
        (
            "IncomeLossFromContinuingOperationsBeforeIncomeTaxesExtraordinaryItemsNoncontrollingInterest",
            "us-gaap:IncomeLossFromContinuingOperationsBeforeIncomeTaxesExtraordinaryItemsNoncontrollingInterest",
        ),
    ],
    "net_income": [
        ("NetIncomeLoss", "us-gaap:NetIncomeLoss"),
        ("ProfitLoss", "us-gaap:ProfitLoss"),
        (
            "NetIncomeLossAvailableToCommonStockholdersBasic",
            "us-gaap:NetIncomeLossAvailableToCommonStockholdersBasic",
        ),
    ],
    "basic_eps": [
        ("EarningsPerShareBasic", "us-gaap:EarningsPerShareBasic"),
    ],
    "diluted_eps": [
        ("EarningsPerShareDiluted", "us-gaap:EarningsPerShareDiluted"),
    ],
    # balance sheet
    "total_assets": [
        ("Assets", "us-gaap:Assets"),
    ],
    "total_liabilities": [
        ("Liabilities", "us-gaap:Liabilities"),
        ("LiabilitiesAndStockholdersEquity", "us-gaap:LiabilitiesAndStockholdersEquity"),
    ],
    "total_equity": [
        ("StockholdersEquity", "us-gaap:StockholdersEquity"),
        (
            "StockholdersEquityIncludingPortionAttributableToNoncontrollingInterest",
            "us-gaap:StockholdersEquityIncludingPortionAttributableToNoncontrollingInterest",
        ),
        ("RetainedEarningsAccumulatedDeficit", "us-gaap:RetainedEarningsAccumulatedDeficit"),
    ],
    "cash": [
        (
            "CashAndCashEquivalentsAtCarryingValue",
            "us-gaap:CashAndCashEquivalentsAtCarryingValue",
        ),
        (
            "CashCashEquivalentsAndShortTermInvestments",
            "us-gaap:CashCashEquivalentsAndShortTermInvestments",
        ),
        (
            "CashAndCashEquivalentsAndShortTermInvestments",
            "us-gaap:CashAndCashEquivalentsAndShortTermInvestments",
        ),
    ],
    "total_debt": [
        ("LongTermDebt", "us-gaap:LongTermDebt"),
        (
            "LongTermDebtAndCapitalLeaseObligations",
            "us-gaap:LongTermDebtAndCapitalLeaseObligations",
        ),
        (
            "DebtLongtermAndShorttermCombinedAmount",
            "us-gaap:DebtLongtermAndShorttermCombinedAmount",
        ),
        ("LongTermDebtNoncurrent", "us-gaap:LongTermDebtNoncurrent"),
    ],
    # cash flow
    "operating_cash_flow": [
        (
            "NetCashProvidedByUsedInOperatingActivities",
            "us-gaap:NetCashProvidedByUsedInOperatingActivities",
        ),
        (
            "NetCashProvidedByUsedInOperatingActivitiesContinuingOperations",
            "us-gaap:NetCashProvidedByUsedInOperatingActivitiesContinuingOperations",
        ),
    ],
    "capex": [
        (
            "PaymentsToAcquirePropertyPlantAndEquipment",
            "us-gaap:PaymentsToAcquirePropertyPlantAndEquipment",
        ),
        ("CapitalExpenditures", "us-gaap:CapitalExpenditures"),
        ("PaymentsForCapitalImprovements", "us-gaap:PaymentsForCapitalImprovements"),
    ],
}

# Reverse lookup: XBRL concept name → (canonical_name, full_xbrl_tag)
_XBRL_TO_CANONICAL: dict[str, tuple[str, str]] = {}
for _canonical, _variants in XBRL_CONCEPT_PRIORITY.items():
    for _concept, _tag in _variants:
        if _concept not in _XBRL_TO_CANONICAL:  # first entry = highest priority
            _XBRL_TO_CANONICAL[_concept] = (_canonical, _tag)


def _iso(d: date | datetime | str | None) -> str | None:
    """Convert a date/datetime/string to ISO 8601 'YYYY-MM-DD' string, or None."""
    if d is None:
        return None
    if isinstance(d, str):
        return d[:10]
    return d.strftime("%Y-%m-%d")


def _extract_metrics_from_statement(
    statement: Any,
    period_end_date: str,
    period_start_date: str | None,
    is_quarterly: bool,
) -> list[dict[str, Any]]:
    """Extract canonical metrics from an edgartools Statement object.

    edgartools Statement.to_dataframe() returns a DataFrame with columns:
      - concept: e.g. 'us-gaap_RevenueFromContractWithCustomerExcludingAssessedTax'
      - dimension: False = consolidated total, True = segment breakdown
      - date columns (e.g. '2025-09-27') with numeric values

    We take only consolidated rows (dimension=False) and the most recent date column.

    Returns:
        List of partial metric dicts (missing filing_id, cik -- added by caller).
    """
    if statement is None:
        return []

    try:
        df = statement.to_dataframe()
    except Exception as exc:
        logger.debug("Could not convert statement to DataFrame: %s", exc)
        return []

    if df is None or df.empty:
        return []

    # Filter to consolidated (non-dimension) rows only
    if "dimension" in df.columns:
        df = df[df["dimension"] == False]  # noqa: E712

    if df.empty or "concept" not in df.columns:
        return []

    # Find date columns (formatted as YYYY-MM-DD strings)
    date_cols = [
        c
        for c in df.columns
        if isinstance(c, str) and len(c) == 10 and c[4] == "-" and c[7] == "-"
    ]
    if not date_cols:
        return []

    # Most recent period is the first date column
    recent_col = date_cols[0]

    metrics: list[dict[str, Any]] = []
    seen_canonicals: set[str] = set()

    for _, row in df.iterrows():
        raw_concept = row.get("concept", "")
        # Extract short concept name: 'us-gaap_RevenueFrom...' -> 'RevenueFrom...'
        concept_name = raw_concept.split("_", 1)[1] if "_" in raw_concept else raw_concept

        if concept_name not in _XBRL_TO_CANONICAL:
            continue

        canonical_name, xbrl_tag = _XBRL_TO_CANONICAL[concept_name]

        # Take only the first match per canonical name (highest priority)
        if canonical_name in seen_canonicals:
            continue

        raw_value = row.get(recent_col)
        if raw_value is None:
            continue
        try:
            value = float(raw_value)
        except (TypeError, ValueError):
            continue
        if value != value:  # NaN check
            continue

        seen_canonicals.add(canonical_name)
        statement_type = STATEMENT_MAP[canonical_name]
        unit = UNIT_MAP.get(canonical_name, "USD")

        metrics.append(
            {
                "statement_type": statement_type,
                "metric_name": canonical_name,
                "xbrl_tag": xbrl_tag,
                "value": value,
                "unit": unit,
                "period_start_date": period_start_date,
                "period_end_date": period_end_date,
                "is_quarterly": is_quarterly,
                "segment_name": None,
            }
        )

    return metrics


def _compute_free_cash_flow(metrics: list[dict[str, Any]]) -> dict[str, Any] | None:
    """Derive free_cash_flow = operating_cash_flow - |capex| if both are present."""
    ocf = next((m for m in metrics if m["metric_name"] == "operating_cash_flow"), None)
    capex = next((m for m in metrics if m["metric_name"] == "capex"), None)
    if ocf is None or capex is None:
        return None
    return {
        "statement_type": "cash_flow",
        "metric_name": "free_cash_flow",
        "xbrl_tag": None,
        "value": ocf["value"] - abs(capex["value"]),
        "unit": "USD",
        "period_start_date": ocf["period_start_date"],
        "period_end_date": ocf["period_end_date"],
        "is_quarterly": ocf["is_quarterly"],
        "segment_name": None,
    }


class EdgarClient:
    """Fetches SEC EDGAR filings and stores structured financials in DuckDB.

    Usage:
        store = DuckDBStore(DUCKDB_PATH)
        client = EdgarClient(store)
        client.ingest_ticker("AAPL")
        store.close()
    """

    def __init__(self, store: DuckDBStore) -> None:
        self._store = store
        set_identity(EDGAR_IDENTITY)
        logger.info("EdgarClient initialized with identity: %s", EDGAR_IDENTITY)

    def ingest_ticker(self, ticker: str) -> None:
        """Fetch and store all target filings for one ticker.

        Fetches last EDGAR_YEARS_ANNUAL 10-K filings and last
        EDGAR_QUARTERS_RECENT 10-Q filings. Idempotent.
        """
        logger.info("[%s] Starting ingestion", ticker)
        try:
            company = Company(ticker)
        except Exception as exc:
            logger.error("[%s] Could not load company from EDGAR: %s", ticker, exc)
            return

        cik = self._normalize_cik(company.cik)
        company_name = company.name or ticker

        self._store.upsert_company(cik=cik, ticker=ticker, company_name=company_name)
        logger.info("[%s] CIK=%s  name=%s", ticker, cik, company_name)

        self._ingest_form(ticker, cik, company, form="10-K", limit=EDGAR_YEARS_ANNUAL)
        self._ingest_form(ticker, cik, company, form="10-Q", limit=EDGAR_QUARTERS_RECENT)

        logger.info("[%s] Ingestion complete", ticker)

    @staticmethod
    def _normalize_cik(raw_cik: str | int) -> str:
        """Return a 10-digit zero-padded CIK string."""
        return str(raw_cik).zfill(10)

    def _ingest_form(
        self,
        ticker: str,
        cik: str,
        company: Any,
        form: str,
        limit: int,
    ) -> None:
        """Fetch and store up to `limit` filings of the given form type."""
        try:
            filings_collection = company.get_filings(form=form)
        except Exception as exc:
            logger.error("[%s] Could not fetch %s filings: %s", ticker, form, exc)
            return

        filings = list(filings_collection[:limit])
        logger.info("[%s] Found %d %s filings (limit=%d)", ticker, len(filings), form, limit)

        for filing in filings:
            try:
                self._ingest_single_filing(ticker, cik, filing, form)
            except Exception as exc:
                logger.warning(
                    "[%s] Skipping %s filing %s -- error: %s",
                    ticker,
                    form,
                    getattr(filing, "accession_number", "?"),
                    exc,
                )

    def _ingest_single_filing(
        self,
        ticker: str,
        cik: str,
        filing: Any,
        form: str,
    ) -> None:
        """Extract metadata + metrics from one filing and store in DuckDB."""
        # --- Period metadata ---
        period_end = _iso(
            getattr(filing, "period_of_report", None) or getattr(filing, "period", None)
        )
        filed = _iso(getattr(filing, "filing_date", None) or getattr(filing, "date", None))
        if not period_end or not filed:
            logger.debug("[%s] Missing period/filed date for filing, skipping", ticker)
            return

        period_end_dt = datetime.strptime(period_end, "%Y-%m-%d").date()
        fiscal_year = period_end_dt.year
        fiscal_quarter: int | None = None
        is_quarterly = form == "10-Q"

        if is_quarterly:
            fiscal_quarter = (period_end_dt.month - 1) // 3 + 1

        filing_id = self._store.upsert_filing(
            cik=cik,
            filing_type=form,
            period_end_date=period_end,
            fiscal_year=fiscal_year,
            fiscal_quarter=fiscal_quarter,
            filed_date=filed,
        )
        logger.debug("[%s] Upserted filing %s (period=%s)", ticker, filing_id, period_end)

        # --- Financial statements ---
        try:
            obj = filing.obj()
        except Exception as exc:
            logger.warning("[%s] Could not parse filing object for %s: %s", ticker, period_end, exc)
            return

        if obj is None:
            logger.debug("[%s] filing.obj() returned None for %s", ticker, period_end)
            return

        metrics: list[dict[str, Any]] = []

        for attr, period_start_offset in [
            ("income_statement", True),
            ("balance_sheet", False),
            ("cash_flow_statement", True),
        ]:
            statement = getattr(obj, attr, None)
            if statement is None:
                continue

            if period_start_offset and is_quarterly:
                period_start = _iso(
                    date(
                        period_end_dt.year if period_end_dt.month > 3 else period_end_dt.year - 1,
                        ((period_end_dt.month - 3) % 12) or 12,
                        1,
                    )
                )
            elif period_start_offset:
                period_start = _iso(date(period_end_dt.year - 1, period_end_dt.month, 1))
            else:
                period_start = None

            extracted = _extract_metrics_from_statement(
                statement=statement,
                period_end_date=period_end,
                period_start_date=period_start,
                is_quarterly=is_quarterly,
            )
            metrics.extend(extracted)

        # Derive free_cash_flow
        fcf = _compute_free_cash_flow(metrics)
        if fcf:
            metrics.append(fcf)

        if not metrics:
            logger.debug("[%s] No metrics extracted for filing %s", ticker, period_end)
            return

        for m in metrics:
            m["filing_id"] = filing_id
            m["cik"] = cik

        self._store.insert_metrics_batch(metrics)
        logger.info("[%s] Stored %d metrics for %s %s", ticker, len(metrics), form, period_end)

    def get_filing_obj(self, ticker: str, form: str, index: int = 0) -> Any:
        """Return a filing.obj() for narrative extraction (Step 3 setup).

        Args:
            ticker: Stock ticker.
            form: '10-K' or '10-Q'.
            index: 0 = most recent filing.

        Returns:
            TenK or TenQ object with .risk_factors, .management_discussion_and_analysis, etc.
        """
        company = Company(ticker)
        filings = company.get_filings(form=form)
        return filings[index].obj()
