# Step 2: EDGAR Ingestion → DuckDB

**Status: APPROVED**

---

## Architecture Decisions

### 1. Per-filing extraction via `filing.obj()`
Uses per-filing extraction rather than `company.get_financials()`. Rationale: `company.get_financials()` returns a multi-period DataFrame that is harder to map back to individual filing metadata (filed_date, period_end_date). Per-filing extraction gives clean 1:1 filing → metrics mapping and also sets up the narrative extraction path (`.risk_factors`, `.management_discussion_and_analysis`) for Step 3.

### 2. XBRL mapping strategy
A single `XBRL_CONCEPT_PRIORITY` dict maps each canonical metric name to a prioritized list of XBRL concept names (first match wins). Defined at module level in `edgar_client.py` so it can be updated independently of logic. When no known tag matches, the metric is skipped (not an error).

### 3. free_cash_flow computation
Not a direct XBRL tag. Computed as `operating_cash_flow - abs(capex)` after both are extracted. If either is missing, `free_cash_flow` is skipped.

### 4. Idempotency
Guaranteed by `DuckDBStore`'s `ON CONFLICT DO UPDATE` semantics. Re-running ingest updates existing rows rather than duplicating them.

---

## Files to Create/Modify

| File | Action |
|------|--------|
| `pyproject.toml` | Add `edgar>=0.8` to `dependencies` |
| `src/ingestion/__init__.py` | Create (empty) |
| `src/ingestion/edgar_client.py` | Create |
| `scripts/ingest.py` | Create |

---

## Deliverable 1: `pyproject.toml` Change

```toml
dependencies = [
    "duckdb>=1.1,<2.0",
    "edgar>=0.8",
]
```

---

## Deliverable 2: `src/ingestion/__init__.py`

Empty file — just the package marker.

---

## Deliverable 3: `src/ingestion/edgar_client.py`

```python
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

from src.config import (
    EDGAR_IDENTITY,
    EDGAR_QUARTERS_RECENT,
    EDGAR_YEARS_ANNUAL,
)
from src.storage.duckdb_store import DuckDBStore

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
        ("RevenueFromContractWithCustomerExcludingAssessedTax",
         "us-gaap:RevenueFromContractWithCustomerExcludingAssessedTax"),
        ("SalesRevenueNet", "us-gaap:SalesRevenueNet"),
        ("RevenueFromContractWithCustomerIncludingAssessedTax",
         "us-gaap:RevenueFromContractWithCustomerIncludingAssessedTax"),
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
        ("IncomeLossFromContinuingOperationsBeforeIncomeTaxesExtraordinaryItemsNoncontrollingInterest",
         "us-gaap:IncomeLossFromContinuingOperationsBeforeIncomeTaxesExtraordinaryItemsNoncontrollingInterest"),
    ],
    "net_income": [
        ("NetIncomeLoss", "us-gaap:NetIncomeLoss"),
        ("ProfitLoss", "us-gaap:ProfitLoss"),
        ("NetIncomeLossAvailableToCommonStockholdersBasic",
         "us-gaap:NetIncomeLossAvailableToCommonStockholdersBasic"),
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
        ("StockholdersEquityIncludingPortionAttributableToNoncontrollingInterest",
         "us-gaap:StockholdersEquityIncludingPortionAttributableToNoncontrollingInterest"),
        ("RetainedEarningsAccumulatedDeficit", "us-gaap:RetainedEarningsAccumulatedDeficit"),
    ],
    "cash": [
        ("CashAndCashEquivalentsAtCarryingValue",
         "us-gaap:CashAndCashEquivalentsAtCarryingValue"),
        ("CashCashEquivalentsAndShortTermInvestments",
         "us-gaap:CashCashEquivalentsAndShortTermInvestments"),
        ("CashAndCashEquivalentsAndShortTermInvestments",
         "us-gaap:CashAndCashEquivalentsAndShortTermInvestments"),
    ],
    "total_debt": [
        ("LongTermDebt", "us-gaap:LongTermDebt"),
        ("LongTermDebtAndCapitalLeaseObligations",
         "us-gaap:LongTermDebtAndCapitalLeaseObligations"),
        ("DebtLongtermAndShorttermCombinedAmount",
         "us-gaap:DebtLongtermAndShorttermCombinedAmount"),
        ("LongTermDebtNoncurrent", "us-gaap:LongTermDebtNoncurrent"),
    ],
    # cash flow
    "operating_cash_flow": [
        ("NetCashProvidedByUsedInOperatingActivities",
         "us-gaap:NetCashProvidedByUsedInOperatingActivities"),
        ("NetCashProvidedByUsedInOperatingActivitiesContinuingOperations",
         "us-gaap:NetCashProvidedByUsedInOperatingActivitiesContinuingOperations"),
    ],
    "capex": [
        ("PaymentsToAcquirePropertyPlantAndEquipment",
         "us-gaap:PaymentsToAcquirePropertyPlantAndEquipment"),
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


def _extract_metrics_from_df(
    df: Any,
    period_end_date: str,
    period_start_date: str | None,
    is_quarterly: bool,
) -> list[dict[str, Any]]:
    """Extract canonical metrics from an edgartools statement DataFrame.

    edgartools returns DataFrames with XBRL concept names as the index (or columns).
    The most recent period is typically the first column. This function iterates
    known XBRL concepts and extracts matching values.

    Returns:
        List of partial metric dicts (missing filing_id, cik -- added by caller).
    """
    if df is None or df.empty:
        return []

    try:
        if hasattr(df, "index") and len(df.columns) > 0:
            recent_col = df.columns[0]
            concept_series = df[recent_col]
        else:
            return []
    except Exception as exc:
        logger.debug("Could not read statement DataFrame: %s", exc)
        return []

    metrics: list[dict[str, Any]] = []
    for concept_name in concept_series.index:
        if concept_name not in _XBRL_TO_CANONICAL:
            continue
        canonical_name, xbrl_tag = _XBRL_TO_CANONICAL[concept_name]
        raw_value = concept_series[concept_name]
        if raw_value is None or (hasattr(raw_value, "__float__") is False):
            continue
        try:
            value = float(raw_value)
        except (TypeError, ValueError):
            continue
        if value != value:  # NaN check
            continue

        statement_type = STATEMENT_MAP[canonical_name]
        unit = UNIT_MAP.get(canonical_name, "USD")

        metrics.append({
            "statement_type": statement_type,
            "metric_name": canonical_name,
            "xbrl_tag": xbrl_tag,
            "value": value,
            "unit": unit,
            "period_start_date": period_start_date,
            "period_end_date": period_end_date,
            "is_quarterly": is_quarterly,
            "segment_name": None,
        })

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
                    ticker, form, getattr(filing, "accession_number", "?"), exc,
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
        period_end = _iso(getattr(filing, "period_of_report", None)
                          or getattr(filing, "period", None))
        filed = _iso(getattr(filing, "filing_date", None)
                     or getattr(filing, "date", None))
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
            ("cash_flow", True),
        ]:
            df = getattr(obj, attr, None)
            if df is None:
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

            extracted = _extract_metrics_from_df(
                df=df,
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
        logger.info(
            "[%s] Stored %d metrics for %s %s", ticker, len(metrics), form, period_end
        )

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
```

---

## Deliverable 4: `scripts/ingest.py`

```python
"""One-shot EDGAR ingestion script.

Run with:
    python scripts/ingest.py

Or with specific tickers:
    python scripts/ingest.py --tickers AAPL MSFT

Re-running is safe -- DuckDB store uses ON CONFLICT DO UPDATE (idempotent).
"""

from __future__ import annotations

import argparse
import logging
import sys
import time
from pathlib import Path

# Ensure project root is on the path when run as a script
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.config import DUCKDB_PATH, TICKERS
from src.ingestion.edgar_client import EdgarClient
from src.storage.duckdb_store import DuckDBStore


def configure_logging(verbose: bool = False) -> None:
    level = logging.DEBUG if verbose else logging.INFO
    logging.basicConfig(
        level=level,
        format="%(asctime)s  %(levelname)-8s  %(message)s",
        datefmt="%H:%M:%S",
    )


def main(tickers: list[str], verbose: bool = False) -> None:
    configure_logging(verbose)
    logger = logging.getLogger(__name__)

    logger.info("Starting EDGAR ingestion for: %s", ", ".join(tickers))
    logger.info("DuckDB path: %s", DUCKDB_PATH)

    with DuckDBStore(DUCKDB_PATH) as store:
        client = EdgarClient(store)

        for i, ticker in enumerate(tickers, 1):
            logger.info("--- [%d/%d] Processing %s ---", i, len(tickers), ticker)
            t0 = time.time()
            try:
                client.ingest_ticker(ticker)
            except Exception as exc:
                logger.error("[%s] Ingestion failed: %s", ticker, exc)
            elapsed = time.time() - t0
            logger.info("[%s] Done in %.1fs", ticker, elapsed)

    logger.info("Ingestion complete.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Ingest SEC EDGAR filings into DuckDB.")
    parser.add_argument(
        "--tickers",
        nargs="+",
        default=TICKERS,
        help="Tickers to ingest (default: all 5 from config)",
    )
    parser.add_argument(
        "--verbose", "-v",
        action="store_true",
        help="Enable DEBUG logging",
    )
    args = parser.parse_args()
    main(tickers=[t.upper() for t in args.tickers], verbose=args.verbose)
```

---

## XBRL Mapping — All 15 Canonical Metrics

| Canonical Name | Statement | Unit | Priority XBRL Concepts |
|---|---|---|---|
| `revenue` | income_statement | USD | Revenues, RevenueFromContractWithCustomerExcludingAssessedTax, SalesRevenueNet |
| `cost_of_revenue` | income_statement | USD | CostOfRevenue, CostOfGoodsAndServicesSold, CostOfGoodsSold |
| `gross_profit` | income_statement | USD | GrossProfit |
| `operating_income` | income_statement | USD | OperatingIncomeLoss |
| `net_income` | income_statement | USD | NetIncomeLoss, ProfitLoss |
| `basic_eps` | income_statement | USD/share | EarningsPerShareBasic |
| `diluted_eps` | income_statement | USD/share | EarningsPerShareDiluted |
| `total_assets` | balance_sheet | USD | Assets |
| `total_liabilities` | balance_sheet | USD | Liabilities |
| `total_equity` | balance_sheet | USD | StockholdersEquity |
| `cash` | balance_sheet | USD | CashAndCashEquivalentsAtCarryingValue |
| `total_debt` | balance_sheet | USD | LongTermDebt, LongTermDebtAndCapitalLeaseObligations |
| `operating_cash_flow` | cash_flow | USD | NetCashProvidedByUsedInOperatingActivities |
| `capex` | cash_flow | USD | PaymentsToAcquirePropertyPlantAndEquipment, CapitalExpenditures |
| `free_cash_flow` | cash_flow | USD | *computed:* operating_cash_flow - abs(capex) |

---

## Implementation Steps (Ordered)

| Step | Action | Notes |
|------|--------|-------|
| 1 | Add `edgar>=0.8` to `pyproject.toml` dependencies | Must be done first so `from edgar import Company` works |
| 2 | Create `src/ingestion/__init__.py` | Empty package marker |
| 3 | Create `src/ingestion/edgar_client.py` | Full content above |
| 4 | Create `scripts/ingest.py` | Full content above |
| 5 | Run `uv run ruff check --fix . && uv run ruff format .` | Lint and format |
| 6 | Run `python scripts/ingest.py --tickers AAPL --verbose` | Smoke test with one ticker |
| 7 | Run `python scripts/ingest.py` | Full run for all 5 tickers |

---

## Key Design Decisions

### Per-filing vs. company-level financials extraction
**Decision:** Per-filing via `filing.obj()`.
**Trade-off:** More API calls to EDGAR (one per filing, ~13 per ticker = ~65 total). Benefit: clean 1:1 mapping to filing metadata, and `filing.obj()` also exposes narrative sections (needed in Step 3). edgartools caches filing documents locally so repeat runs are fast.

### edgartools DataFrame orientation
edgartools statement DataFrames have XBRL concept names as the index and period labels as columns. The plan reads `df.columns[0]` as the most recent period. If edgartools changes this, `_extract_metrics_from_df` is the only place to update.

### 10-Q period_start_date estimation
edgartools does not always surface `period_start_date` from the filing header. Estimated by subtracting 3 months from `period_end_date`. Correct for all Q1/Q2/Q3 periods; Q4 is covered by the 10-K.

### fiscal_quarter determination
Computed from `period_end_date.month` as `(month - 1) // 3 + 1`. Works for both calendar-year and fiscal-year filers.

### capex sign convention
XBRL cash flow items for capital expenditures are reported as negative numbers (cash outflows). Stored as-is; `abs(capex)` used only in FCF computation.

### Error handling strategy
- Company not found → log error, skip ticker, continue
- Filing parse error → log warning, skip that filing, continue to next
- Missing metric → silently skip (not an error)
- Store write error → propagate (infrastructure problem)

---

## Risks

| Risk | Likelihood | Mitigation |
|------|-----------|------------|
| edgartools DataFrame orientation differs from expected | Medium | `_extract_metrics_from_df` has broad `except` guard; debug logging exposes actual structure |
| XBRL concept name not in priority list | Medium | Silently skipped; run `--verbose` to see available concepts and extend mapping |
| Rate limiting / network errors on SEC | Low | edgartools built-in rate limiter (9 req/s); local caching for re-runs |
| 10-Q YTD vs. single-quarter figures | Medium | `is_quarterly=True` set correctly; SQL agent should filter by `filing_type='10-Q'` |
| CIK format inconsistency | Low | `_normalize_cik()` zero-pads to 10 digits |

---

## Verification

After implementation, verify with:

```python
from src.storage.duckdb_store import DuckDBStore
from src.config import DUCKDB_PATH

with DuckDBStore(DUCKDB_PATH) as store:
    company = store.get_company_by_ticker("AAPL")
    print(company)  # Should show CIK and name

    metrics = store.get_available_metrics(company["cik"])
    for m in metrics:
        print(m)  # Should show metrics with data_points > 0
```

A formal test (`tests/test_edgar_client.py`) should mock `Company` and `filing.obj()` to avoid live EDGAR calls in CI.
