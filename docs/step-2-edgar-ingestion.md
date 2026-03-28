# Step 2: EDGAR Ingestion

**Goal:** Fetch 10-K and 10-Q filings from SEC EDGAR, extract structured financial metrics, and store them in DuckDB.

## What is EDGAR?

EDGAR (Electronic Data Gathering, Analysis, and Retrieval) is the SEC's system where all public companies file their financial reports. Every 10-K (annual) and 10-Q (quarterly) filing is publicly available, including structured data in XBRL format.

We use the `edgartools` Python library to interact with EDGAR. It handles:
- API authentication (SEC requires an identity string)
- Rate limiting (SEC limits to 9 requests/second)
- XBRL parsing (extracts structured financial statements as DataFrames)

## The EDGAR client

**File:** `agentic_rag/ingestion/edgar_client.py`

The `EdgarClient` wraps edgartools and maps SEC data into our DuckDB schema.

### How it works

```python
from edgar import Company, set_identity

# SEC requires you to identify yourself
set_identity("Your Name your@email.com")

# Get a company by ticker
company = Company("AAPL")

# Get filings
filings_10k = company.get_filings(form="10-K")
filings_10q = company.get_filings(form="10-Q")

# Get structured financial data
financials = company.get_financials()
income_stmt = financials.income_statement
balance_sheet = financials.balance_sheet
cash_flow = financials.cash_flow_statement
```

### The XBRL mapping problem

This is the trickiest part of the ingestion. Different companies use different XBRL tags for the same concept. For example, revenue might be tagged as:

- `Revenues`
- `RevenueFromContractWithCustomerExcludingAssessedTax`
- `SalesRevenueNet`
- `RevenueFromContractWithCustomerIncludingAssessedTax`

Our client maps all these variants to the canonical name `revenue`. The mapping is priority-ordered -- we try the most common tag first, then fall back to alternatives:

```python
XBRL_CONCEPT_MAP = {
    "revenue": [
        "Revenues",
        "RevenueFromContractWithCustomerExcludingAssessedTax",
        "SalesRevenueNet",
        "RevenueFromContractWithCustomerIncludingAssessedTax",
    ],
    "net_income": [
        "NetIncomeLoss",
        "ProfitLoss",
        "NetIncomeLossAvailableToCommonStockholdersBasic",
    ],
    # ... 15 canonical metrics total
}
```

### Extracting metrics from financial statements

Each financial statement (income statement, balance sheet, cash flow) comes as a DataFrame with XBRL concept tags as rows and time periods as columns. The extraction process:

1. Filter to consolidated rows only (no segment breakdowns at this stage)
2. Pick the most recent date column
3. Match XBRL tags to canonical metric names
4. Store the value with metadata (statement type, period dates, unit)

### Free cash flow derivation

Free cash flow isn't always reported directly, so we compute it:

```
free_cash_flow = operating_cash_flow - |capex|
```

We take the absolute value of capex because it's reported as negative in cash flow statements.

### The ingestion script

**File:** `scripts/ingest.py`

```bash
# Ingest all 5 default tickers (structured data only)
uv run python scripts/ingest.py

# Ingest specific tickers
uv run python scripts/ingest.py --tickers AAPL MSFT

# Include narrative text (chunking + embeddings)
uv run python scripts/ingest.py --narrative

# Debug logging
uv run python scripts/ingest.py --verbose
```

The script processes each ticker sequentially with a small delay between companies to respect SEC rate limits.

### What gets stored

After ingestion, you'll have data like this in DuckDB:

```sql
-- What companies do we have?
SELECT ticker, company_name FROM companies;
-- AAPL | Apple Inc.
-- AMZN | Amazon.com, Inc.
-- ...

-- What metrics are available for Apple?
SELECT metric_name, COUNT(*) as data_points,
       MIN(period_end_date) as earliest,
       MAX(period_end_date) as latest
FROM financial_metrics
WHERE cik = '0000320193'
GROUP BY metric_name;

-- Apple's revenue over time
SELECT f.fiscal_year, fm.value
FROM financial_metrics fm
JOIN filings f ON fm.filing_id = f.filing_id
WHERE fm.metric_name = 'revenue'
  AND fm.cik = '0000320193'
ORDER BY f.fiscal_year;
```

## What you should understand after this step

- How SEC EDGAR data is structured (companies, filings, XBRL financial statements)
- Why XBRL tag normalization is necessary and how priority-based mapping works
- The edgartools library for accessing SEC data
- How to handle rate limits and idempotent ingestion
