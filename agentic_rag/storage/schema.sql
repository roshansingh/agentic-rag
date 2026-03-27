-- =============================================================================
-- DuckDB schema for SEC EDGAR financial data
-- 3-table design per converged architecture debate (debates/1-agentic-rag-architecture.md)
-- per_share_data and segments tables deferred to post-v1 (nullable segment_name handles v1)
--
-- TABLE SUMMARY (for SQL Agent context injection in Step 5):
--
--   companies         - one row per company
--                       cik VARCHAR PK (10-digit zero-padded, e.g. '0000320193')
--                       ticker VARCHAR (e.g. 'AAPL')
--                       company_name VARCHAR
--
--   filings           - one row per SEC filing
--                       filing_id VARCHAR PK (UUID)
--                       cik VARCHAR FK -> companies
--                       filing_type VARCHAR ('10-K' or '10-Q')
--                       period_end_date DATE
--                       fiscal_year INTEGER
--                       fiscal_quarter INTEGER (NULL for annual 10-K)
--                       filed_date DATE
--
--   financial_metrics - one row per metric per filing (largest table)
--                       metric_id VARCHAR PK (UUID)
--                       filing_id VARCHAR FK -> filings
--                       cik VARCHAR FK -> companies
--                       statement_type VARCHAR ('income_statement' | 'balance_sheet' | 'cash_flow')
--                       metric_name VARCHAR (canonical name, see below)
--                       xbrl_tag VARCHAR (e.g. 'us-gaap:Revenues', NULL if unmapped)
--                       value DOUBLE (USD absolute values, e.g. 394300000000 for $394.3B)
--                       unit VARCHAR ('USD' | 'USD/share' | 'shares')
--                       period_start_date DATE (NULL for balance sheet point-in-time)
--                       period_end_date DATE
--                       is_quarterly BOOLEAN (TRUE = single quarter, FALSE = TTM/annual)
--                       segment_name VARCHAR ('' = consolidated total, 'Services' = segment)
--
-- CANONICAL METRIC NAMES:
--   income_statement:  revenue, cost_of_revenue, gross_profit, operating_income,
--                      net_income, basic_eps, diluted_eps
--   balance_sheet:     total_assets, total_liabilities, total_equity, cash, total_debt
--   cash_flow:         operating_cash_flow, capex, free_cash_flow
--
-- COMMON QUERY PATTERNS:
--   Latest annual value:
--     SELECT fm.value FROM financial_metrics fm
--     JOIN filings f ON fm.filing_id = f.filing_id
--     JOIN companies c ON c.cik = fm.cik
--     WHERE c.ticker = 'AAPL' AND f.filing_type = '10-K'
--       AND fm.metric_name = 'revenue' AND fm.segment_name = ''
--     ORDER BY f.period_end_date DESC LIMIT 1
--
--   YoY growth (window function):
--     SELECT fiscal_year, value,
--            LAG(value) OVER (PARTITION BY cik, metric_name ORDER BY period_end_date) AS prev_value
--     FROM financial_metrics JOIN filings USING (filing_id)
--     WHERE metric_name = 'revenue' AND filing_type = '10-K'
--
--   Cross-company margin comparison:
--     SELECT c.ticker, f.fiscal_year,
--            gross_profit.value / revenue.value AS gross_margin
--     FROM filings f
--     JOIN companies c ON c.cik = f.cik
--     JOIN financial_metrics gross_profit ON gross_profit.filing_id = f.filing_id
--       AND gross_profit.metric_name = 'gross_profit'
--     JOIN financial_metrics revenue ON revenue.filing_id = f.filing_id
--       AND revenue.metric_name = 'revenue'
--     WHERE f.filing_type = '10-K'
-- =============================================================================

-- DuckDB schema for SEC EDGAR financial data
-- 3-table design per converged architecture debate (debates/1-agentic-rag-architecture.md)
-- per_share_data and segments tables explicitly deferred to post-v1

CREATE TABLE IF NOT EXISTS companies (
    cik           VARCHAR PRIMARY KEY,   -- 10-digit zero-padded EDGAR CIK (e.g. '0000320193')
    ticker        VARCHAR NOT NULL,
    company_name  VARCHAR NOT NULL
);

-- ticker uniqueness enforced via index (DuckDB unique index = unique constraint)
CREATE UNIQUE INDEX IF NOT EXISTS idx_companies_ticker ON companies (ticker);

CREATE TABLE IF NOT EXISTS filings (
    filing_id       VARCHAR PRIMARY KEY,  -- application-generated UUID
    cik             VARCHAR NOT NULL REFERENCES companies(cik),
    filing_type     VARCHAR NOT NULL,     -- '10-K' or '10-Q'
    period_end_date DATE    NOT NULL,
    fiscal_year     INTEGER NOT NULL,
    fiscal_quarter  INTEGER,             -- NULL for annual 10-K filings
    filed_date      DATE    NOT NULL
);

-- natural business key: one filing per company+type+period
CREATE UNIQUE INDEX IF NOT EXISTS idx_filings_natural_key
    ON filings (cik, filing_type, period_end_date);

CREATE INDEX IF NOT EXISTS idx_filings_cik        ON filings (cik);
CREATE INDEX IF NOT EXISTS idx_filings_cik_period ON filings (cik, period_end_date);

CREATE TABLE IF NOT EXISTS financial_metrics (
    metric_id         VARCHAR PRIMARY KEY,  -- application-generated UUID
    filing_id         VARCHAR NOT NULL REFERENCES filings(filing_id),
    cik               VARCHAR NOT NULL REFERENCES companies(cik),
    statement_type    VARCHAR NOT NULL,     -- 'income_statement', 'balance_sheet', 'cash_flow'
    metric_name       VARCHAR NOT NULL,     -- e.g. 'revenue', 'net_income', 'basic_eps'
    xbrl_tag          VARCHAR,             -- e.g. 'us-gaap:Revenues', NULL if not available
    value             DOUBLE  NOT NULL,     -- IEEE 754 double, sufficient for USD values in EDGAR
    unit              VARCHAR NOT NULL,     -- 'USD', 'USD/share', 'shares'
    period_start_date DATE,               -- NULL for point-in-time balance sheet items
    period_end_date   DATE    NOT NULL,
    is_quarterly      BOOLEAN NOT NULL DEFAULT FALSE,
    segment_name      VARCHAR NOT NULL DEFAULT ''  -- '' for consolidated, e.g. 'Services' for segments
);

-- natural business key for deduplication on re-ingestion.
-- segment_name uses '' (empty string) as the consolidated sentinel so that the standard
-- unique index treats two consolidated rows as equal (NULL != NULL in SQL indexes).
CREATE UNIQUE INDEX IF NOT EXISTS idx_metrics_natural_key
    ON financial_metrics (filing_id, metric_name, segment_name);

-- primary analytical access pattern: metrics for a company over time
CREATE INDEX IF NOT EXISTS idx_metrics_cik_metric_period
    ON financial_metrics (cik, metric_name, period_end_date);

CREATE INDEX IF NOT EXISTS idx_metrics_cik_period
    ON financial_metrics (cik, period_end_date);

CREATE INDEX IF NOT EXISTS idx_metrics_filing_id
    ON financial_metrics (filing_id)
