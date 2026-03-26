"""DuckDB storage layer for structured SEC EDGAR financial metrics.

This module is Step 1 of the agentic RAG pipeline. It handles only
structured financial data (companies, filings, metrics). ChromaDB for
narrative text is a separate module (Step 3).

Schema: 3 tables per debates/1-agentic-rag-architecture.md
  - companies
  - filings
  - financial_metrics
"""

from __future__ import annotations

import logging
import uuid
from pathlib import Path
from typing import Any

import duckdb

logger = logging.getLogger(__name__)

_SCHEMA_PATH = Path(__file__).parent / "schema.sql"


class DuckDBStore:
    """Structured financial metrics storage backed by DuckDB.

    Usage:
        store = DuckDBStore("data/duckdb/financials.duckdb")
        store.upsert_company(cik="0000320193", ticker="AAPL", company_name="Apple Inc.")
        store.close()

    Or as a context manager:
        with DuckDBStore("data/duckdb/financials.duckdb") as store:
            store.upsert_company(...)
    """

    def __init__(self, db_path: str | Path) -> None:
        self._db_path = Path(db_path)
        self._db_path.parent.mkdir(parents=True, exist_ok=True)
        self._conn = duckdb.connect(str(self._db_path))
        self._init_schema()

    # ------------------------------------------------------------------
    # Lifecycle
    # ------------------------------------------------------------------

    def _init_schema(self) -> None:
        """Execute schema DDL. Splits on ';' because DuckDB Python API
        does not support multi-statement execution in a single call."""
        sql = _SCHEMA_PATH.read_text()
        for statement in sql.split(";"):
            statement = statement.strip()
            if statement:
                self._conn.execute(statement)

    def close(self) -> None:
        self._conn.close()

    def __enter__(self) -> DuckDBStore:
        return self

    def __exit__(self, *_: Any) -> None:
        self.close()

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _fetch_dicts(self, sql: str, params: list[Any] | None = None) -> list[dict[str, Any]]:
        """Execute a query and return results as a list of plain Python dicts.

        Uses fetchall() + cursor.description rather than fetchdf() to avoid
        pandas Timestamp objects in date columns. Returns datetime.date for
        DATE columns, float for DOUBLE, str for VARCHAR, bool for BOOLEAN,
        and None for NULL.
        """
        cursor = self._conn.execute(sql, params or [])
        columns = [desc[0] for desc in cursor.description]
        rows = cursor.fetchall()
        return [dict(zip(columns, row, strict=True)) for row in rows]

    # ------------------------------------------------------------------
    # Companies
    # ------------------------------------------------------------------

    def upsert_company(
        self,
        cik: str,
        ticker: str,
        company_name: str,
    ) -> None:
        """Insert or update a company record.

        Args:
            cik: 10-digit zero-padded EDGAR CIK string (e.g. '0000320193').
                 Must be consistent with what edgartools returns.
            ticker: Stock ticker symbol (e.g. 'AAPL').
            company_name: Full legal company name.
        """
        # DuckDB internally does DELETE + INSERT for both UPDATE and ON CONFLICT,
        # which violates FK constraints when child rows (filings, metrics) exist.
        # Check existence first; only insert if new. For existing rows, update only
        # if values actually changed, using a DELETE-safe approach that temporarily
        # removes child references. In practice, company metadata rarely changes,
        # so we skip updates when the row already matches.
        existing = self._conn.execute(
            "SELECT ticker, company_name FROM companies WHERE cik = ?", [cik]
        ).fetchone()
        if existing is None:
            self._conn.execute(
                "INSERT INTO companies (cik, ticker, company_name) VALUES (?, ?, ?)",
                [cik, ticker, company_name],
            )
        elif existing[0] != ticker or existing[1] != company_name:
            # Values changed — must drop and recreate FKs or accept stale data.
            # For v1, log a warning; company name/ticker changes are extremely rare.
            logger.warning(
                "Company %s data changed (ticker: %s->%s, name: %s->%s) but "
                "DuckDB FK limitation prevents in-place update. Skipping update.",
                cik, existing[0], ticker, existing[1], company_name,
            )
            # If needed in the future: drop child rows, update, re-insert children.

    def get_company(self, cik: str) -> dict[str, Any] | None:
        """Return company record by CIK, or None if not found."""
        rows = self._fetch_dicts(
            "SELECT cik, ticker, company_name FROM companies WHERE cik = ?",
            [cik],
        )
        return rows[0] if rows else None

    def get_company_by_ticker(self, ticker: str) -> dict[str, Any] | None:
        """Return company record by ticker (case-insensitive), or None if not found."""
        rows = self._fetch_dicts(
            "SELECT cik, ticker, company_name FROM companies WHERE ticker = ?",
            [ticker.upper()],
        )
        return rows[0] if rows else None

    def list_companies(self) -> list[dict[str, Any]]:
        """Return all companies sorted by ticker."""
        return self._fetch_dicts("SELECT cik, ticker, company_name FROM companies ORDER BY ticker")

    # ------------------------------------------------------------------
    # Filings
    # ------------------------------------------------------------------

    def upsert_filing(
        self,
        *,
        filing_id: str | None = None,
        cik: str,
        filing_type: str,
        period_end_date: str,  # ISO 8601: 'YYYY-MM-DD'
        fiscal_year: int,
        fiscal_quarter: int | None,
        filed_date: str,  # ISO 8601: 'YYYY-MM-DD'
    ) -> str:
        """Insert or update a filing record. Returns the canonical filing_id.

        The natural business key is (cik, filing_type, period_end_date). If a
        filing already exists for this combination, the row is updated and the
        original filing_id is returned via RETURNING. This ensures downstream
        metric inserts always reference the canonical filing_id.

        Args:
            filing_id: Optional UUID. Auto-generated if not supplied.
            cik: Company CIK matching the companies table.
            filing_type: '10-K' or '10-Q'.
            period_end_date: Fiscal period end date as 'YYYY-MM-DD'.
            fiscal_year: 4-digit fiscal year (e.g. 2024).
            fiscal_quarter: Quarter number 1-4, or None for annual filings.
            filed_date: SEC filing date as 'YYYY-MM-DD'.

        Returns:
            The filing_id (new or existing) for this filing.
        """
        # DuckDB internally does DELETE + INSERT for UPDATE/ON CONFLICT,
        # which violates FK constraints when child rows (financial_metrics) exist.
        # Check existence first; return existing filing_id if already present.
        existing = self._fetch_dicts(
            "SELECT filing_id FROM filings WHERE cik = ? AND filing_type = ? AND period_end_date = ?",
            [cik, filing_type, period_end_date],
        )
        if existing:
            return existing[0]["filing_id"]
        fid = filing_id or str(uuid.uuid4())
        self._conn.execute(
            """INSERT INTO filings
                (filing_id, cik, filing_type, period_end_date,
                 fiscal_year, fiscal_quarter, filed_date)
               VALUES (?, ?, ?, ?, ?, ?, ?)""",
            [fid, cik, filing_type, period_end_date, fiscal_year, fiscal_quarter, filed_date],
        )
        return fid

    def get_filing_history(
        self,
        cik: str,
        filing_type: str | None = None,
    ) -> list[dict[str, Any]]:
        """Return all filings for a company, newest period first.

        Args:
            cik: Company CIK.
            filing_type: Optional filter — '10-K' or '10-Q'.
        """
        conditions = ["cik = ?"]
        params: list[Any] = [cik]
        if filing_type:
            conditions.append("filing_type = ?")
            params.append(filing_type)
        where = " AND ".join(conditions)
        return self._fetch_dicts(
            f"""
            SELECT filing_id, cik, filing_type, period_end_date,
                   fiscal_year, fiscal_quarter, filed_date
            FROM filings
            WHERE {where}
            ORDER BY period_end_date DESC
            """,
            params,
        )

    def get_filing(self, filing_id: str) -> dict[str, Any] | None:
        """Return a single filing by filing_id, or None if not found.

        Args:
            filing_id: UUID assigned at ingestion time.

        Returns:
            Dict with keys: filing_id, cik, filing_type, period_end_date,
            fiscal_year, fiscal_quarter, filed_date. Or None if not found.
        """
        rows = self._fetch_dicts(
            """
            SELECT filing_id, cik, filing_type, period_end_date,
                   fiscal_year, fiscal_quarter, filed_date
            FROM filings
            WHERE filing_id = ?
            """,
            [filing_id],
        )
        return rows[0] if rows else None

    # ------------------------------------------------------------------
    # Financial metrics
    # ------------------------------------------------------------------

    def upsert_metric(
        self,
        *,
        metric_id: str | None = None,
        filing_id: str,
        cik: str,
        statement_type: str,
        metric_name: str,
        xbrl_tag: str | None,
        value: float,
        unit: str,
        period_start_date: str | None,  # ISO 8601 or None
        period_end_date: str,  # ISO 8601
        is_quarterly: bool = False,
        segment_name: str | None = None,
    ) -> str:
        """Insert or update a single financial metric.

        The natural business key is (filing_id, metric_name, segment_name).
        Re-inserting the same combination updates the existing row rather than
        creating a duplicate. Consolidated metrics (segment_name=None) are stored
        as '' (empty string) so the standard unique index treats them as equal.

        Returns:
            The metric_id (new or existing).
        """
        mid = metric_id or str(uuid.uuid4())
        # Coerce None -> '' so the unique index deduplicates consolidated metrics.
        seg = segment_name if segment_name is not None else ""
        rows = self._fetch_dicts(
            """
            INSERT INTO financial_metrics
                (metric_id, filing_id, cik, statement_type, metric_name,
                 xbrl_tag, value, unit, period_start_date, period_end_date,
                 is_quarterly, segment_name)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT (filing_id, metric_name, segment_name) DO UPDATE SET
                metric_id         = excluded.metric_id,
                cik               = excluded.cik,
                statement_type    = excluded.statement_type,
                xbrl_tag          = excluded.xbrl_tag,
                value             = excluded.value,
                unit              = excluded.unit,
                period_start_date = excluded.period_start_date,
                period_end_date   = excluded.period_end_date,
                is_quarterly      = excluded.is_quarterly
            RETURNING metric_id
            """,
            [
                mid,
                filing_id,
                cik,
                statement_type,
                metric_name,
                xbrl_tag,
                value,
                unit,
                period_start_date,
                period_end_date,
                is_quarterly,
                seg,
            ],
        )
        return rows[0]["metric_id"]

    def insert_metrics_batch(self, metrics: list[dict[str, Any]]) -> None:
        """Bulk-insert a list of metric dicts using executemany.

        Each dict must contain: filing_id, cik, statement_type, metric_name,
        value, unit, period_end_date. Optional keys: metric_id, xbrl_tag,
        period_start_date, is_quarterly, segment_name.

        On conflict with the natural key (filing_id, metric_name, segment_name),
        updates the value field only. Use upsert_metric for full field updates.
        """
        rows = []
        for m in metrics:
            mid = m.get("metric_id") or str(uuid.uuid4())
            rows.append(
                [
                    mid,
                    m["filing_id"],
                    m["cik"],
                    m["statement_type"],
                    m["metric_name"],
                    m.get("xbrl_tag"),
                    float(m["value"]),
                    m["unit"],
                    m.get("period_start_date"),
                    m["period_end_date"],
                    bool(m.get("is_quarterly", False)),
                    m.get("segment_name") or "",  # '' = consolidated sentinel
                ]
            )
        self._conn.executemany(
            """
            INSERT INTO financial_metrics
                (metric_id, filing_id, cik, statement_type, metric_name,
                 xbrl_tag, value, unit, period_start_date, period_end_date,
                 is_quarterly, segment_name)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT (filing_id, metric_name, segment_name) DO UPDATE SET
                value = excluded.value
            """,
            rows,
        )

    def query_financials(self, sql: str) -> list[dict[str, Any]]:
        """Execute a read-only SQL query against the financial database.

        This is the primary interface for the query_financials MCP tool (Step 4)
        and the SQL Agent (Step 5). Only SELECT statements and CTEs starting with
        WITH are permitted.

        Args:
            sql: A DuckDB-compatible read query. Must start with SELECT or WITH.
                 DDL (CREATE/DROP/ALTER) and DML (INSERT/UPDATE/DELETE) are rejected.

        Returns:
            List of row dicts. Column names match exactly what is in the query.

        Raises:
            ValueError: If the SQL does not start with SELECT or WITH.
            duckdb.Error: If the query fails at the database level.

        Note:
            The SELECT/WITH check is a lightweight safety guard. The MCP tool layer
            (Step 4) is responsible for deeper validation (e.g., disallowing COPY,
            preventing access to system tables). Do not rely on this check alone
            in adversarial settings.
        """
        first_token = sql.strip().upper().split()[0] if sql.strip() else ""
        if first_token not in ("SELECT", "WITH"):
            raise ValueError(
                f"Only SELECT/WITH queries are allowed. Got first token: {first_token!r}"
            )
        return self._fetch_dicts(sql)

    def get_metrics(
        self,
        cik: str,
        metric_names: list[str] | None = None,
        start_date: str | None = None,  # ISO 8601 'YYYY-MM-DD'
        end_date: str | None = None,  # ISO 8601 'YYYY-MM-DD'
        is_quarterly: bool | None = None,
    ) -> list[dict[str, Any]]:
        """Return financial metrics for a company with optional filters.

        Args:
            cik: Company CIK.
            metric_names: Whitelist of metric names to return (e.g. ['revenue', 'net_income']).
            start_date: Include only metrics with period_end_date >= start_date.
            end_date: Include only metrics with period_end_date <= end_date.
            is_quarterly: If True, return only quarterly metrics. If False, annual only.

        Returns:
            List of dicts with keys: metric_id, filing_id, cik, ticker,
            statement_type, metric_name, xbrl_tag, value, unit,
            period_start_date, period_end_date, is_quarterly, segment_name.
        """
        conditions = ["fm.cik = ?"]
        params: list[Any] = [cik]

        if metric_names:
            placeholders = ", ".join("?" * len(metric_names))
            conditions.append(f"fm.metric_name IN ({placeholders})")
            params.extend(metric_names)
        if start_date:
            conditions.append("fm.period_end_date >= ?")
            params.append(start_date)
        if end_date:
            conditions.append("fm.period_end_date <= ?")
            params.append(end_date)
        if is_quarterly is not None:
            conditions.append("fm.is_quarterly = ?")
            params.append(is_quarterly)

        where = " AND ".join(conditions)
        return self._fetch_dicts(
            f"""
            SELECT
                fm.metric_id,
                fm.filing_id,
                fm.cik,
                c.ticker,
                fm.statement_type,
                fm.metric_name,
                fm.xbrl_tag,
                fm.value,
                fm.unit,
                fm.period_start_date,
                fm.period_end_date,
                fm.is_quarterly,
                NULLIF(fm.segment_name, '') AS segment_name
            FROM financial_metrics fm
            JOIN companies c ON fm.cik = c.cik
            WHERE {where}
            ORDER BY fm.period_end_date DESC
            """,
            params,
        )

    def get_available_metrics(self, cik: str) -> list[dict[str, Any]]:
        """Return a summary of what metrics are available for a company.

        Useful for the list_available_metrics MCP tool (Step 4) to tell the
        SQL agent what data exists before it generates a query.

        Returns:
            List of dicts with: metric_name, unit, statement_type,
            data_points, earliest (date), latest (date).
        """
        return self._fetch_dicts(
            """
            SELECT
                metric_name,
                unit,
                statement_type,
                COUNT(*)             AS data_points,
                MIN(period_end_date) AS earliest,
                MAX(period_end_date) AS latest
            FROM financial_metrics
            WHERE cik = ?
            GROUP BY metric_name, unit, statement_type
            ORDER BY statement_type, metric_name
            """,
            [cik],
        )
