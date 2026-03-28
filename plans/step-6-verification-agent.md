# Step 6: Verification Agent + Correctness Checks

**Status: APPROVED (after 2 planning iterations)**
**Date: 2026-03-26**

---

## Architecture Decision

**Hybrid Option A + B:**

- **Option A (prompt enhancement)**: Update `SYNTHESIS_AGENT_PROMPT` and `RETRIEVAL_AGENT_PROMPT`
  to enforce structured citation format, require derivation work for computed metrics, and
  surface confidence signals from ChromaDB distance scores. Zero latency cost.

- **Option B (separate verification agent)**: Add a `VERIFICATION_AGENT` that runs as an
  explicit second Python-level `_run_agent` call after synthesis. This is enforced in Python
  (`_run_verification` helper), not delegated to the orchestrator model — guaranteeing
  verification always runs regardless of orchestrator model behavior.

**Rejected Option C (verification loop)**: Would require either a second full pipeline run
(doubles cost) or re-entrant orchestrator logic not supported by the current `_make_options`
+ `_run_agent` design.

**Rejected pure Option A**: Prompt instructions cannot guarantee numeric accuracy because
the synthesis agent cannot re-run SQL queries to cross-check its output.

---

## File Changes

### 1. `agentic_rag/config.py` — Add `VERIFICATION_MODEL`

Add after `SYNTHESIS_MODEL`:

```python
VERIFICATION_MODEL: str = os.getenv("VERIFICATION_MODEL", "sonnet")
```

Rationale: Sonnet is sufficient for mechanical numeric cross-checking. Synthesis (creative,
holistic) stays on Opus; verification (spot-checking) uses Sonnet.

---

### 2. `agentic_rag/agents/prompts.py` — Three Changes

#### 2a. Update `SYNTHESIS_AGENT_PROMPT` Output Format section

Replace the existing `## Output Format` section with:

```
## Output Format
Provide a concise, professional answer that:
- Leads with the direct answer to the question
- For every numeric value derived by computation (margin, growth rate, ratio), show
  the formula and source values inline:
  "Gross margin = gross_profit / revenue = $X / $Y = Z%"
- Supports with data tables or quoted evidence
- Ends with structured citations in this exact format:
  [TICKER, FILING_TYPE, FISCAL_YEAR, SECTION]
  Examples: [AAPL, 10-K, FY2023, income_statement] or [AMZN, 10-Q, 2024-Q2, mda]
- If ALL retrieval results have distance > 0.50, begin your answer with:
  "LOW CONFIDENCE (retrieval): The narrative sources matched poorly. Numbers from SQL
  are reliable; qualitative claims should be independently verified."
- If SQL returned zero rows for a metric you were asked about, state:
  "No data available in database for [metric] [period]"
  Do not infer that metric's value from narrative text.
```

#### 2b. Update `RETRIEVAL_AGENT_PROMPT` — Add Similarity Score Reporting section

Add after the existing `## Guidelines` section:

```
## Similarity Score Reporting
When reporting search results, always include the similarity score for each result:
"[result text...] (Source: TICKER FILING_TYPE FISCAL_YEAR SECTION — Distance: X.XX [Good/Marginal/Poor])"

Thresholds:
- Good: distance < 0.30
- Marginal: distance 0.30–0.50
- Poor: distance > 0.50

If ALL results have distance > 0.50, begin your output with:
"WARNING: All retrieval results have poor similarity scores (all distances > 0.50).
Qualitative claims below are weakly grounded."

## Metadata Filtering
Always apply ticker and fiscal_year filters when the question names a specific company
and year. This prevents cross-company contamination in retrieval results.
```

#### 2c. Add `VERIFICATION_AGENT_PROMPT` constant

```python
VERIFICATION_AGENT_PROMPT = """\
You are a financial data verification specialist. You receive a draft answer from
the synthesis agent along with the SQL results and retrieval results it was based on.

## Your Verification Checklist

### 1. Numeric Accuracy
- Extract every numeric value from the draft answer
- For each number, find the corresponding row in <sql_results>
- If a number appears in the draft but cannot be found in sql_results, call
  query_financials to check the database directly
- If a number in the draft differs from the database value by more than 0.1%,
  correct it and note:
  "CORRECTED: draft stated X, database shows Y [TICKER, FILING_TYPE, FISCAL_YEAR]"

### 2. Citation Completeness
- Every factual claim (number, ratio, or quoted statement) must have a citation
  in format: [TICKER, FILING_TYPE, FISCAL_YEAR, SECTION]
- If a claim lacks a citation, add one if the source is traceable from sql_results
  or retrieval_results; otherwise annotate: "(source not traceable)"

### 3. Confidence Assessment
- Scan all distance values in <retrieval_results>
- If ALL distances > 0.50: prepend "LOW CONFIDENCE (retrieval quality poor)"
- If sql_results contains only empty rows or errors: prepend "LOW CONFIDENCE (no SQL data)"

### 4. Derived Metrics
- If a ratio or growth rate appears without showing the formula and source values,
  add the derivation inline: "= numerator / denominator = value"

## Output Format
Output the verified, corrected answer. Preserve the original structure and formatting.

If no corrections were needed, append to the citations section:
"Verification status: PASSED — all numbers match database records."

If corrections were made, list them in a "Verification corrections" section at the end.

If a number cannot be traced to any data source, annotate it: "(unverified)"

## Rules
- Do NOT add information not present in the original sql_results or retrieval_results
- Do NOT change the structure or formatting of the answer
- Use query_financials only when a number cannot be traced to the provided sql_results
- Use list_available_metrics to confirm a metric exists before querying
"""
```

---

### 3. `agentic_rag/agents/orchestrator.py` — Four Changes

#### 3a. Add imports

```python
# In the prompts import block, add:
from agentic_rag.agents.prompts import (
    DECOMPOSER_PROMPT,
    ORCHESTRATOR_PROMPT,
    RETRIEVAL_AGENT_PROMPT,
    ROUTER_PROMPT,
    SQL_AGENT_PROMPT,
    SYNTHESIS_AGENT_PROMPT,
    VERIFICATION_AGENT_PROMPT,   # add
)

# In the config import block, add:
from agentic_rag.config import (
    DECOMPOSER_MODEL,
    MCP_SERVER_COMMAND,
    MCP_SERVER_NAME,
    ORCHESTRATOR_MODEL,
    RETRIEVAL_AGENT_MODEL,
    ROUTER_MODEL,
    SQL_AGENT_MODEL,
    SYNTHESIS_MODEL,
    VERIFICATION_MODEL,           # add
)

# Add verification post-processor import:
from agentic_rag.agents.verification import CitationQuality, parse_citation_quality
```

#### 3b. Add `VERIFICATION_AGENT` definition (after `SYNTHESIS_AGENT`)

```python
VERIFICATION_AGENT = AgentDefinition(
    description=(
        "Cross-checks numeric claims in synthesis output against DuckDB; "
        "validates citation format and assesses retrieval confidence"
    ),
    prompt=VERIFICATION_AGENT_PROMPT,
    model=VERIFICATION_MODEL,
    tools=[
        "mcp__rag_tools__query_financials",
        "mcp__rag_tools__list_available_metrics",
        "mcp__rag_tools__get_company_info",
    ],
)
```

#### 3c. Update `_make_options()` to include verification agent

```python
def _make_options() -> ClaudeAgentOptions:
    return ClaudeAgentOptions(
        model=ORCHESTRATOR_MODEL,
        agents={
            "router": ROUTER_AGENT,
            "query_decomposer": DECOMPOSER_AGENT,
            "sql_agent": SQL_AGENT,
            "retrieval_agent": RETRIEVAL_AGENT,
            "synthesis_agent": SYNTHESIS_AGENT,
            "verification_agent": VERIFICATION_AGENT,   # add
        },
        mcp_servers=_MCP_SERVERS,
        allowed_tools=["Agent"],
        permission_mode="bypassPermissions",
    )
```

#### 3d. Add `_run_verification` helper and update `run_query`

```python
async def _run_verification(synthesis_output: str, options: ClaudeAgentOptions) -> str:
    """Run the verification agent on the synthesis output.

    The verification agent is invoked with the synthesis draft as its user-level
    prompt. Its system prompt (VERIFICATION_AGENT_PROMPT) is already attached via
    AgentDefinition — do not re-inject it here to avoid duplication.

    If verification fails for any reason, logs a WARNING and returns the original
    synthesis output. Verification is a best-effort safeguard, not a hard gate.

    Args:
        synthesis_output: The draft answer from the synthesis agent.
        options: The ClaudeAgentOptions containing the verification_agent definition.

    Returns:
        The verified (and potentially corrected) answer string.
    """
    verification_prompt = (
        "Please verify the following synthesis answer against the data sources "
        "it was based on. Apply all checklist items in your instructions.\n\n"
        f"<synthesis_draft>\n{synthesis_output}\n</synthesis_draft>"
    )
    try:
        return await _run_agent(verification_prompt, options)
    except AgentError as exc:
        logger.warning(
            "Verification agent failed, returning unverified synthesis output: %s", exc
        )
        return synthesis_output


async def run_query(question: str) -> str:
    """Run the full multi-agent pipeline for a financial question.

    Pipeline:
    1. Orchestrator calls: router → decomposer (if complex) → sql_agent /
       retrieval_agent → synthesis_agent
    2. Python-enforced verification: _run_verification checks numeric accuracy,
       citation completeness, and confidence
    3. Post-processing: parse_citation_quality logs quality signals

    Args:
        question: Natural language financial question.

    Returns:
        A verified, cited answer string.

    Raises:
        AgentError: If the main pipeline fails unrecoverably.
    """
    full_prompt = f"{ORCHESTRATOR_PROMPT}\n\n---\n\nUser question: {question}"
    options = _make_options()
    try:
        # Step 1: Main pipeline (synthesis output is the result)
        synthesis_result = await _run_agent(full_prompt, options)

        # Step 2: Verification (Python-enforced, always runs)
        verified_result = await _run_verification(synthesis_result, options)

        # Step 3: Post-process quality signals (non-blocking)
        quality = parse_citation_quality(verified_result)
        if quality.low_confidence:
            logger.warning("Low-confidence answer for question: %r", question)
        if quality.unverified_count > 0:
            logger.warning(
                "%d unverified number(s) in answer for question: %r",
                quality.unverified_count,
                question,
            )

        return verified_result
    except AgentError:
        raise
    except Exception as exc:
        logger.exception("Unexpected error in run_query")
        raise AgentError(f"Pipeline error: {exc}") from exc
```

Note: `run_query_sync` does not need changes — it calls `asyncio.run(run_query(question))`.

---

### 4. `agentic_rag/agents/verification.py` — New File

```python
"""Post-processing utilities for verifying answer quality.

These functions parse annotations left by the verification agent to produce
structured quality signals. They are non-blocking: they log quality metrics
but do not modify the answer returned to the caller.
"""
from __future__ import annotations

import re
from dataclasses import dataclass

# Matches: [AAPL, 10-K, FY2023, income_statement] or [AMZN, 10-Q, 2024-Q2, mda]
_CITATION_RE = re.compile(
    r"\[([A-Z]{1,5}),\s*(10-[KQ]),\s*(FY\d{4}|\d{4}-Q[1-4]),\s*([\w_]+)\]"
)

# Matches numeric financial values (with optional $, B, M, K, %)
_NUMBER_RE = re.compile(
    r"\$?[\d,]+\.?\d*\s*(?:billion|million|[BMK%])?",
    re.IGNORECASE,
)

_UNVERIFIED_RE = re.compile(r"\(unverified\)", re.IGNORECASE)
_LOW_CONFIDENCE_RE = re.compile(r"LOW CONFIDENCE", re.IGNORECASE)
_PASSED_RE = re.compile(r"Verification status:\s*PASSED", re.IGNORECASE)


@dataclass
class CitationQuality:
    """Quality signals parsed from a verification-agent answer.

    Attributes:
        citations_found: Number of valid [TICKER, FILING_TYPE, FISCAL_YEAR, SECTION]
            citations found in the answer.
        numeric_values_found: Count of numeric values identified in the answer.
        unverified_count: Number of "(unverified)" annotations left by the
            verification agent (numbers it could not trace to any data source).
        low_confidence: True if the verification agent prepended a LOW CONFIDENCE
            warning (poor retrieval scores or no SQL data).
        verification_passed: True if the verification agent found no corrections
            needed and appended "Verification status: PASSED".
    """

    citations_found: int = 0
    numeric_values_found: int = 0
    unverified_count: int = 0
    low_confidence: bool = False
    verification_passed: bool = False


def parse_citation_quality(answer: str) -> CitationQuality:
    """Parse a verified answer string and return quality metrics.

    Reads annotations left by the verification agent. Does not re-query
    any data source. Intended for logging and observability only.

    Args:
        answer: The final answer string returned by the verification agent.

    Returns:
        CitationQuality with quality signal fields populated.
    """
    return CitationQuality(
        citations_found=len(_CITATION_RE.findall(answer)),
        numeric_values_found=len(_NUMBER_RE.findall(answer)),
        unverified_count=len(_UNVERIFIED_RE.findall(answer)),
        low_confidence=bool(_LOW_CONFIDENCE_RE.search(answer)),
        verification_passed=bool(_PASSED_RE.search(answer)),
    )
```

---

## Implementation Order

1. `agentic_rag/config.py` — add `VERIFICATION_MODEL` (trivial, no dependencies)
2. `agentic_rag/agents/verification.py` — create new file
3. `agentic_rag/agents/prompts.py` — update 2 prompts + add `VERIFICATION_AGENT_PROMPT`
4. `agentic_rag/agents/orchestrator.py` — add agent, helper, update `run_query`
5. Write tests

Estimated effort: ~3 hours

---

## Risks and Trade-offs

| Risk | Mitigation |
|------|------------|
| Verification adds ~1 Sonnet API call per query | Acceptable; Sonnet is cost-efficient. Verification failure falls back to unverified output — no hard failure. |
| `_run_verification` may fail | Try/except logs WARNING and returns synthesis output. Public API never raises due to verification failure alone. |
| Regex in `parse_citation_quality` may over-count numeric values | This function is observability-only — over-counting does not affect the answer. |
| Verification agent may still miss corrections | Prompt restricts it to provided data only. It cannot introduce new claims. Remaining risk is acceptable for a RAG system. |
| `ORCHESTRATOR_PROMPT` unchanged | Intentional. Verification is Python-enforced. The orchestrator model's job ends after synthesis. |

---

## Test Strategy

### `tests/test_verification.py` (new)

```python
# test_parse_citation_quality_clean_answer
# - answer with valid [AAPL, 10-K, FY2023, income_statement] citation
# - assert citations_found == 1, low_confidence == False

# test_parse_citation_quality_low_confidence
# - answer starting with "LOW CONFIDENCE (retrieval quality poor)"
# - assert low_confidence == True

# test_parse_citation_quality_unverified
# - answer containing "(unverified)"
# - assert unverified_count == 1

# test_parse_citation_quality_passed
# - answer with "Verification status: PASSED"
# - assert verification_passed == True

# test_citation_regex_annual_format
# - "[AAPL, 10-K, FY2023, income_statement]" matches _CITATION_RE

# test_citation_regex_quarterly_format
# - "[AMZN, 10-Q, 2024-Q2, mda]" matches _CITATION_RE
```

### `tests/test_orchestrator.py` (extend or new)

```python
# test_run_query_calls_verification
# - mock _run_agent to return canned synthesis output on first call, "VERIFIED" on second
# - call run_query("test question")
# - assert _run_agent was called twice

# test_run_query_verification_failure_returns_synthesis
# - first _run_agent call returns synthesis output
# - _run_verification raises AgentError
# - assert run_query returns synthesis output (not an error)
# - assert logger.warning was called

# test_run_query_logs_low_confidence
# - verified result contains "LOW CONFIDENCE"
# - assert logger.warning called with "Low-confidence answer"

# test_run_query_logs_unverified_numbers
# - verified result contains "(unverified)"
# - assert logger.warning called with "unverified number(s)"
```

### `tests/test_prompts.py` (smoke tests)

```python
# test_synthesis_prompt_citation_format
# - assert "[TICKER, FILING_TYPE, FISCAL_YEAR, SECTION]" in SYNTHESIS_AGENT_PROMPT

# test_retrieval_prompt_distance_thresholds
# - assert "0.30" in RETRIEVAL_AGENT_PROMPT
# - assert "0.50" in RETRIEVAL_AGENT_PROMPT

# test_verification_prompt_checklist_sections
# - assert "Numeric Accuracy" in VERIFICATION_AGENT_PROMPT
# - assert "Citation Completeness" in VERIFICATION_AGENT_PROMPT
# - assert "Confidence Assessment" in VERIFICATION_AGENT_PROMPT
```

Run all tests: `uv run pytest tests/ -v`
