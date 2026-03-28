# Step 3: Chunking & ChromaDB

**Goal:** Extract narrative text from SEC filings, chunk it into searchable pieces, embed it with a finance-specific model, and store it in ChromaDB for semantic search.

## Why do we need a vector store?

DuckDB handles the numbers -- revenue, margins, EPS. But SEC filings contain valuable text too:

- **Risk Factors** -- what could go wrong (lawsuits, regulation, competition)
- **Management Discussion & Analysis (MD&A)** -- management's view on performance and outlook
- **Business Description** -- what the company does and how it makes money

This text can't be queried with SQL. Instead, we embed it as vectors and use semantic similarity search. When someone asks "What are Apple's main competitive risks?", the vector store finds the most relevant chunks of text.

## The chunking strategy

**File:** `agentic_rag/ingestion/chunker.py`

### Why not just store whole sections?

An MD&A section can be 10,000+ tokens. Language models have context limits, and retrieval works better with focused chunks. We want each chunk to be:

- **Small enough** to be relevant to a specific question (~750 tokens)
- **Large enough** to contain complete thoughts (not cut mid-sentence)
- **Overlapping** so we don't lose context at boundaries

### How chunking works

1. **Extract sections** from the filing object (MD&A, risk factors, business description)
2. **Clean the text** -- strip HTML tables (those go to DuckDB instead), remove tags, collapse whitespace
3. **Sliding window** -- walk through the text in 750-token windows with 150-token overlap
4. **Skip short sections** -- anything under 200 characters is too small to be useful

```
Section text: [===============================================]

Chunk 1:      [==========]
Chunk 2:            [==========]     <-- 150 token overlap
Chunk 3:                  [==========]
```

### Sections extracted

For **10-K** (annual reports):
- Management Discussion & Analysis (`mda`)
- Risk Factors (`risk_factors`)
- Business Description (`business`)
- Market Risk Disclosures (`market_risk`)

For **10-Q** (quarterly reports):
- Management Discussion & Analysis
- Risk Factors
- Market Risk Disclosures

### Chunk metadata

Every chunk carries metadata that enables filtered search later:

```python
{
    "chunk_id": "uuid5-deterministic-id",
    "text": "The company's revenue increased 8% year over year...",
    "company_ticker": "AAPL",
    "filing_type": "10-K",
    "fiscal_year": 2024,
    "fiscal_quarter": None,  # None for annual
    "section_type": "mda",
    "filing_date": "2024-11-01",
    "chunk_index": 3,
    "total_chunks": 12
}
```

### Deterministic chunk IDs

Chunk IDs are generated with UUID5 (a hash-based UUID). The inputs are the ticker, filing type, year, quarter, section, and chunk index. This means:

- Re-running ingestion produces the same IDs
- ChromaDB's upsert deduplicates automatically
- No duplicate chunks even if you run the script twice

## The embedding pipeline

**File:** `agentic_rag/ingestion/embedder.py`

### Why Voyage Finance-2?

Not all embedding models are equal. General-purpose models (like OpenAI's text-embedding-3-large) work well on general text, but Voyage Finance-2 is trained specifically on financial documents. In benchmarks, it shows ~24% better retrieval accuracy on financial text.

The system auto-selects the provider:
- If `VOYAGE_API_KEY` is set, use Voyage Finance-2
- Otherwise, fall back to OpenAI text-embedding-3-large

### How embedding works

```python
embedder = Embedder()

# Embed a list of text strings
embeddings = embedder.embed_texts(["Apple's revenue grew 8%...", "Risk factors include..."])
# Returns: list of float vectors, one per input text

# Embed chunks (pairs each chunk with its embedding)
pairs = embedder.embed_chunks(chunks)
# Returns: list of (chunk_dict, embedding_vector) tuples
```

Embeddings are generated in batches (default: 32 at a time) to stay within API rate limits.

## ChromaDB storage

**File:** `agentic_rag/storage/vector_store.py`

### Why ChromaDB?

ChromaDB is an embedded vector database -- no server to run, just a Python library that persists to disk. It supports:

- **Metadata filtering** -- search only Apple's 10-K risk factors, not all companies
- **Cosine similarity** -- the standard distance metric for text embeddings
- **Persistence** -- data survives between Python sessions

### Storing chunks

```python
vector_store = VectorStore()

# Store chunks with their embeddings
vector_store.upsert_chunks(chunks_with_embeddings)
# Each item is (chunk_dict, embedding_vector)
```

The upsert is idempotent -- calling it again with the same chunks is a no-op.

### Searching

```python
# Embed the query
query_embedding = embedder.embed_texts(["What are Apple's main risks?"])[0]

# Search with metadata filters
results = vector_store.search(
    query_embedding=query_embedding,
    n_results=5,
    filters={"company_ticker": "AAPL", "section_type": "risk_factors"}
)
```

Each result includes the text, a similarity distance score, and all metadata.

### Why metadata filtering matters

Without filtering, a search for "revenue growth" might return chunks from all 5 companies mixed together. Metadata pre-filtering ensures you only search within the relevant company and filing type. This prevents **cross-company contamination** -- one of the biggest accuracy risks in multi-entity RAG systems.

## Running the narrative ingestion

```bash
# Full pipeline: structured + narrative
uv run python scripts/ingest.py --narrative

# Narrative only (skip DuckDB)
uv run python scripts/ingest.py --skip-structured --narrative
```

## What you should understand after this step

- Why RAG systems need both structured data (SQL) and unstructured text (vectors)
- How sliding-window chunking with overlap preserves context
- Why finance-specific embeddings outperform general models
- How metadata filtering prevents cross-company contamination in search
- The role of deterministic IDs in idempotent data pipelines
