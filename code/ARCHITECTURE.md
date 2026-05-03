# Support Agent — Architecture

## High-Level Architecture

```
Input (JSON / CSV / CLI)
        ↓
    main.py ←—— CLI layer (argparse, CSV I/O)
        ↓
  SupportAgent ←—— Orchestrator (agent.py)
        ↓
  ┌─────┬──────┬───────────┬────────┐
  ↓     ↓      ↓           ↓       ↓
Retriever  Classifier  Synthesizer  Models
```

---

## Layer by Layer

### 1. Entry Layer — `main.py`

- Accepts input in 4 modes: `--query`, `--input`, `--csv`, `--interactive`
- Normalizes input to a standard JSON format `{issue, subject, company}`
- For CSV: reads rows, feeds each to agent, collects output columns back
- Knows nothing about how the agent works internally

---

### 2. Data Layer — `ingestion.py` + `indexer.py`

```
data/
  <company>/
    <product_area>/
      doc.md       → product_area inferred from folder name
    root_doc.md    → product_area = "general"
```

**Ingestion (`ingestion.py`):**

- Scans `data/<company>/` recursively
- Splits docs into overlapping word chunks (400 words, 80 overlap)
- Tags each chunk with `company` and `product_area`

**Indexer (`indexer.py`):**

- Builds two indexes per company:
  - FAISS — dense vector index using `all-MiniLM-L6-v2` embeddings (semantic similarity)
  - BM25 — sparse keyword index (exact/partial word match)
- Persists to `indexes/<company>/faiss.index`, `bm25.pkl`, `chunks.pkl`
- Loads lazily at agent startup

---

### 3. Retrieval Layer — `retriever.py`

```
Query
  ├── BM25  → top 20 ranked by keyword match
  └── FAISS → top 20 ranked by semantic similarity
            ↓
     RRF Fusion (Reciprocal Rank Fusion)
            ↓
     Top 5 chunks with RRF scores
```

- **BM25** catches exact keyword matches (e.g. "delete", "login")
- **FAISS** catches semantic matches (e.g. "remove" ≈ "delete")
- **RRF** combines both rankings without needing to normalize scores:

```
score(doc) = 1/(k + rank_bm25) + 1/(k + rank_faiss)
```

- Returns top 5 `(Chunk, rrf_score)` pairs

---

### 4. Classification Layer — `classifier.py`

Two independent decisions:

**Request Type (keyword matching):**

```
issue + subject
      ↓
  social?   → "thank you", "thanks", "cheers"  (< 8 words)
  invalid?  → "hi", "hello", "test"            (< 5 words)
  bug?      → "error", "crash", "500", "down"
  feature?  → "add", "wish", "enhancement"
  else      → "product_issue"
```

**Status (threshold-based):**

```
social / invalid        → always "Replied"
unknown company         → always "Escalated"
no retrieval results    → "Escalated"
RRF score < 0.015       → "Escalated" (low confidence)
bug + RRF score < 0.02  → "Escalated" (bugs need higher confidence)
else                    → "Replied"
```

---

### 5. Synthesis Layer — `synthesizer.py`

```
status == Escalated      → fixed escalation message  (no LLM call)
request_type == social   → fixed friendly message    (no LLM call)
else
  → top 3 chunks joined as context
  → GPT-4o mini called with:
       system: "plain text, no markdown, start with Hi,"
       user:   issue + corpus context
  → clean response returned
```

- LLM only called when confident enough to reply
- Product area inferred from the most frequent chunk `product_area` in top results

---

### 6. Models Layer — `models.py`

```
Query
  ├── issue: str       (required, non-empty)
  ├── subject: str     (optional)
  └── company: str     (normalized to lowercase)

AgentResponse
  ├── status: "Replied" | "Escalated"
  ├── product_area: str  (normalized to lowercase)
  ├── response: str
  ├── justification: str
  └── request_type: "product_issue" | "feature_request" | "bug" | "invalid" | "social"
```

---

## Full Data Flow

```
1. Input:     {"issue": "cant delete conversation", "subject": "", "company": "claude"}
                        ↓
2. Retrieval: BM25 + FAISS search over claude corpus
              → top 5 chunks from data/claude/privacy/delete_conversation.md
                        ↓
3. Classify:  request_type = "product_issue"  (no bug/feature/social keywords)
                        ↓
4. Status:    RRF score = 0.03 > 0.02 threshold → "Replied"
                        ↓
5. Synthesize: top 3 chunks → GPT-4o mini → clean plain-text response
                        ↓
6. Output:    {status, product_area, response, justification, request_type}
```

---

## Design Patterns Used

| Pattern             | Where                          | Purpose                                      |
|---------------------|--------------------------------|----------------------------------------------|
| RAG                 | Overall architecture           | Ground responses in real docs                |
| Facade              | `SupportAgent`                 | Single interface hiding internal complexity  |
| Pipeline            | `agent.process()`              | Fixed sequence of processing stages          |
| Lazy Initialization | `get_embedder()`, `_get_client()` | Load heavy resources only when needed     |
| DTO                 | `Query`, `AgentResponse`       | Typed, validated data transfer between layers|
| Repository          | `indexer.py`                   | Abstracts all index storage and loading      |
| Strategy            | BM25 + FAISS hybrid            | Two retrieval strategies fused together      |

---

## Key Design Decisions

| Decision                        | Reason                                                        |
|---------------------------------|---------------------------------------------------------------|
| Per-company indexes             | Isolates knowledge bases, scales to many companies            |
| Hybrid BM25 + FAISS             | BM25 for exact matches, FAISS for semantic — better together  |
| RRF over score normalization    | RRF does not require scores to be on the same scale           |
| LLM only on Replied             | Saves API cost — escalated tickets do not need LLM            |
| `product_area` from folder structure | Zero config — just organize files in folders             |
