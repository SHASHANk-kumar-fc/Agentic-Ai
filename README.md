# Support Agent

An AI-powered support ticket agent that automatically classifies and responds to customer support queries using a company-specific knowledge base and GPT-4o mini.

---

## How It Works

1. Loads support documentation from `data/<company>/` folders
2. Builds a hybrid BM25 + FAISS search index per company
3. For each ticket — retrieves relevant docs, classifies the request, and generates a clean plain-text response using GPT-4o mini
4. Outputs `status`, `product_area`, `response`, `justification`, and `request_type`

---

## Prerequisites

- Python 3.10 or higher
- An OpenAI API key (GPT-4o mini access)

---

## Setup

### 1. Clone the repository

```bash
git clone https://github.com/SHASHANk-kumar-fc/Agentic-Ai.git
cd Agentic-Ai
```

### 2. Create and activate a virtual environment

```bash
python3 -m venv venv
source venv/bin/activate
```

On Windows:

```
venv\Scripts\activate
```

### 3. Install dependencies

```bash
python -m pip install -r code/requirements.txt
```

### 4. Add your OpenAI API key

Create a `.env` file in the project root:

```
OPENAI_API_KEY=sk-your-key-here
```

### 5. Add your support documents

Place `.md`, `.txt`, or `.rst` files under `data/<company>/`:

```
data/
  claude/
    privacy/
      delete_conversation.md
    billing/
      refunds.md
    api_errors.md
```

- Subfolder name becomes the `product_area` (e.g. `privacy`, `billing`)
- Files in the root of `data/<company>/` get `product_area = "general"`

### 6. Build indexes (run once, or after adding new documents)

```bash
python code/main.py --reindex
```

---

## Running the Agent

### Process a CSV file (recommended for production)

```bash
python code/main.py --csv support_tickets/support_tickets.csv --output support_tickets/output.csv
```

Input CSV must have these columns (case-insensitive):

| Column    | Required | Description                                      |
|-----------|----------|--------------------------------------------------|
| `issue`   | Yes      | The support ticket body                          |
| `company` | Yes      | Company name (must match a folder in `data/`)    |
| `subject` | No       | Ticket subject line                              |

Output CSV will include all original columns plus:

| Column          | Description                                                    |
|-----------------|----------------------------------------------------------------|
| `Response`      | Generated support reply                                        |
| `Product Area`  | Inferred product area                                          |
| `Status`        | `Replied` or `Escalated`                                       |
| `Request Type`  | `bug`, `feature_request`, `product_issue`, `social`, `invalid` |
| `Justification` | Why the agent replied or escalated                             |

### Single query

```bash
python code/main.py --query "{\"issue\": \"How do I delete a conversation?\", \"subject\": \"\", \"company\": \"claude\"}"
```

### From a JSON file

```bash
python code/main.py --input query.json
```

### Interactive mode

```bash
python code/main.py --interactive
```

Type a JSON query and press Enter. `Ctrl+C` to exit.

---

## Project Structure

```
Agentic-Ai/
├── README.md
├── code/
│   ├── main.py          # CLI entrypoint (run from repo root)
│   ├── requirements.txt
│   ├── agent.py         # Orchestrator
│   ├── models.py        # Pydantic models (Query, AgentResponse)
│   ├── ingestion.py     # Document loading and chunking
│   ├── indexer.py       # FAISS + BM25 index builder
│   ├── retriever.py     # Hybrid retrieval with RRF fusion
│   ├── classifier.py    # Request type and status classification
│   ├── synthesizer.py   # GPT-4o mini response generation
│   ├── rewriter.py      # Optional response / justification rewrite
│   └── ARCHITECTURE.md
├── data/
│   └── <company>/
│       └── <product_area>/  # Subfolder = product area
├── support_tickets/     # Input CSVs and output.csv
└── indexes/             # Auto-generated (gitignored; rebuild with --reindex)
```

---

## Running Tests

```bash
pytest tests/
```

With coverage:

```bash
pytest tests/ --cov=agent
```

---

## When to Re-index

Run `--reindex` again whenever you:

- Add new documents to `data/`
- Update existing documents
- Add a new company folder

```bash
python code/main.py --reindex
```

---

## Escalation Logic

| Condition                    | Status    |
|------------------------------|-----------|
| Social message (e.g. "thank you") | Replied  |
| Invalid/vague query (e.g. "hi")   | Replied  |
| Unknown company              | Escalated |
| No relevant docs found       | Escalated |
| Low retrieval confidence     | Escalated |
| Bug with low corpus coverage | Escalated |
| Relevant docs found          | Replied   |

---

## Dependencies

| Package                 | Purpose                          |
|-------------------------|----------------------------------|
| `openai`                | GPT-4o mini response generation  |
| `sentence-transformers` | Text embeddings for FAISS        |
| `faiss-cpu`             | Dense vector similarity search   |
| `rank-bm25`             | Sparse keyword search            |
| `pydantic`              | Input/output data validation     |
| `python-dotenv`         | Load API key from `.env`         |
| `numpy`                 | Embedding normalization          |
