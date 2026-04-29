# Self-RAG Intelligence Dashboard

A production-ready **Self-Reflective RAG** pipeline built with LangGraph, FAISS, and OpenAI — served through a Streamlit dashboard.

Unlike standard RAG, the pipeline iteratively verifies its own outputs for groundedness and usefulness, self-correcting before returning an answer.

---

## Architecture

```
START
 └── decide_retrieval
       ├── (no retrieval) ──► generate_direct ──► END
       └── (retrieval) ──► retrieve
                             └── is_relevant
                                   ├── (no docs) ──► no_answer_found ──► END
                                   └── (docs ok) ──► generate_from_relevant_docs
                                                       └── is_sup
                                                             ├── revise_answer ──┐
                                                             │   (loops back)    │
                                                             └── accept_answer ◄─┘
                                                                   └── is_use
                                                                         ├── END
                                                                         ├── rewrite_question ──► retrieve
                                                                         └── no_answer_found ──► END
```

| Stage | Description |
|-------|-------------|
| **Retrieval Decision** | Determines whether external docs are needed or the LLM can answer directly |
| **Relevance Filter** | LLM-scores each retrieved document; irrelevant docs are dropped before generation |
| **IsSUP** | Verifies every claim in the answer is grounded in the retrieved context; rewrites if not |
| **IsUSE** | Checks whether the grounded answer actually addresses the question |
| **Query Rewriting** | If the answer isn't useful, generates a new retrieval-optimized query and retries |

---

## Project Structure

```
.
├── backend.py          # Self-RAG pipeline (LangGraph + FAISS + OpenAI)
├── UI.py               # Streamlit dashboard
├── RAG-4.ipynb         # Development notebook
├── files/              # Source PDF documents (not committed)
├── faiss_index/        # Persisted FAISS index (auto-generated)
└── .env                # API keys (not committed)
```

---

## Setup

**1. Clone and install dependencies**

```bash
git clone https://github.com/your-username/self-rag-dashboard.git
cd self-rag-dashboard
pip install -r requirements.txt
```

**2. Configure environment variables**

```env
OPENAI_API_KEY=sk-...

# Optional overrides
LLM_MODEL=gpt-4o-mini
EMBEDDING_MODEL=text-embedding-3-large
FAISS_INDEX_PATH=faiss_index
PDF_COMPANY_POLICIES=files/company_policies.pdf
PDF_COMPANY_PROFILE=files/company_profile.pdf
PDF_PRODUCTS_PRICING=files/products_and_pricing.pdf
```

**3. Add your PDF documents** to the `files/` directory, or update the paths in `.env`.

---

## Usage

**Dashboard**
```bash
streamlit run UI.py
```

**CLI**
```bash
python backend.py "How much bonus does an extraordinary employee receive?"
```

**Programmatic**
```python
from backend import rag_pipeline

result = rag_pipeline("What is the refund policy?")
print(result["answer"])   # Final answer
print(result["issup"])    # fully_supported | partially_supported | no_support
print(result["sources"])  # Source PDF filenames
```

### Return Keys

| Key | Description |
|-----|-------------|
| `answer` | Final answer text |
| `sources` | Deduplicated source PDF filenames |
| `issup` | Groundedness rating |
| `evidence` | Supporting quotes from context |
| `isuse` | Usefulness rating |
| `retries` | IsSUP revision iterations |
| `rewrite_tries` | Query-rewrite iterations |
| `context` | Full context fed to the LLM |

---

## Configuration

| Variable | Default | Description |
|----------|---------|-------------|
| `LLM_MODEL` | `gpt-4o-mini` | OpenAI chat model |
| `EMBEDDING_MODEL` | `text-embedding-3-large` | OpenAI embedding model |
| `CHUNK_SIZE` | `600` | Characters per text chunk |
| `CHUNK_OVERLAP` | `150` | Overlap between chunks |
| `RETRIEVER_TOP_K` | `4` | Docs returned per query |
| `MAX_SUPPORT_RETRIES` | `10` | Max IsSUP revision loops |
| `MAX_REWRITE_TRIES` | `3` | Max query-rewrite attempts |

---

## License

MIT
