"""
backend.py
==========
Production-ready Self-RAG pipeline powered by LangGraph.

Architecture
------------
1. Imports & Configuration
2. Logging
3. Pydantic Models (structured LLM outputs)
4. Document Processing  (load → split)
5. Embedding & Vector Store  (create / load)
6. Retriever
7. LLM Initialization
8. Prompt Templates
9. Graph Node Functions
10. LangGraph Builder
11. Public API  →  rag_pipeline(query) -> dict

Usage
-----
    from backend import rag_pipeline

    result = rag_pipeline("How much bonus does an extraordinary employee receive?")
    print(result["answer"])
    print(result["sources"])
"""

# ===========================================================================
# 1. IMPORTS
# ===========================================================================

from __future__ import annotations

import logging
import os
import time
from functools import lru_cache
from pathlib import Path
from typing import List, Literal, Optional

from dotenv import load_dotenv
from langchain_community.document_loaders import PyPDFLoader
from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document
from langchain_core.prompts import ChatPromptTemplate
from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langgraph.graph import END, START, StateGraph
from pydantic import BaseModel, Field
from typing_extensions import TypedDict

load_dotenv()

# ===========================================================================
# 2. CONFIGURATION
# ===========================================================================

# ── Paths ───────────────────────────────────────────────────────────────────
# Update these to absolute paths or environment variables for deployment.
PDF_PATHS: List[str] = [
    os.getenv(
        "PDF_COMPANY_POLICIES",
        r"files/company_policies.pdf",
    ),
    os.getenv(
        "PDF_COMPANY_PROFILE",
        r"files/company_profile.pdf",
    ),
    os.getenv(
        "PDF_PRODUCTS_PRICING",
        r"files/products_and_pricing.pdf",
    ),
]

FAISS_INDEX_PATH: str = os.getenv("FAISS_INDEX_PATH", "faiss_index")

# ── Models ───────────────────────────────────────────────────────────────────
LLM_MODEL: str = os.getenv("LLM_MODEL", "gpt-4o-mini")
EMBEDDING_MODEL: str = os.getenv("EMBEDDING_MODEL", "text-embedding-3-large")

# ── Chunking ─────────────────────────────────────────────────────────────────
CHUNK_SIZE: int = int(os.getenv("CHUNK_SIZE", "600"))
CHUNK_OVERLAP: int = int(os.getenv("CHUNK_OVERLAP", "150"))

# ── Retriever ────────────────────────────────────────────────────────────────
RETRIEVER_TOP_K: int = int(os.getenv("RETRIEVER_TOP_K", "4"))

# ── Self-RAG loop limits ─────────────────────────────────────────────────────
MAX_SUPPORT_RETRIES: int = int(os.getenv("MAX_SUPPORT_RETRIES", "10"))
MAX_REWRITE_TRIES: int = int(os.getenv("MAX_REWRITE_TRIES", "3"))

# ── LangGraph ────────────────────────────────────────────────────────────────
RECURSION_LIMIT: int = int(os.getenv("RECURSION_LIMIT", "80"))

# ===========================================================================
# 3. LOGGING
# ===========================================================================

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-8s  %(name)s — %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger("self_rag")

# ===========================================================================
# 4. PYDANTIC MODELS  (structured LLM outputs)
# ===========================================================================


class RetrieveDecision(BaseModel):
    """Decides whether external document retrieval is needed."""

    should_retrieve: bool = Field(
        ...,
        description=(
            "True if external documents are needed to answer reliably, "
            "False otherwise."
        ),
    )


class RelevanceDecision(BaseModel):
    """Judges whether a single retrieved document is relevant to the question."""

    is_relevant: bool = Field(
        ...,
        description="True if the document helps answer the question, False otherwise.",
    )


class IsSUPDecision(BaseModel):
    """Verifies how well the generated answer is grounded in the context."""

    issup: Literal["fully_supported", "partially_supported", "no_support"]
    evidence: List[str] = Field(
        default_factory=list,
        description="Up to 3 short direct quotes from the context that support the answer.",
    )


class IsUSEDecision(BaseModel):
    """Rates whether the answer actually addresses the user's question."""

    isuse: Literal["useful", "not_useful"]
    reason: str = Field(..., description="One-line reason for the rating.")


class RewriteDecision(BaseModel):
    """Produces a retrieval-optimised query for the vector store."""

    retrieval_query: str = Field(
        ...,
        description="Rewritten query optimised for vector retrieval against internal company PDFs.",
    )


# ===========================================================================
# 5. GRAPH STATE
# ===========================================================================


class State(TypedDict):
    """Shared state dictionary passed between every LangGraph node."""

    # Core input
    question: str

    # Retrieval decision
    need_retrieval: Optional[bool]

    # Documents
    retrieved_docs: List[Document]
    relevant_docs: List[Document]
    context: str

    # Generation
    answer: str

    # Post-generation verification (IsSUP)
    issup: Literal["fully_supported", "partially_supported", "not_supported", ""]
    evidence: List[str]
    retries: int  # number of IsSUP revision loops

    # Usefulness check (IsUSE)
    isuse: Literal["useful", "not_useful", ""]
    use_reason: str

    # Query rewriting
    retrieval_query: str
    rewrite_tries: int


# ===========================================================================
# 6. DOCUMENT PROCESSING
# ===========================================================================


def load_documents(pdf_paths: Optional[List[str]] = None) -> List[Document]:
    """
    Load PDF documents from disk.

    Parameters
    ----------
    pdf_paths:
        List of file-system paths to PDF files.  Defaults to ``PDF_PATHS``
        defined in the configuration section.

    Returns
    -------
    List[Document]
        Flat list of LangChain Document objects (one per page).
    """
    paths = pdf_paths or PDF_PATHS
    docs: List[Document] = []

    for path in paths:
        p = Path(path)
        if not p.exists():
            logger.warning("PDF not found, skipping: %s", path)
            continue
        logger.info("Loading PDF: %s", path)
        try:
            docs.extend(PyPDFLoader(str(p)).load())
        except Exception as exc:
            logger.error("Failed to load %s — %s", path, exc)

    logger.info("Total pages loaded: %d", len(docs))
    return docs


def split_documents(
    docs: List[Document],
    chunk_size: int = CHUNK_SIZE,
    chunk_overlap: int = CHUNK_OVERLAP,
) -> List[Document]:
    """
    Split documents into overlapping text chunks.

    Parameters
    ----------
    docs:
        Raw documents returned by :func:`load_documents`.
    chunk_size:
        Maximum number of characters per chunk.
    chunk_overlap:
        Number of characters shared between adjacent chunks.

    Returns
    -------
    List[Document]
        Chunked documents ready for embedding.
    """
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
    )
    chunks = splitter.split_documents(docs)
    logger.info("Documents split into %d chunks", len(chunks))
    return chunks


# ===========================================================================
# 7. EMBEDDING & VECTOR STORE
# ===========================================================================


def get_embeddings(model: str = EMBEDDING_MODEL) -> OpenAIEmbeddings:
    """Return an OpenAI embeddings instance."""
    return OpenAIEmbeddings(model=model)


def create_vectorstore(
    chunks: List[Document],
    embeddings: Optional[OpenAIEmbeddings] = None,
    save_path: Optional[str] = FAISS_INDEX_PATH,
) -> FAISS:
    """
    Build a FAISS vector store from document chunks and optionally persist it.

    Parameters
    ----------
    chunks:
        Text chunks produced by :func:`split_documents`.
    embeddings:
        Embedding model.  Falls back to the default from config.
    save_path:
        If provided, the index is saved to this directory for later reuse.

    Returns
    -------
    FAISS
        Populated vector store ready for similarity search.
    """
    emb = embeddings or get_embeddings()
    logger.info("Building FAISS index from %d chunks …", len(chunks))
    t0 = time.perf_counter()
    store = FAISS.from_documents(chunks, emb)
    logger.info("Index built in %.2fs", time.perf_counter() - t0)

    if save_path:
        store.save_local(save_path)
        logger.info("FAISS index saved to '%s'", save_path)

    return store


def load_vectorstore(
    load_path: str = FAISS_INDEX_PATH,
    embeddings: Optional[OpenAIEmbeddings] = None,
) -> FAISS:
    """
    Load a previously saved FAISS index from disk.

    Parameters
    ----------
    load_path:
        Directory containing the serialised FAISS index.
    embeddings:
        Embedding model — must match the one used when the index was created.

    Returns
    -------
    FAISS
    """
    emb = embeddings or get_embeddings()
    logger.info("Loading FAISS index from '%s'", load_path)
    return FAISS.load_local(
        load_path,
        emb,
        allow_dangerous_deserialization=True,
    )


# ===========================================================================
# 8. RETRIEVER
# ===========================================================================


def get_retriever(
    vectorstore: FAISS,
    top_k: int = RETRIEVER_TOP_K,
):
    """
    Wrap a FAISS vector store as a LangChain retriever.

    Parameters
    ----------
    vectorstore:
        Populated FAISS index.
    top_k:
        Number of documents to return per query.

    Returns
    -------
    VectorStoreRetriever
    """
    return vectorstore.as_retriever(search_kwargs={"k": top_k})


# ===========================================================================
# 9. LLM INITIALIZATION  (singleton via lru_cache)
# ===========================================================================


@lru_cache(maxsize=1)
def get_llm(model: str = LLM_MODEL, temperature: float = 0.0) -> ChatOpenAI:
    """
    Return a cached ChatOpenAI instance.

    Using ``@lru_cache`` prevents repeated instantiation during a long-running
    server process (e.g., FastAPI / Streamlit).
    """
    logger.info("Initialising LLM: %s  (temperature=%s)", model, temperature)
    return ChatOpenAI(model=model, temperature=temperature)


# ===========================================================================
# 10. PROMPT TEMPLATES
# ===========================================================================

# ── 10a. Retrieval decision ──────────────────────────────────────────────────
DECIDE_RETRIEVAL_PROMPT = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            "You decide whether retrieval is needed.\n"
            "Return JSON that matches this schema:\n"
            "{{'should_retrieve': boolean}}\n\n"
            "Guidelines:\n"
            "- should_retrieve=True if answering requires specific facts, citations, "
            "or info likely not in the model.\n"
            "- should_retrieve=False for general explanations, definitions, or "
            "reasoning that doesn't need sources.\n"
            "- If unsure, choose True.",
        ),
        ("human", "Question: {question}"),
    ]
)

# ── 10b. Direct generation (no retrieval) ───────────────────────────────────
DIRECT_GENERATION_PROMPT = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            "Answer the question using only your general knowledge.\n"
            "Do NOT assume access to external documents.\n"
            "If you are unsure or the answer requires specific sources, say:\n"
            "'I don't know based on my general knowledge.'",
        ),
        ("human", "{question}"),
    ]
)

# ── 10c. Relevance judgement ─────────────────────────────────────────────────
IS_RELEVANT_PROMPT = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            "You are judging document relevance.\n"
            "Return JSON that matches this schema:\n"
            "{{'is_relevant': boolean}}\n\n"
            "A document is relevant if it contains information useful for "
            "answering the question.",
        ),
        ("human", "Question:\n{question}\n\nDocument:\n{document}"),
    ]
)

# ── 10d. RAG generation from relevant docs ───────────────────────────────────
RAG_GENERATION_PROMPT = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            "You are a business RAG assistant.\n"
            "Answer the user's question using ONLY the provided context.\n"
            "If the context does not contain enough information, say:\n"
            "'No relevant document found.'\n"
            "Do not use outside knowledge.\n",
        ),
        (
            "human",
            "Question:\n{question}\n\n"
            "Context:\n{context}\n",
        ),
    ]
)

# ── 10e. IsSUP (groundedness) verification ───────────────────────────────────
ISSUP_PROMPT = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            "You are verifying whether the ANSWER is supported by the CONTEXT.\n"
            "Return JSON with keys: issup, evidence.\n"
            "issup must be one of: fully_supported, partially_supported, no_support.\n\n"
            "How to decide issup:\n"
            "- fully_supported:\n"
            "  Every meaningful claim is explicitly supported by CONTEXT, and the ANSWER "
            "does NOT introduce any qualitative/interpretive words that are not present "
            "in CONTEXT.\n"
            "  (Examples of disallowed words unless present in CONTEXT: culture, "
            "generous, robust, designed to, supports professional development, "
            "best-in-class, employee-first, etc.)\n\n"
            "- partially_supported:\n"
            "  The core facts are supported, BUT the ANSWER includes ANY abstraction, "
            "interpretation, or qualitative phrasing not explicitly stated in CONTEXT.\n\n"
            "- no_support:\n"
            "  The key claims are not supported by CONTEXT.\n\n"
            "Rules:\n"
            "- Be strict: if you see ANY unsupported qualitative/interpretive phrasing, "
            "choose partially_supported.\n"
            "- Evidence: include up to 3 short direct quotes from CONTEXT that support "
            "the supported parts.\n"
            "- Do not use outside knowledge.",
        ),
        (
            "human",
            "Question:\n{question}\n\n"
            "Answer:\n{answer}\n\n"
            "Context:\n{context}\n",
        ),
    ]
)

# ── 10f. Answer revision (strict quote-only) ─────────────────────────────────
REVISE_PROMPT = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            "You are a STRICT reviser.\n\n"
            "FORMAT (quote-only answer):\n"
            "- <direct quote from the CONTEXT>\n"
            "- <direct quote from the CONTEXT>\n\n"
            "Rules:\n"
            "- Use ONLY the CONTEXT.\n"
            "- Do NOT add any new words besides bullet dashes and the quotes themselves.\n"
            "- Do NOT explain anything.\n"
            "- Do NOT say 'context', 'not mentioned', 'does not mention', "
            "'not provided', etc.\n",
        ),
        (
            "human",
            "Question:\n{question}\n\n"
            "Current Answer:\n{answer}\n\n"
            "CONTEXT:\n{context}",
        ),
    ]
)

# ── 10g. IsUSE (usefulness) evaluation ───────────────────────────────────────
ISUSE_PROMPT = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            "You are judging USEFULNESS of the ANSWER for the QUESTION.\n\n"
            "Goal:\n"
            "- Decide if the answer actually addresses what the user asked.\n\n"
            "Return JSON with keys: isuse, reason.\n"
            "isuse must be one of: useful, not_useful.\n\n"
            "Rules:\n"
            "- useful: The answer directly answers the question or provides the "
            "requested specific info.\n"
            "- not_useful: The answer is generic, off-topic, or only gives related "
            "background without answering.\n"
            "- Do NOT use outside knowledge.\n"
            "- Do NOT re-check grounding (IsSUP already did that). "
            "Only check: 'Did we answer the question?'\n"
            "- Keep reason to 1 short line.",
        ),
        ("human", "Question:\n{question}\n\nAnswer:\n{answer}"),
    ]
)

# ── 10h. Query rewriting for better retrieval ────────────────────────────────
REWRITE_PROMPT = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            "Rewrite the user's QUESTION into a query optimised for vector retrieval "
            "over INTERNAL company PDFs.\n\n"
            "Rules:\n"
            "- Keep it short (6–16 words).\n"
            "- Preserve key entities (e.g., NexaAI, plan names).\n"
            "- Add 2–5 high-signal keywords that likely appear in policy/pricing docs.\n"
            "- Remove filler words.\n"
            "- Do NOT answer the question.\n"
            "- Output JSON with key: retrieval_query\n\n"
            "Examples:\n"
            "Q: 'Do NexaAI plans include a free trial?'\n"
            "-> {{'retrieval_query': 'NexaAI free trial duration trial period plans'}}\n\n"
            "Q: 'What is NexaAI refund policy?'\n"
            "-> {{'retrieval_query': 'NexaAI refund policy cancellation refund timeline charges'}}",
        ),
        (
            "human",
            "QUESTION:\n{question}\n\n"
            "Previous retrieval query:\n{retrieval_query}\n\n"
            "Answer (if any):\n{answer}",
        ),
    ]
)


# ===========================================================================
# 11. GRAPH NODE FUNCTIONS
# ===========================================================================


def _build_nodes(retriever):
    """
    Build and return all LangGraph node callables bound to the given retriever.

    This factory pattern keeps each node pure (no global references) and makes
    the whole graph easily testable in isolation.

    Parameters
    ----------
    retriever:
        A LangChain retriever (e.g., from :func:`get_retriever`).

    Returns
    -------
    dict[str, callable]
        Mapping from node name → callable(State) -> dict.
    """
    llm = get_llm()

    # Pre-bind structured-output variants once — avoids re-binding per call.
    retrieve_decision_llm = llm.with_structured_output(RetrieveDecision)
    relevance_llm = llm.with_structured_output(RelevanceDecision)
    issup_llm = llm.with_structured_output(IsSUPDecision)
    isuse_llm = llm.with_structured_output(IsUSEDecision)
    rewrite_llm = llm.with_structured_output(RewriteDecision)

    # ── Node 1: Decide whether retrieval is needed ───────────────────────────
    def decide_retrieval(state: State) -> dict:
        """
        Classify the incoming question: does it need document retrieval?
        Sets ``need_retrieval`` in the state.
        """
        logger.debug("Node: decide_retrieval | question=%s", state["question"])
        decision: RetrieveDecision = retrieve_decision_llm.invoke(
            DECIDE_RETRIEVAL_PROMPT.format_messages(question=state["question"])
        )
        logger.info("Retrieval needed: %s", decision.should_retrieve)
        return {"need_retrieval": decision.should_retrieve}

    # ── Node 2: Generate directly (no retrieval) ─────────────────────────────
    def generate_direct(state: State) -> dict:
        """
        Answer purely from the LLM's parametric knowledge — no documents.
        """
        logger.debug("Node: generate_direct")
        out = llm.invoke(
            DIRECT_GENERATION_PROMPT.format_messages(question=state["question"])
        )
        return {"answer": out.content}

    # ── Node 3: Retrieve documents ───────────────────────────────────────────
    def retrieve(state: State) -> dict:
        """
        Query the vector store.  Uses the rewritten query if available,
        otherwise falls back to the original question.
        """
        query = state.get("retrieval_query") or state["question"]
        logger.debug("Node: retrieve | query=%s", query)
        docs = retriever.invoke(query)
        logger.info("Retrieved %d documents", len(docs))
        return {"retrieved_docs": docs}

    # ── Node 4: Filter to relevant documents ─────────────────────────────────
    def is_relevant(state: State) -> dict:
        """
        Score each retrieved document against the question and keep only
        the ones the LLM judges as relevant.
        """
        logger.debug("Node: is_relevant")
        relevant: List[Document] = []

        for doc in state.get("retrieved_docs", []):
            decision: RelevanceDecision = relevance_llm.invoke(
                IS_RELEVANT_PROMPT.format_messages(
                    question=state["question"],
                    document=doc.page_content,
                )
            )
            if decision.is_relevant:
                relevant.append(doc)

        logger.info(
            "Relevant docs: %d / %d",
            len(relevant),
            len(state.get("retrieved_docs", [])),
        )
        return {"relevant_docs": relevant}

    # ── Node 5: Generate from relevant documents ─────────────────────────────
    def generate_from_relevant_docs(state: State) -> dict:
        """
        Produce a grounded answer by stuffing relevant docs into the prompt.
        """
        logger.debug("Node: generate_from_relevant_docs")
        context = "\n\n---\n\n".join(
            d.page_content for d in state.get("relevant_docs", [])
        ).strip()

        if not context:
            return {"answer": "No relevant document found.", "context": ""}

        out = llm.invoke(
            RAG_GENERATION_PROMPT.format_messages(
                question=state["question"],
                context=context,
            )
        )
        return {"answer": out.content, "context": context}

    # ── Node 6: No-answer fallback ────────────────────────────────────────────
    def no_answer_found(state: State) -> dict:
        """Emit a friendly fallback when retrieval yields nothing usable."""
        logger.info("Node: no_answer_found — returning fallback message")
        return {"answer": "No relevant document found.", "context": ""}

    # ── Node 7: IsSUP — verify groundedness ──────────────────────────────────
    def is_sup(state: State) -> dict:
        """
        Verify that every claim in the answer is traceable to the context.
        Populates ``issup`` and ``evidence``.
        """
        logger.debug("Node: is_sup | retry=%d", state.get("retries", 0))
        decision: IsSUPDecision = issup_llm.invoke(
            ISSUP_PROMPT.format_messages(
                question=state["question"],
                answer=state.get("answer", ""),
                context=state.get("context", ""),
            )
        )
        logger.info("IsSUP result: %s", decision.issup)
        return {"issup": decision.issup, "evidence": decision.evidence}

    # ── Node 8: Accept the answer as-is ──────────────────────────────────────
    def accept_answer(state: State) -> dict:  # noqa: ARG001
        """Pass-through node — answer is fully supported, no change needed."""
        logger.debug("Node: accept_answer")
        return {}

    # ── Node 9: Revise the answer to remove unsupported claims ───────────────
    def revise_answer(state: State) -> dict:
        """
        Rewrite the answer using only direct quotes from the context.
        Increments the retry counter so the loop terminates after
        ``MAX_SUPPORT_RETRIES`` iterations.
        """
        retries = state.get("retries", 0)
        logger.debug("Node: revise_answer | retry=%d", retries)
        out = llm.invoke(
            REVISE_PROMPT.format_messages(
                question=state["question"],
                answer=state.get("answer", ""),
                context=state.get("context", ""),
            )
        )
        return {"answer": out.content, "retries": retries + 1}

    # ── Node 10: IsUSE — check answer usefulness ──────────────────────────────
    def is_use(state: State) -> dict:
        """
        Decide whether the (now-grounded) answer actually satisfies the
        user's information need.
        """
        logger.debug("Node: is_use")
        decision: IsUSEDecision = isuse_llm.invoke(
            ISUSE_PROMPT.format_messages(
                question=state["question"],
                answer=state.get("answer", ""),
            )
        )
        logger.info("IsUSE result: %s — %s", decision.isuse, decision.reason)
        return {"isuse": decision.isuse, "use_reason": decision.reason}

    # ── Node 11: Rewrite the question for a better retrieval query ────────────
    def rewrite_question(state: State) -> dict:
        """
        Generate a new retrieval query optimised for the vector store.
        Resets retrieved/relevant docs so the next retrieve pass is clean.
        Increments ``rewrite_tries``.
        """
        tries = state.get("rewrite_tries", 0)
        logger.debug("Node: rewrite_question | try=%d", tries)
        decision: RewriteDecision = rewrite_llm.invoke(
            REWRITE_PROMPT.format_messages(
                question=state["question"],
                retrieval_query=state.get("retrieval_query", ""),
                answer=state.get("answer", ""),
            )
        )
        logger.info("Rewritten retrieval query: %s", decision.retrieval_query)
        return {
            "retrieval_query": decision.retrieval_query,
            "rewrite_tries": tries + 1,
            # Reset docs so the next retrieve pass is independent.
            "retrieved_docs": [],
            "relevant_docs": [],
            "context": "",
        }

    return {
        "decide_retrieval": decide_retrieval,
        "generate_direct": generate_direct,
        "retrieve": retrieve,
        "is_relevant": is_relevant,
        "generate_from_relevant_docs": generate_from_relevant_docs,
        "no_answer_found": no_answer_found,
        "is_sup": is_sup,
        "accept_answer": accept_answer,
        "revise_answer": revise_answer,
        "is_use": is_use,
        "rewrite_question": rewrite_question,
    }


# ===========================================================================
# 12. ROUTING / CONDITIONAL EDGE FUNCTIONS
# ===========================================================================


def route_after_decide(
    state: State,
) -> Literal["generate_direct", "retrieve"]:
    """Route to retrieval or direct generation based on the decide node."""
    return "retrieve" if state["need_retrieval"] else "generate_direct"


def route_after_relevance(
    state: State,
) -> Literal["generate_from_relevant_docs", "no_answer_found"]:
    """Route to generation if relevant docs exist, otherwise bail out."""
    if state.get("relevant_docs"):
        return "generate_from_relevant_docs"
    return "no_answer_found"


def route_after_issup(
    state: State,
    max_retries: int = MAX_SUPPORT_RETRIES,
) -> Literal["accept_answer", "revise_answer"]:
    """
    Accept the answer if fully supported OR if the retry budget is exhausted.
    Otherwise, trigger a revision pass.
    """
    if state.get("issup") == "fully_supported":
        return "accept_answer"
    if state.get("retries", 0) >= max_retries:
        logger.warning("IsSUP retry limit reached — accepting answer as-is.")
        return "accept_answer"
    return "revise_answer"


def route_after_isuse(
    state: State,
    max_rewrites: int = MAX_REWRITE_TRIES,
) -> Literal["END", "rewrite_question", "no_answer_found"]:
    """
    If the answer is useful, finish.
    If not and budget remains, rewrite the query.
    If the budget is exhausted, return the no-answer fallback.
    """
    if state.get("isuse") == "useful":
        return "END"
    if state.get("rewrite_tries", 0) >= max_rewrites:
        logger.warning("Rewrite retry limit reached — returning no_answer_found.")
        return "no_answer_found"
    return "rewrite_question"


# ===========================================================================
# 13. LANGGRAPH BUILDER
# ===========================================================================


def build_graph(retriever):
    """
    Assemble the full Self-RAG LangGraph and return a compiled app.

    Graph topology
    ~~~~~~~~~~~~~~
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

    Parameters
    ----------
    retriever:
        Initialised LangChain retriever.

    Returns
    -------
    CompiledStateGraph
    """
    nodes = _build_nodes(retriever)

    g = StateGraph(State)

    # ── Register nodes ────────────────────────────────────────────────────────
    for name, fn in nodes.items():
        g.add_node(name, fn)

    # ── Static edges ──────────────────────────────────────────────────────────
    g.add_edge(START, "decide_retrieval")
    g.add_edge("generate_direct", END)
    g.add_edge("retrieve", "is_relevant")
    g.add_edge("no_answer_found", END)
    g.add_edge("generate_from_relevant_docs", "is_sup")
    g.add_edge("revise_answer", "is_sup")   # IsSUP revision loop
    g.add_edge("rewrite_question", "retrieve")  # IsUSE rewrite loop

    # ── Conditional edges ─────────────────────────────────────────────────────
    g.add_conditional_edges(
        "decide_retrieval",
        route_after_decide,
        {"generate_direct": "generate_direct", "retrieve": "retrieve"},
    )
    g.add_conditional_edges(
        "is_relevant",
        route_after_relevance,
        {
            "generate_from_relevant_docs": "generate_from_relevant_docs",
            "no_answer_found": "no_answer_found",
        },
    )
    g.add_conditional_edges(
        "is_sup",
        route_after_issup,
        {"accept_answer": "accept_answer", "revise_answer": "revise_answer"},
    )
    g.add_conditional_edges(
        "accept_answer",
        lambda _: "is_use",
        {"is_use": "is_use"},
    )
    g.add_conditional_edges(
        "is_use",
        route_after_isuse,
        {
            "END": END,
            "rewrite_question": "rewrite_question",
            "no_answer_found": "no_answer_found",
        },
    )

    logger.info("LangGraph compiled successfully.")
    return g.compile()


# ===========================================================================
# 14. PIPELINE INITIALISATION  (lazy singleton)
# ===========================================================================

_app = None  # compiled LangGraph — initialised on first call


def _get_app(
    pdf_paths: Optional[List[str]] = None,
    faiss_path: Optional[str] = None,
    force_rebuild: bool = False,
):
    """
    Lazy-initialise and cache the compiled LangGraph application.

    On the first call the function:
        1. Tries to load an existing FAISS index from ``faiss_path``.
        2. Falls back to building a new index from ``pdf_paths``.
        3. Compiles the LangGraph.

    Subsequent calls return the cached app without touching disk or the
    OpenAI Embedding API.

    Parameters
    ----------
    pdf_paths:
        Override the global PDF_PATHS for this session.
    faiss_path:
        Override the global FAISS_INDEX_PATH.
    force_rebuild:
        If True, always rebuild the index from raw PDFs even when a saved
        index exists on disk.

    Returns
    -------
    CompiledStateGraph
    """
    global _app
    if _app is not None and not force_rebuild:
        return _app

    fpath = faiss_path or FAISS_INDEX_PATH
    embeddings = get_embeddings()

    # Try loading a pre-built index first (faster startup).
    if not force_rebuild and Path(fpath).exists():
        try:
            store = load_vectorstore(fpath, embeddings)
        except Exception as exc:
            logger.warning("Could not load FAISS index (%s) — rebuilding.", exc)
            store = None
    else:
        store = None

    # Build from raw PDFs if no saved index was loaded.
    if store is None:
        docs = load_documents(pdf_paths)
        chunks = split_documents(docs)
        store = create_vectorstore(chunks, embeddings, save_path=fpath)

    retriever = get_retriever(store)
    _app = build_graph(retriever)
    return _app


# ===========================================================================
# 15. PUBLIC API
# ===========================================================================


def rag_pipeline(
    query: str,
    pdf_paths: Optional[List[str]] = None,
    faiss_path: Optional[str] = None,
    force_rebuild: bool = False,
) -> dict:
    """
    Execute the full Self-RAG pipeline for a given user question.

    This is the **single entry-point** meant to be called from a UI layer
    (Streamlit, FastAPI, CLI, …).

    Parameters
    ----------
    query:
        The natural-language question to answer.
    pdf_paths:
        Override the configured PDF source files.
    faiss_path:
        Override the configured FAISS index path.
    force_rebuild:
        Set to True to force a full index rebuild from raw PDFs.

    Returns
    -------
    dict with keys:
        answer (str)            — Final answer text.
        retrieved_docs (list)   — All documents returned from the vector store.
        relevant_docs (list)    — Subset judged relevant by the LLM.
        sources (list[str])     — Deduplicated list of source PDF file names.
        issup (str)             — Groundedness label: fully_supported | partially_supported | no_support.
        evidence (list[str])    — Supporting quotes from the context.
        isuse (str)             — Usefulness label: useful | not_useful.
        use_reason (str)        — One-line reason for the usefulness rating.
        rewrite_tries (int)     — Number of query-rewrite iterations.
        retries (int)           — Number of IsSUP revision iterations.
        context (str)           — Concatenated relevant document text fed to the LLM.

    Raises
    ------
    ValueError
        If ``query`` is an empty string.
    RuntimeError
        If the LangGraph execution fails unexpectedly.
    """
    if not query or not query.strip():
        raise ValueError("query must be a non-empty string.")

    app = _get_app(
        pdf_paths=pdf_paths,
        faiss_path=faiss_path,
        force_rebuild=force_rebuild,
    )

    # Build a clean initial state with all required keys.
    initial_state: State = {
        "question": query.strip(),
        "need_retrieval": None,
        "retrieved_docs": [],
        "relevant_docs": [],
        "context": "",
        "answer": "",
        "issup": "",
        "evidence": [],
        "retries": 0,
        "isuse": "not_useful",
        "use_reason": "",
        "retrieval_query": "",
        "rewrite_tries": 0,
    }

    logger.info("Running RAG pipeline for: '%s'", query)
    t0 = time.perf_counter()

    try:
        result = app.invoke(
            initial_state,
            config={"recursion_limit": RECURSION_LIMIT},
        )
    except Exception as exc:
        logger.exception("LangGraph execution error: %s", exc)
        raise RuntimeError(f"Pipeline execution failed: {exc}") from exc

    elapsed = time.perf_counter() - t0
    logger.info("Pipeline completed in %.2fs", elapsed)

    # Derive a clean list of unique source file names.
    sources: List[str] = list(
        {
            (d.metadata or {}).get("source", "unknown")
            for d in (result.get("relevant_docs") or [])
        }
    )

    return {
        "answer": result.get("answer", ""),
        "retrieved_docs": result.get("retrieved_docs") or [],
        "relevant_docs": result.get("relevant_docs") or [],
        "sources": sources,
        "issup": result.get("issup", ""),
        "evidence": result.get("evidence") or [],
        "isuse": result.get("isuse", ""),
        "use_reason": result.get("use_reason", ""),
        "rewrite_tries": result.get("rewrite_tries", 0),
        "retries": result.get("retries", 0),
        "context": result.get("context", ""),
    }


# ===========================================================================
# 16. OPTIONAL CLI ENTRY-POINT  (python backend.py "your question here")
# ===========================================================================

if __name__ == "__main__":
    import sys

    question = " ".join(sys.argv[1:]) if len(sys.argv) > 1 else (
        "How much bonus does an extraordinary employee receive?"
    )

    output = rag_pipeline(question)

    print("\n" + "=" * 60)
    print("QUESTION :", question)
    print("=" * 60)
    print("ANSWER   :", output["answer"])
    print("-" * 60)
    print("SOURCES  :", output["sources"])
    print("IsSUP    :", output["issup"])
    print("IsUSE    :", output["isuse"], "—", output["use_reason"])
    print("Retries  : IsSUP=%d  Rewrite=%d" % (output["retries"], output["rewrite_tries"]))
    print("=" * 60 + "\n")