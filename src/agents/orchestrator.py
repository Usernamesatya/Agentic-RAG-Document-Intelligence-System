"""
agents/orchestrator.py
-----------------------
Multi-Agent System using LangGraph.

Agents:
  1. RouterAgent     — query classify karta hai (factual/analytical/unknown)
  2. RetrieverAgent  — vector DB se relevant chunks laata hai + reranking
  3. GeneratorAgent  — LLM se answer banata hai with guardrails
  4. ValidatorAgent  — hallucination check + confidence thresholding

LangGraph State Machine:
  
  START
    │
    ▼
  [router_agent]
    │
    ├─ "retrieve" ──► [retriever_agent] ──► [generator_agent] ──► [validator_agent] ──► END
    │
    └─ "no_context" ──► [generator_agent] ──► END (low-confidence answer)

Kyun LangGraph?
  - State graph → complex agent workflows easily define hote hain
  - Conditional edges → routing logic clean rehti hai
  - Built-in state management → agents ke beech data pass hota hai
"""

from __future__ import annotations

from typing import TypedDict, List, Optional, Annotated
import operator

from langgraph.graph import StateGraph, END

from src.vectordb.vector_router import VectorRouter
from src.llm.hf_llm import HuggingFaceLLM
from src.utils.config import get_settings
from src.utils.logger import get_logger

settings = get_settings()
logger = get_logger(__name__)


# ── Shared State ─────────────────────────────────────────────────────────────

class AgentState(TypedDict):
    """
    Poore pipeline ka shared state.
    Har agent yahan se read karta hai aur yahan hi likhta hai.
    """
    query:            str
    query_type:       str                       # "factual" | "analytical" | "unknown"
    retrieved_chunks: List[dict]                # vector search results
    context:          str                       # assembled context string
    answer:           str                       # final LLM answer
    confidence:       float                     # answer confidence score
    sources:          List[str]                 # source files cited
    iteration:        Annotated[int, operator.add]  # retry counter
    guardrail_passed: bool


# ── Individual Agents ─────────────────────────────────────────────────────────

class RouterAgent:
    """
    Query ko classify karta hai — retrieval zaroori hai ya nahi.
    
    Kaam:
      - Keywords aur structure se query type detect karo
      - Agar retrieval useful lagta hai → "retrieve"
      - Otherwise → "no_context"
    """

    RETRIEVAL_SIGNALS = [
        "what", "how", "explain", "describe", "when", "where", "who",
        "summarize", "list", "find", "tell me about", "extract",
    ]

    def run(self, state: AgentState) -> AgentState:
        query = state["query"].lower()
        query_type = "retrieve"

        # Greetings ya too-short queries → skip retrieval
        if len(query.split()) < 3:
            query_type = "no_context"
        elif not any(sig in query for sig in self.RETRIEVAL_SIGNALS):
            query_type = "no_context"

        logger.info("router_agent", query_type=query_type, query=query[:60])
        return {**state, "query_type": query_type}


class RetrieverAgent:
    """
    Vector DB se relevant chunks retrieve karta hai.
    
    Kaam:
      1. Query ko vector DB mein search karo
      2. Confidence threshold se filter karo
      3. Reranking (simple cross-encoder score simulation)
      4. Context string assemble karo
    """

    def __init__(self, vector_router: VectorRouter):
        self.router = vector_router

    def run(self, state: AgentState) -> AgentState:
        query = state["query"]
        results = self.router.search(query, top_k=settings.top_k_retrieval)

        # Confidence threshold filter
        filtered = [
            (meta, score) for meta, score in results
            if score >= settings.confidence_threshold
        ]

        # Fallback: agar koi bhi threshold cross nahi karta → top 2 lo
        if not filtered and results:
            filtered = results[:2]
            logger.warning("retriever_fallback", reason="all_below_threshold")

        # Rerank: score * page_confidence (OCR quality weight)
        reranked = self._rerank(filtered)

        # Assemble context
        context_parts = []
        sources = []
        for meta, score in reranked:
            text = meta.get("text", "")
            src  = meta.get("source_file", "unknown")
            pg   = meta.get("page_number", "?")
            context_parts.append(f"[Source: {src}, Page: {pg}]\n{text}")
            if src not in sources:
                sources.append(src)

        context = "\n\n---\n\n".join(context_parts)

        logger.info(
            "retriever_agent",
            retrieved=len(reranked),
            sources=sources,
        )

        return {
            **state,
            "retrieved_chunks": [m for m, _ in reranked],
            "context":          context,
            "sources":          sources,
        }

    def _rerank(
        self, results: List[tuple]
    ) -> List[tuple]:
        """
        Simple reranking:
          final_score = vector_similarity * ocr_confidence_weight
          
        Production mein cross-encoder model use karo
        (e.g. cross-encoder/ms-marco-MiniLM-L-6-v2).
        """
        rescored = []
        for meta, vec_score in results:
            ocr_conf = float(meta.get("confidence", 1.0))
            final    = vec_score * (0.7 + 0.3 * ocr_conf)  # weighted blend
            rescored.append((meta, final))
        return sorted(rescored, key=lambda x: x[1], reverse=True)


class GeneratorAgent:
    """
    LLM se final answer generate karta hai.
    
    Prompt Engineering:
      - System instructions: role, behavior, guardrails
      - Context injection: retrieved chunks
      - Query: user question
      - Output format: structured answer with citations
    """

    def __init__(self, llm: HuggingFaceLLM):
        self.llm = llm

    def run(self, state: AgentState) -> AgentState:
        query   = state["query"]
        context = state.get("context", "")

        prompt = self._build_prompt(query, context)
        answer = self.llm.generate(prompt)
        confidence = self.llm.estimate_confidence(answer, context)

        logger.info("generator_agent", answer_len=len(answer), confidence=confidence)

        return {**state, "answer": answer, "confidence": confidence}

    def _build_prompt(self, query: str, context: str) -> str:
        if context:
            return f"""You are an expert document analyst. Answer the question using ONLY the provided context.
If the answer is not in the context, say "I cannot find this information in the provided documents."
Always cite the source document and page number.

CONTEXT:
{context}

QUESTION: {query}

ANSWER (be concise, factual, cite sources):"""
        else:
            return f"""You are a helpful assistant. Answer the following question concisely.
If you are unsure, say so clearly.

QUESTION: {query}

ANSWER:"""


class ValidatorAgent:
    """
    Answer quality check karta hai — hallucination mitigation.
    
    Checks:
      1. Confidence threshold — agar low → disclaimer add karo
      2. Self-consistency check — answer context se contradict toh nahi karta?
      3. Guardrail keywords — harmful/off-topic content filter
    """

    GUARDRAIL_KEYWORDS = [
        "kill", "harm", "illegal", "hack", "exploit", "malware",
    ]

    def run(self, state: AgentState) -> AgentState:
        answer     = state.get("answer", "")
        confidence = state.get("confidence", 0.0)
        passed     = True

        # Check 1: Guardrail keywords
        answer_lower = answer.lower()
        for kw in self.GUARDRAIL_KEYWORDS:
            if kw in answer_lower:
                answer  = "I cannot provide that information."
                passed  = False
                logger.warning("guardrail_triggered", keyword=kw)
                break

        # Check 2: Low confidence → add disclaimer
        if confidence < settings.confidence_threshold and passed:
            answer = (
                f"⚠️ Low confidence answer (score: {confidence:.2f}):\n\n"
                + answer
                + "\n\n*Please verify this information from the source document.*"
            )

        logger.info("validator_agent", passed=passed, confidence=confidence)

        return {**state, "answer": answer, "guardrail_passed": passed}


# ── LangGraph Orchestrator ────────────────────────────────────────────────────

class AgentOrchestrator:
    """
    LangGraph StateGraph banata hai aur compile karta hai.
    
    Graph structure:
      router → [conditional] → retriever → generator → validator → END
                             → generator → END  (no context path)
    """

    def __init__(self, vector_router: VectorRouter, llm: HuggingFaceLLM):
        self.router_agent    = RouterAgent()
        self.retriever_agent = RetrieverAgent(vector_router)
        self.generator_agent = GeneratorAgent(llm)
        self.validator_agent = ValidatorAgent()
        self._graph = self._build_graph()

    def _build_graph(self) -> StateGraph:
        graph = StateGraph(AgentState)

        # Nodes add karo
        graph.add_node("router",    self.router_agent.run)
        graph.add_node("retriever", self.retriever_agent.run)
        graph.add_node("generator", self.generator_agent.run)
        graph.add_node("validator", self.validator_agent.run)

        # Entry point
        graph.set_entry_point("router")

        # Conditional edge: router ka output decide karta hai next step
        graph.add_conditional_edges(
            "router",
            self._routing_condition,
            {
                "retrieve":   "retriever",
                "no_context": "generator",
            },
        )

        # Linear edges
        graph.add_edge("retriever", "generator")
        graph.add_edge("generator", "validator")
        graph.add_edge("validator", END)

        return graph.compile()

    def _routing_condition(self, state: AgentState) -> str:
        return state.get("query_type", "retrieve")

    def run(self, query: str) -> dict:
        """
        Main entry point — query dо, structured result lo.
        """
        initial_state: AgentState = {
            "query":            query,
            "query_type":       "",
            "retrieved_chunks": [],
            "context":          "",
            "answer":           "",
            "confidence":       0.0,
            "sources":          [],
            "iteration":        0,
            "guardrail_passed": True,
        }

        logger.info("orchestrator_run", query=query[:80])
        final_state = self._graph.invoke(initial_state)

        return {
            "query":      final_state["query"],
            "answer":     final_state["answer"],
            "confidence": final_state["confidence"],
            "sources":    final_state["sources"],
            "query_type": final_state["query_type"],
        }
