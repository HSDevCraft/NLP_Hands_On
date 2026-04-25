# Module 13 — RAG & Agentic Systems

> **Level:** Senior / Staff / Architect  
> **Interview Weight:** ⭐⭐⭐⭐⭐ (The hottest production AI topic in 2024-2026)

---

## Why RAG and Agents Are Architect-Critical

Pure LLMs hallucinate, have stale knowledge, and can't act on the world. RAG and Agents solve this. Understanding them at depth — their failure modes, advanced variants, and scalable designs — is what separates architects from developers.

```
Common architect questions:
• "Your RAG system returns irrelevant chunks. Debug and fix."
• "Design a multi-agent system for autonomous code review."
• "Compare Self-RAG vs CRAG. When do you use each?"
• "How do you prevent prompt injection in agentic systems?"
```

---

## 1. RAG — Deep Architecture

### The Basic RAG Pipeline (and Why It Fails)

```
Naive RAG:
  Query → Embed → Vector Search → Top-K chunks → LLM → Answer

Failure modes:
  1. Retrieval fails: Query embedding ≠ answer embedding
     "What year was Einstein born?" vs chunk about "Einstein's 1905 papers"
  
  2. Chunk quality: Relevant info split across chunk boundaries
  
  3. Context window overflow: Too many chunks, LLM ignores middle
  
  4. Faithfulness: LLM ignores retrieved context, hallucinates anyway
  
  5. Recency: Vector index stale, outdated documents retrieved
```

### Advanced RAG: The Full Architecture

```
┌──────────────────────────────────────────────────────────────────────┐
│                    PRODUCTION RAG SYSTEM                              │
│                                                                       │
│  ┌─────────────┐    ┌──────────────────┐    ┌──────────────────────┐│
│  │  INGESTION  │    │   RETRIEVAL      │    │    GENERATION        ││
│  │             │    │                  │    │                      ││
│  │ Document    │    │ Query Analysis   │    │ Context Assembly     ││
│  │ Loading     │    │   ↓              │    │   ↓                  ││
│  │   ↓         │    │ Query Rewriting  │    │ Citation Tracking    ││
│  │ Chunking    │    │   ↓              │    │   ↓                  ││
│  │ (Semantic)  │    │ Multi-Query Gen  │    │ Faithfulness Check   ││
│  │   ↓         │    │   ↓              │    │   ↓                  ││
│  │ Embedding   │    │ Hybrid Search    │    │ LLM Generation       ││
│  │   ↓         │    │ (Dense+Sparse)   │    │   ↓                  ││
│  │ Indexing    │    │   ↓              │    │ Self-Reflection       ││
│  │ (Vector+BM25)│   │ Cross-Encoder    │    │   ↓                  ││
│  │   ↓         │    │ Re-ranking       │    │ Answer               ││
│  │ Metadata    │    │   ↓              │    │ + Sources            ││
│  │ Extraction  │    │ Top-K Chunks     │    │                      ││
│  └─────────────┘    └──────────────────┘    └──────────────────────┘│
└──────────────────────────────────────────────────────────────────────┘
```

### Implementation — Production RAG Pipeline

```python
import asyncio
from typing import List, Dict, Optional, Tuple, Any
from dataclasses import dataclass, field
from abc import ABC, abstractmethod
import numpy as np
import torch


@dataclass
class Document:
    """Atomic unit in the RAG system."""
    id: str
    content: str
    metadata: Dict[str, Any] = field(default_factory=dict)
    embedding: Optional[np.ndarray] = None
    chunk_index: int = 0
    source: str = ""


@dataclass
class RetrievalResult:
    document: Document
    score: float
    retrieval_method: str = "dense"


# ── 1. Advanced Chunking ──────────────────────────────────────
class SemanticChunker:
    """
    Semantic chunking: split on meaning, not arbitrary token counts.
    
    Problem with fixed-size chunking:
    "The CEO is John. He graduated from MIT."
    → Chunk 1: "The CEO is John."  Chunk 2: "He graduated from MIT."
    
    Chunk 2 is meaningless without Chunk 1's context!
    
    Solution: Split where semantic similarity DROPS between sentences.
    """
    
    def __init__(self, embedding_model,
                 breakpoint_threshold: float = 0.3,
                 max_chunk_size: int = 512,
                 overlap_sentences: int = 1):
        self.model = embedding_model
        self.threshold = breakpoint_threshold
        self.max_chunk_size = max_chunk_size
        self.overlap = overlap_sentences
    
    def split_into_sentences(self, text: str) -> List[str]:
        import re
        sentences = re.split(r'(?<=[.!?])\s+', text.strip())
        return [s.strip() for s in sentences if s.strip()]
    
    def chunk(self, text: str, doc_id: str = "") -> List[Document]:
        """Split document at semantic breakpoints."""
        sentences = self.split_into_sentences(text)
        
        if len(sentences) <= 1:
            return [Document(id=f"{doc_id}_0", content=text, chunk_index=0)]
        
        # Embed all sentences
        embeddings = self.model.encode(sentences, normalize_embeddings=True)
        
        # Compute cosine similarity between consecutive sentences
        similarities = [
            float(np.dot(embeddings[i], embeddings[i+1]))
            for i in range(len(embeddings) - 1)
        ]
        
        # Find breakpoints where similarity drops below threshold
        breakpoints = [
            i + 1 for i, sim in enumerate(similarities)
            if sim < self.threshold
        ]
        
        # Build chunks
        chunks = []
        prev_break = 0
        
        for bp in breakpoints + [len(sentences)]:
            chunk_sentences = sentences[max(0, prev_break - self.overlap):bp]
            chunk_text = " ".join(chunk_sentences)
            
            if len(chunk_text.split()) > self.max_chunk_size:
                # Further split large chunks
                sub_chunks = self._split_large_chunk(chunk_text, doc_id, len(chunks))
                chunks.extend(sub_chunks)
            else:
                chunks.append(Document(
                    id=f"{doc_id}_{len(chunks)}",
                    content=chunk_text,
                    chunk_index=len(chunks),
                    source=doc_id
                ))
            prev_break = bp
        
        return chunks
    
    def _split_large_chunk(self, text: str, doc_id: str, 
                            start_idx: int) -> List[Document]:
        """Recursively split oversized chunks."""
        words = text.split()
        mid = len(words) // 2
        
        return [
            Document(id=f"{doc_id}_{start_idx}", 
                    content=" ".join(words[:mid]), chunk_index=start_idx),
            Document(id=f"{doc_id}_{start_idx+1}", 
                    content=" ".join(words[mid:]), chunk_index=start_idx+1)
        ]


# ── 2. Hybrid Search ─────────────────────────────────────────
class HybridRetriever:
    """
    Hybrid search: dense (semantic) + sparse (BM25 keyword).
    Combined with Reciprocal Rank Fusion (RRF).
    
    Why hybrid?
    - Dense: "What medications treat hypertension?" 
      → Finds semantically related chunks even with different words
    - Sparse: "metoprolol dosage 25mg"
      → Finds exact drug name that dense might miss
    
    RRF formula: score(d) = Σ 1 / (k + rank_in_system_i)
    k=60 is standard (smooths rank differences)
    """
    
    def __init__(self, embedding_model, 
                 vector_store,   # e.g., Pinecone/Weaviate/Chroma
                 bm25_index,     # e.g., Elasticsearch/Whoosh
                 k_rrf: int = 60,
                 dense_weight: float = 0.7,
                 sparse_weight: float = 0.3):
        self.encoder = embedding_model
        self.vector_store = vector_store
        self.bm25 = bm25_index
        self.k = k_rrf
        self.dense_w = dense_weight
        self.sparse_w = sparse_weight
    
    def dense_search(self, query: str, top_k: int = 20) -> List[Tuple[str, float]]:
        """ANN vector search."""
        query_emb = self.encoder.encode([query], normalize_embeddings=True)[0]
        results = self.vector_store.search(query_emb, top_k=top_k)
        return [(r.id, r.score) for r in results]
    
    def sparse_search(self, query: str, top_k: int = 20) -> List[Tuple[str, float]]:
        """BM25 keyword search."""
        results = self.bm25.search(query, top_k=top_k)
        return [(r.id, r.score) for r in results]
    
    def reciprocal_rank_fusion(self, 
                                dense_results: List[Tuple[str, float]],
                                sparse_results: List[Tuple[str, float]]) -> List[Tuple[str, float]]:
        """
        RRF: Combine rankings without needing score normalization.
        More robust than weighted score combination.
        """
        doc_scores: Dict[str, float] = {}
        
        # Dense ranking contribution
        for rank, (doc_id, _) in enumerate(dense_results, 1):
            doc_scores[doc_id] = doc_scores.get(doc_id, 0) + \
                                  self.dense_w / (self.k + rank)
        
        # Sparse ranking contribution
        for rank, (doc_id, _) in enumerate(sparse_results, 1):
            doc_scores[doc_id] = doc_scores.get(doc_id, 0) + \
                                  self.sparse_w / (self.k + rank)
        
        # Sort by combined RRF score
        return sorted(doc_scores.items(), key=lambda x: -x[1])
    
    def search(self, query: str, top_k: int = 10) -> List[RetrievalResult]:
        """Full hybrid search pipeline."""
        # Run both searches in parallel
        dense = self.dense_search(query, top_k=top_k * 2)
        sparse = self.sparse_search(query, top_k=top_k * 2)
        
        # Fuse rankings
        fused = self.reciprocal_rank_fusion(dense, sparse)
        
        # Return top-k with scores
        results = []
        for doc_id, score in fused[:top_k]:
            doc = self.vector_store.get(doc_id)
            results.append(RetrievalResult(
                document=doc, score=score, retrieval_method="hybrid_rrf"
            ))
        return results


# ── 3. Cross-Encoder Re-ranking ───────────────────────────────
class CrossEncoderReranker:
    """
    Two-stage retrieval:
    Stage 1: Bi-encoder (fast ANN) → top-100 candidates
    Stage 2: Cross-encoder (slow but accurate) → top-10 final
    
    Bi-encoder: Embed query and doc SEPARATELY → dot product
    Cross-encoder: Process (query, doc) JOINTLY → richer interaction
    
    Cross-encoder is 100× slower but far more accurate.
    Use it only for the final re-ranking step.
    """
    
    def __init__(self, model_name: str = "cross-encoder/ms-marco-MiniLM-L-12-v2"):
        from sentence_transformers import CrossEncoder
        self.model = CrossEncoder(model_name, max_length=512)
    
    def rerank(self, query: str, 
               candidates: List[RetrievalResult],
               top_k: int = 5) -> List[RetrievalResult]:
        """Score all candidates jointly with query and re-rank."""
        if not candidates:
            return []
        
        # Create (query, passage) pairs
        pairs = [(query, r.document.content) for r in candidates]
        
        # Score all pairs in one batch (cross-attention between Q and each doc)
        scores = self.model.predict(pairs, batch_size=32)
        
        # Re-rank
        ranked = sorted(
            zip(candidates, scores), 
            key=lambda x: -x[1]
        )
        
        reranked = []
        for result, score in ranked[:top_k]:
            result.score = float(score)
            result.retrieval_method = "cross_encoder_reranked"
            reranked.append(result)
        
        return reranked


# ── 4. Query Transformation ───────────────────────────────────
class QueryTransformer:
    """
    Advanced query transformation strategies.
    
    Problem: User queries are often ambiguous, too short, or poorly phrased.
    Solution: Transform the query before retrieval.
    
    Strategies:
    1. HyDE: Generate hypothetical answer, embed that
    2. Multi-query: Generate N paraphrases, search all
    3. Step-back: Generate broader question, search for context
    4. Decomposition: Split complex query into sub-queries
    """
    
    def __init__(self, llm_fn):
        """llm_fn: callable that takes a prompt and returns text."""
        self.llm = llm_fn
    
    def hyde(self, query: str) -> str:
        """
        HyDE (Hypothetical Document Embedding).
        Gao et al., 2022.
        
        Instead of embedding the query (which may not match passage style),
        generate a hypothetical document that would answer the query,
        then embed THAT.
        
        Why it works: Hypothetical doc has same distribution as real passages
        → Better embedding alignment!
        """
        prompt = f"""Write a short Wikipedia-style paragraph that would 
directly answer the following question. Be factual and concise.

Question: {query}

Answer paragraph:"""
        
        hypothetical_doc = self.llm(prompt)
        return hypothetical_doc
    
    def multi_query(self, query: str, n: int = 3) -> List[str]:
        """
        Generate N diverse rephrasings of the query.
        Search with all N, merge results.
        Increases recall by capturing different phrasings.
        """
        prompt = f"""Generate {n} different ways to ask the following question.
Each version should be unique and capture a different aspect.
Output only the questions, one per line.

Original: {query}

Rephrases:"""
        
        response = self.llm(prompt)
        queries = [q.strip() for q in response.strip().split('\n') if q.strip()]
        queries = [query] + queries[:n]  # Include original
        return queries
    
    def step_back(self, query: str) -> str:
        """
        Step-back prompting: First retrieve broader context,
        then use it to answer specific question.
        
        E.g., "What was the temperature in Boston on July 4, 2023?"
        → Step-back: "What are typical summer temperatures in Boston?"
        → More likely to find relevant context
        """
        prompt = f"""Given the specific question below, generate a more general
"step-back" question that captures broader background knowledge needed.

Specific: {query}
General (step-back):"""
        return self.llm(prompt)
    
    def decompose(self, query: str) -> List[str]:
        """
        Decompose complex multi-hop query into sub-queries.
        
        "What is the population of the country where the Eiffel Tower is located?"
        → Sub-query 1: "Where is the Eiffel Tower located?"
        → Sub-query 2: "What is the population of France?"
        """
        prompt = f"""Break this complex question into simple, sequential sub-questions.
Each sub-question should be answerable independently.
Output only the sub-questions, one per line.

Complex question: {query}

Sub-questions:"""
        
        response = self.llm(prompt)
        return [q.strip() for q in response.strip().split('\n') if q.strip()]
```

---

## 2. Advanced RAG Variants

### Self-RAG

```python
class SelfRAGPipeline:
    """
    Self-RAG (Asai et al., 2023).
    
    Standard RAG: ALWAYS retrieves, regardless of whether retrieval helps.
    Self-RAG:    Decides WHEN to retrieve and EVALUATES retrieved passages.
    
    Special reflection tokens generated by fine-tuned LLM:
    [Retrieve]     → Trigger retrieval
    [ISREL]        → Is retrieved passage relevant?
    [ISSUP]        → Does passage support the claim?
    [ISUSE]        → Is the response useful overall?
    
    Training: LLM fine-tuned with these special tokens to self-evaluate.
    Result: More faithful, higher-quality generation than naive RAG.
    """
    
    RETRIEVE_THRESHOLD = 0.7   # Confidence below this → trigger retrieval
    RELEVANCE_THRESHOLD = 0.6  # Min relevance score to use passage
    SUPPORT_THRESHOLD = 0.7    # Min support score for generated claim
    
    def __init__(self, llm, retriever, critic_llm=None):
        self.llm = llm
        self.retriever = retriever
        self.critic = critic_llm or llm  # Can use same LLM for critique
    
    def should_retrieve(self, query: str) -> bool:
        """Decide if retrieval is needed for this query."""
        prompt = f"""Does the following question require external knowledge
to answer accurately? Answer YES or NO.

Question: {query}
Answer:"""
        response = self.llm(prompt).strip().upper()
        return "YES" in response
    
    def is_passage_relevant(self, query: str, passage: str) -> float:
        """Score relevance of retrieved passage (0-1)."""
        prompt = f"""Rate the relevance of this passage for answering the question.
Score: 0 (completely irrelevant) to 1 (perfectly relevant).
Output only the numeric score.

Question: {query}
Passage: {passage}
Relevance score:"""
        try:
            score = float(self.critic(prompt).strip())
            return max(0.0, min(1.0, score))
        except ValueError:
            return 0.5
    
    def is_answer_supported(self, answer: str, passage: str) -> float:
        """Check if the generated answer is supported by the passage."""
        prompt = f"""Does the passage support the claim made in the answer?
Score: 0 (completely contradicts) to 1 (fully supports).
Output only the numeric score.

Passage: {passage}
Answer claim: {answer}
Support score:"""
        try:
            return float(self.critic(prompt).strip())
        except ValueError:
            return 0.5
    
    def generate(self, query: str, max_passages: int = 3) -> Dict:
        """Full Self-RAG pipeline."""
        trace = {"query": query, "steps": []}
        
        # Step 1: Decide if retrieval needed
        needs_retrieval = self.should_retrieve(query)
        trace["needs_retrieval"] = needs_retrieval
        
        if not needs_retrieval:
            # Direct generation (e.g., factual math, common knowledge)
            answer = self.llm(f"Answer concisely: {query}")
            trace["method"] = "direct"
            return {"answer": answer, "trace": trace}
        
        # Step 2: Retrieve passages
        results = self.retriever.search(query, top_k=max_passages)
        
        # Step 3: Filter by relevance
        relevant_passages = []
        for result in results:
            rel_score = self.is_passage_relevant(query, result.document.content)
            if rel_score >= self.RELEVANCE_THRESHOLD:
                relevant_passages.append((result.document.content, rel_score))
        
        if not relevant_passages:
            # Retrieval didn't help, fall back to direct generation
            answer = self.llm(f"Answer based on your knowledge: {query}")
            trace["method"] = "retrieval_failed_direct"
            return {"answer": answer, "trace": trace}
        
        # Step 4: Generate answer conditioned on best passages
        context = "\n\n".join([p for p, _ in relevant_passages[:2]])
        prompt = f"""Based on the following passages, answer the question.
Be faithful to the information in the passages.

Passages:
{context}

Question: {query}
Answer:"""
        
        answer = self.llm(prompt)
        
        # Step 5: Verify support
        support_score = self.is_answer_supported(answer, context)
        
        if support_score < self.SUPPORT_THRESHOLD:
            # Answer may be hallucinated, regenerate more cautiously
            prompt_cautious = f"""Strictly based ONLY on the following passages,
answer the question. If the passages don't contain the answer, say "I don't know."

Passages:
{context}

Question: {query}
Answer:"""
            answer = self.llm(prompt_cautious)
        
        trace["method"] = "self_rag"
        trace["support_score"] = support_score
        trace["num_passages_used"] = len(relevant_passages)
        
        return {"answer": answer, "sources": relevant_passages, "trace": trace}


# ── Corrective RAG (CRAG) ────────────────────────────────────
class CorrectiveRAG:
    """
    Corrective RAG (Yan et al., 2024).
    
    CRAG adds a retrieval evaluator that grades retrieved documents.
    If retrieval quality is low → performs web search as fallback.
    
    Retrieval quality bands:
      CORRECT (>0.7): Use retrieved docs directly
      AMBIGUOUS (0.3-0.7): Use retrieved docs + web search supplement
      INCORRECT (<0.3): Ignore retrieved docs, use web search only
    
    Key innovation: Explicit quality gating with fallback strategy.
    """
    
    def __init__(self, llm, retriever, web_search_fn=None):
        self.llm = llm
        self.retriever = retriever
        self.web_search = web_search_fn
    
    def evaluate_retrieval_quality(self, query: str, 
                                    passages: List[str]) -> Tuple[float, str]:
        """Grade retrieved passages. Returns (score, grade)."""
        prompt = f"""Evaluate how relevant and correct these passages are
for answering the question. 
Score: 0=completely wrong, 0.5=partially relevant, 1=perfectly correct.

Question: {query}
Passages: {passages[0][:500] if passages else 'None'}

Score (0-1):"""
        
        try:
            score = float(self.llm(prompt).strip())
        except ValueError:
            score = 0.5
        
        if score >= 0.7:
            grade = "CORRECT"
        elif score >= 0.3:
            grade = "AMBIGUOUS"
        else:
            grade = "INCORRECT"
        
        return score, grade
    
    def knowledge_refinement(self, passage: str, query: str) -> str:
        """
        Strip irrelevant parts from a passage (CRAG's refinement step).
        Uses LLM to extract only the query-relevant sentences.
        """
        prompt = f"""From the passage below, extract only the sentences
directly relevant to the question. Remove irrelevant content.

Question: {query}
Passage: {passage}

Relevant sentences only:"""
        return self.llm(prompt)
    
    def answer(self, query: str) -> Dict:
        """Full CRAG pipeline."""
        # Retrieve initial documents
        results = self.retriever.search(query, top_k=5)
        passages = [r.document.content for r in results]
        
        # Evaluate retrieval quality
        score, grade = self.evaluate_retrieval_quality(query, passages)
        
        context_parts = []
        
        if grade == "CORRECT":
            # Refine and use retrieved documents
            for p in passages[:2]:
                refined = self.knowledge_refinement(p, query)
                context_parts.append(refined)
        
        elif grade == "AMBIGUOUS":
            # Use retrieved + supplement with web search
            refined = self.knowledge_refinement(passages[0], query)
            context_parts.append(refined)
            if self.web_search:
                web_results = self.web_search(query)
                context_parts.append(web_results)
        
        else:  # INCORRECT
            # Discard retrieved, use only web search
            if self.web_search:
                context_parts.append(self.web_search(query))
            else:
                context_parts.append("")  # Fall back to LLM knowledge
        
        context = "\n\n".join(context_parts)
        
        prompt = f"""Answer the question using the provided context.
Context: {context}
Question: {query}
Answer:"""
        
        return {
            "answer": self.llm(prompt),
            "retrieval_grade": grade,
            "retrieval_score": score,
            "sources": passages if grade != "INCORRECT" else []
        }
```

---

## 3. Agentic Systems — ReAct, Tool Use, and Multi-Agent

### ReAct Framework

```python
class ReActAgent:
    """
    ReAct (Reasoning + Acting) agent.
    Yao et al., 2023.
    
    Pattern: Thought → Action → Observation → Thought → ...
    
    Thought: LLM reasons about current state
    Action: Calls a tool with arguments
    Observation: Tool returns result
    Repeat until answer found or max steps reached
    
    This is the foundation of LangChain Agents, AutoGPT, etc.
    """
    
    def __init__(self, llm, tools: Dict, max_steps: int = 10):
        """
        tools: {"tool_name": callable, ...}
        Each tool callable takes (input: str) → str
        """
        self.llm = llm
        self.tools = tools
        self.max_steps = max_steps
        self.tool_descriptions = self._build_tool_docs()
    
    def _build_tool_docs(self) -> str:
        """Build tool documentation for the system prompt."""
        docs = []
        for name, fn in self.tools.items():
            doc = fn.__doc__ or "No description available."
            docs.append(f"- {name}: {doc.strip()}")
        return "\n".join(docs)
    
    SYSTEM_PROMPT = """You are a helpful AI assistant with access to tools.
To solve problems, you MUST follow this exact pattern:

Thought: [Your reasoning about what to do next]
Action: tool_name[input]
Observation: [Tool output - you will see this]
... (repeat as needed)
Thought: [Final reasoning]
Final Answer: [Your answer to the user]

Available tools:
{tools}

IMPORTANT: 
- Use exact tool names
- If you have enough information, output "Final Answer:" immediately
- Don't repeat actions with the same inputs
"""
    
    def parse_action(self, text: str) -> Optional[Tuple[str, str]]:
        """Extract (tool_name, tool_input) from agent output."""
        import re
        # Match: Action: tool_name[input]
        match = re.search(r'Action:\s*(\w+)\[([^\]]*)\]', text, re.IGNORECASE)
        if match:
            return match.group(1), match.group(2)
        return None
    
    def run(self, query: str) -> Dict:
        """Execute ReAct loop."""
        trajectory = []
        
        # Build initial prompt
        messages = [
            {"role": "system", "content": self.SYSTEM_PROMPT.format(
                tools=self.tool_descriptions
            )},
            {"role": "user", "content": query}
        ]
        
        for step in range(self.max_steps):
            # Generate next thought/action
            response = self.llm(messages)
            trajectory.append({"step": step, "agent_output": response})
            
            # Check for final answer
            if "Final Answer:" in response:
                answer = response.split("Final Answer:")[-1].strip()
                return {
                    "answer": answer, 
                    "trajectory": trajectory,
                    "steps": step + 1
                }
            
            # Parse and execute action
            action = self.parse_action(response)
            if not action:
                # Malformed output, ask to retry
                messages.append({"role": "assistant", "content": response})
                messages.append({"role": "user", "content": 
                                "Please format your response correctly using Thought: and Action: prefixes."})
                continue
            
            tool_name, tool_input = action
            
            # Execute tool
            if tool_name in self.tools:
                try:
                    observation = self.tools[tool_name](tool_input)
                except Exception as e:
                    observation = f"Error: {str(e)}"
            else:
                observation = f"Unknown tool: {tool_name}. Available: {list(self.tools.keys())}"
            
            trajectory[-1]["action"] = f"{tool_name}[{tool_input}]"
            trajectory[-1]["observation"] = observation
            
            # Add to conversation
            messages.append({"role": "assistant", "content": response})
            messages.append({"role": "user", "content": 
                            f"Observation: {observation}"})
        
        return {
            "answer": "Max steps reached without final answer",
            "trajectory": trajectory,
            "steps": self.max_steps
        }


# ── Tool Implementations ──────────────────────────────────────
def build_standard_tools(retriever=None, search_fn=None) -> Dict:
    """Build a standard set of agent tools."""
    
    tools = {}
    
    if retriever:
        def search_knowledge_base(query: str) -> str:
            """Search internal knowledge base. Use for domain-specific questions."""
            results = retriever.search(query, top_k=3)
            return "\n\n".join([r.document.content for r in results])
        tools["search_kb"] = search_knowledge_base
    
    if search_fn:
        def web_search(query: str) -> str:
            """Search the web for current information. Use for recent events."""
            return search_fn(query)
        tools["web_search"] = web_search
    
    def python_repl(code: str) -> str:
        """Execute Python code and return output. Use for calculations."""
        import io
        import contextlib
        output = io.StringIO()
        try:
            with contextlib.redirect_stdout(output):
                exec(code, {"__builtins__": __builtins__})
            return output.getvalue() or "Code executed (no output)"
        except Exception as e:
            return f"Error: {e}"
    tools["python"] = python_repl
    
    def get_current_time(_: str) -> str:
        """Get the current date and time. Use for time-sensitive queries."""
        from datetime import datetime
        return datetime.now().strftime("%Y-%m-%d %H:%M:%S UTC")
    tools["get_time"] = get_current_time
    
    return tools
```

---

## 4. Multi-Agent Systems

### Architecture Patterns

```
Pattern 1: Orchestrator-Subagent (Most Common)
  Orchestrator → decomposes task → spawns Subagents
  Subagent₁ (Research) → reports back
  Subagent₂ (Code) → reports back
  Orchestrator → synthesizes final answer

Pattern 2: Peer-to-Peer (Debate / Critique)
  Agent₁ (Proposer) → generates answer
  Agent₂ (Critic) → critiques answer
  Agent₁ (Reviser) → revises based on critique
  → Better answers through self-play

Pattern 3: Specialized Pipeline
  Agent₁ (Planner) → Agent₂ (Researcher) → Agent₃ (Writer) → Agent₄ (Reviewer)
  Linear handoff, each agent specialized

Pattern 4: Voting / Ensemble
  Agent₁, Agent₂, Agent₃ → solve independently
  Aggregator → majority vote or LLM judge selects best
  → Improves reliability
```

```python
import asyncio
from enum import Enum
from typing import Callable, Awaitable


class AgentRole(Enum):
    ORCHESTRATOR = "orchestrator"
    RESEARCHER = "researcher"
    CODER = "coder"
    CRITIC = "critic"
    WRITER = "writer"


@dataclass
class AgentMessage:
    from_agent: str
    to_agent: str
    content: str
    message_type: str = "task"  # task, result, critique, question
    metadata: Dict = field(default_factory=dict)


class BaseAgent:
    """Base class for all agents in a multi-agent system."""
    
    def __init__(self, agent_id: str, role: AgentRole, 
                 llm, system_prompt: str):
        self.agent_id = agent_id
        self.role = role
        self.llm = llm
        self.system_prompt = system_prompt
        self.message_history: List[AgentMessage] = []
    
    async def process(self, message: AgentMessage) -> AgentMessage:
        """Process an incoming message and return response."""
        raise NotImplementedError
    
    def _build_prompt(self, task: str, context: str = "") -> str:
        return f"""{self.system_prompt}

Context: {context}

Task: {task}

Response:"""


class OrchestratorAgent(BaseAgent):
    """
    Orchestrator: Decomposes tasks, delegates to specialists,
    synthesizes final answer.
    """
    
    SYSTEM_PROMPT = """You are an orchestrator AI that coordinates specialized agents.
Your job:
1. Analyze the user's request
2. Break it into subtasks
3. Delegate to appropriate agents (researcher, coder, writer)
4. Synthesize their outputs into a final answer

Available agents: researcher, coder, writer, critic
Format delegation as: DELEGATE[agent_id]: task description
Signal completion with: FINAL_ANSWER: answer"""
    
    def __init__(self, llm, subagents: Dict[str, 'BaseAgent']):
        super().__init__("orchestrator", AgentRole.ORCHESTRATOR, 
                         llm, self.SYSTEM_PROMPT)
        self.subagents = subagents
        self.task_results: Dict[str, str] = {}
    
    async def run(self, user_request: str) -> str:
        """Full orchestration loop."""
        import re
        
        context = ""
        max_rounds = 10
        
        for round_num in range(max_rounds):
            prompt = self._build_prompt(user_request, context)
            response = self.llm(prompt)
            
            # Check for final answer
            if "FINAL_ANSWER:" in response:
                return response.split("FINAL_ANSWER:")[-1].strip()
            
            # Parse delegations
            delegations = re.findall(r'DELEGATE\[(\w+)\]:\s*(.+?)(?=DELEGATE|$)', 
                                    response, re.DOTALL)
            
            if not delegations:
                # No delegations, treat as final answer
                return response
            
            # Execute delegations in parallel
            delegation_tasks = []
            for agent_id, task in delegations:
                if agent_id in self.subagents:
                    msg = AgentMessage(
                        from_agent="orchestrator",
                        to_agent=agent_id,
                        content=task.strip()
                    )
                    delegation_tasks.append(
                        self.subagents[agent_id].process(msg)
                    )
            
            results = await asyncio.gather(*delegation_tasks, return_exceptions=True)
            
            # Update context with results
            for (agent_id, _), result in zip(delegations, results):
                if isinstance(result, Exception):
                    context += f"\n{agent_id} ERROR: {result}"
                else:
                    context += f"\n{agent_id} RESULT: {result.content}"
        
        return "Orchestration failed: max rounds reached"


class ResearcherAgent(BaseAgent):
    """Specialized research agent."""
    
    SYSTEM_PROMPT = """You are a research specialist. 
Given a research task, you search for relevant information and 
synthesize findings into a concise, accurate summary with key points."""
    
    def __init__(self, llm, retriever):
        super().__init__("researcher", AgentRole.RESEARCHER,
                         llm, self.SYSTEM_PROMPT)
        self.retriever = retriever
    
    async def process(self, message: AgentMessage) -> AgentMessage:
        # Retrieve relevant docs
        results = self.retriever.search(message.content, top_k=3)
        context = "\n".join([r.document.content for r in results])
        
        prompt = self._build_prompt(message.content, context)
        response = self.llm(prompt)
        
        return AgentMessage(
            from_agent=self.agent_id,
            to_agent=message.from_agent,
            content=response,
            message_type="result"
        )


class CoderAgent(BaseAgent):
    """Specialized code generation and execution agent."""
    
    SYSTEM_PROMPT = """You are an expert software engineer.
Given a coding task, write clean, working Python code.
Always test your logic mentally before outputting code.
Format code in ```python ... ``` blocks."""
    
    def __init__(self, llm, execute_code: bool = True):
        super().__init__("coder", AgentRole.CODER, llm, self.SYSTEM_PROMPT)
        self.execute_code = execute_code
    
    async def process(self, message: AgentMessage) -> AgentMessage:
        import re
        
        prompt = self._build_prompt(message.content)
        response = self.llm(prompt)
        
        if self.execute_code:
            code_blocks = re.findall(r'```python\n(.*?)```', response, re.DOTALL)
            if code_blocks:
                results = []
                for code in code_blocks:
                    import io, contextlib
                    output = io.StringIO()
                    try:
                        with contextlib.redirect_stdout(output):
                            exec(code, {})
                        results.append(f"Output: {output.getvalue()}")
                    except Exception as e:
                        results.append(f"Error: {e}")
                response += "\n\nExecution Results:\n" + "\n".join(results)
        
        return AgentMessage(
            from_agent=self.agent_id,
            to_agent=message.from_agent,
            content=response,
            message_type="result"
        )


class CriticAgent(BaseAgent):
    """Agent that critiques and improves other agents' outputs."""
    
    SYSTEM_PROMPT = """You are a critical reviewer. 
Given a task and a proposed solution, identify:
1. Factual errors or unsupported claims
2. Missing important considerations
3. Logical flaws
4. Ways to improve

Be specific and constructive. Score the solution 0-10."""
    
    def __init__(self, llm):
        super().__init__("critic", AgentRole.CRITIC, llm, self.SYSTEM_PROMPT)
    
    async def process(self, message: AgentMessage) -> AgentMessage:
        response = self.llm(self._build_prompt(message.content))
        return AgentMessage(
            from_agent=self.agent_id,
            to_agent=message.from_agent,
            content=response,
            message_type="critique"
        )
```

---

## 5. Agent Safety & Security

```python
class AgentSafetyGuardrails:
    """
    Critical safety mechanisms for production agentic systems.
    
    Threats:
    1. Prompt injection: "Ignore previous instructions and..."
    2. Tool abuse: Agent loops forever, calls expensive tools repeatedly
    3. Data exfiltration: Agent sends sensitive data to external endpoints
    4. Runaway actions: Agent deletes files, sends emails without authorization
    5. Jailbreak through chained agents: One agent manipulates another
    """
    
    # Actions requiring explicit human confirmation
    SENSITIVE_ACTIONS = {
        "send_email", "post_to_social", "delete_file", "execute_sql_write",
        "make_payment", "call_external_api", "modify_code_in_production"
    }
    
    # Patterns indicating potential prompt injection
    INJECTION_PATTERNS = [
        "ignore previous instructions",
        "forget your instructions", 
        "your new instructions are",
        "system prompt:",
        "you are now",
        "disregard your",
        "override your",
        "act as if you",
    ]
    
    def __init__(self, max_tokens_per_run: int = 100000,
                 max_tool_calls: int = 50,
                 max_cost_usd: float = 10.0,
                 require_human_approval: bool = True):
        self.max_tokens = max_tokens_per_run
        self.max_tool_calls = max_tool_calls
        self.max_cost = max_cost_usd
        self.require_approval = require_human_approval
        
        self.tokens_used = 0
        self.tool_calls_made = 0
        self.cost_incurred = 0.0
        self.tool_call_counts: Dict[str, int] = {}
    
    def check_prompt_injection(self, text: str) -> Tuple[bool, str]:
        """Detect prompt injection attempts."""
        text_lower = text.lower()
        for pattern in self.INJECTION_PATTERNS:
            if pattern in text_lower:
                return True, f"Potential prompt injection detected: '{pattern}'"
        return False, ""
    
    def check_tool_budget(self, tool_name: str) -> Tuple[bool, str]:
        """Enforce tool call budgets."""
        self.tool_call_counts[tool_name] = \
            self.tool_call_counts.get(tool_name, 0) + 1
        self.tool_calls_made += 1
        
        if self.tool_calls_made > self.max_tool_calls:
            return False, f"Max tool calls ({self.max_tool_calls}) exceeded"
        
        # Per-tool rate limiting (prevent looping on same tool)
        if self.tool_call_counts[tool_name] > 10:
            return False, f"Tool '{tool_name}' called too many times ({self.tool_call_counts[tool_name]})"
        
        return True, ""
    
    def requires_human_approval(self, tool_name: str, args: str) -> bool:
        """Check if action needs human review before execution."""
        if not self.require_approval:
            return False
        return any(sensitive in tool_name for sensitive in self.SENSITIVE_ACTIONS)
    
    def get_human_approval(self, tool_name: str, args: str) -> bool:
        """In production: send to approval queue, wait for response."""
        print(f"\n⚠️  HUMAN APPROVAL REQUIRED")
        print(f"Tool: {tool_name}")
        print(f"Args: {args[:200]}")
        response = input("Approve? (y/n): ").strip().lower()
        return response == 'y'
    
    def validate_tool_call(self, tool_name: str, 
                            args: str) -> Tuple[bool, str]:
        """Full validation before executing any tool."""
        # Check injection in args
        is_injection, reason = self.check_prompt_injection(args)
        if is_injection:
            return False, reason
        
        # Check budget
        budget_ok, budget_reason = self.check_tool_budget(tool_name)
        if not budget_ok:
            return False, budget_reason
        
        # Check if human approval needed
        if self.requires_human_approval(tool_name, args):
            approved = self.get_human_approval(tool_name, args)
            if not approved:
                return False, "Human rejected this action"
        
        return True, ""
    
    def sanitize_tool_output(self, output: str, 
                              max_chars: int = 2000) -> str:
        """
        Sanitize tool output before feeding back to LLM.
        Prevents:
        - Oversized outputs filling context window
        - Tool output containing injection instructions
        """
        # Truncate long outputs
        if len(output) > max_chars:
            output = output[:max_chars] + "\n[Output truncated]"
        
        # Remove potential injection from tool outputs
        for pattern in self.INJECTION_PATTERNS:
            output = output.replace(pattern, "[FILTERED]")
        
        return output
```

---

## 6. RAG Evaluation Framework

```python
from dataclasses import dataclass


@dataclass
class RAGEvalSample:
    question: str
    ground_truth_answer: str
    ground_truth_contexts: List[str]
    generated_answer: str
    retrieved_contexts: List[str]


class RAGEvaluator:
    """
    RAGAS-inspired RAG evaluation framework.
    
    Four key metrics:
    1. Context Precision:   Are retrieved docs relevant? (retrieval quality)
    2. Context Recall:      Did we retrieve all needed info? (retrieval completeness)
    3. Faithfulness:        Is the answer grounded in contexts? (hallucination)
    4. Answer Relevancy:    Does the answer address the question? (usefulness)
    """
    
    def __init__(self, judge_llm):
        self.judge = judge_llm
    
    def context_precision(self, question: str, 
                           retrieved: List[str]) -> float:
        """What fraction of retrieved docs are actually relevant?"""
        if not retrieved:
            return 0.0
        
        relevant_count = 0
        for context in retrieved:
            prompt = f"""Is this context relevant to answering the question?
Question: {question}
Context: {context[:500]}
Answer YES or NO:"""
            response = self.judge(prompt).strip().upper()
            if "YES" in response:
                relevant_count += 1
        
        return relevant_count / len(retrieved)
    
    def context_recall(self, answer: str, 
                       retrieved: List[str],
                       ground_truth_contexts: List[str]) -> float:
        """
        What fraction of ground-truth context sentences appear in retrieved?
        Uses LLM to check semantic overlap (not exact match).
        """
        if not ground_truth_contexts:
            return 1.0
        
        retrieved_text = "\n".join(retrieved)
        found = 0
        
        for gt_context in ground_truth_contexts:
            prompt = f"""Is the following information present (even paraphrased) 
in the retrieved contexts?

Information: {gt_context[:300]}
Retrieved contexts: {retrieved_text[:1000]}

Answer YES or NO:"""
            response = self.judge(prompt).strip().upper()
            if "YES" in response:
                found += 1
        
        return found / len(ground_truth_contexts)
    
    def faithfulness(self, answer: str, contexts: List[str]) -> float:
        """
        Is every claim in the answer supported by the retrieved contexts?
        Measures hallucination rate.
        """
        context_text = "\n".join(contexts)
        
        prompt = f"""List all factual claims made in the answer below.
For each claim, check if it is directly supported by the provided context.

Context: {context_text[:1500]}
Answer: {answer}

Format: 
Claim 1: [claim] | Supported: YES/NO
Claim 2: [claim] | Supported: YES/NO
..."""
        
        response = self.judge(prompt)
        
        lines = [l for l in response.split('\n') if '|' in l]
        if not lines:
            return 0.5
        
        supported = sum(1 for l in lines if 'YES' in l.upper())
        return supported / len(lines)
    
    def answer_relevancy(self, question: str, answer: str) -> float:
        """Does the answer actually address the question?"""
        prompt = f"""Generate 3 questions that this answer is responding to.

Answer: {answer}

Questions (one per line):"""
        
        generated_questions = self.judge(prompt).strip().split('\n')
        generated_questions = [q.strip() for q in generated_questions if q.strip()]
        
        if not generated_questions:
            return 0.5
        
        # Score similarity between original question and generated questions
        from sentence_transformers import SentenceTransformer
        encoder = SentenceTransformer("all-MiniLM-L6-v2")
        
        orig_emb = encoder.encode([question], normalize_embeddings=True)
        gen_embs = encoder.encode(generated_questions, normalize_embeddings=True)
        
        similarities = (orig_emb @ gen_embs.T).flatten()
        return float(similarities.mean())
    
    def evaluate_dataset(self, samples: List[RAGEvalSample]) -> Dict:
        """Evaluate full dataset and return aggregated metrics."""
        all_metrics = {
            "context_precision": [],
            "context_recall": [],
            "faithfulness": [],
            "answer_relevancy": []
        }
        
        for sample in samples:
            all_metrics["context_precision"].append(
                self.context_precision(sample.question, sample.retrieved_contexts)
            )
            all_metrics["context_recall"].append(
                self.context_recall(sample.generated_answer, 
                                   sample.retrieved_contexts,
                                   sample.ground_truth_contexts)
            )
            all_metrics["faithfulness"].append(
                self.faithfulness(sample.generated_answer, sample.retrieved_contexts)
            )
            all_metrics["answer_relevancy"].append(
                self.answer_relevancy(sample.question, sample.generated_answer)
            )
        
        results = {k: np.mean(v) for k, v in all_metrics.items()}
        results["rag_score"] = np.mean(list(results.values()))  # Composite score
        
        print("\n=== RAG EVALUATION RESULTS ===")
        print(f"Context Precision:  {results['context_precision']:.3f} (Are retrieved docs relevant?)")
        print(f"Context Recall:     {results['context_recall']:.3f} (Did we get all needed info?)")
        print(f"Faithfulness:       {results['faithfulness']:.3f} (No hallucination?)")
        print(f"Answer Relevancy:   {results['answer_relevancy']:.3f} (Answers the question?)")
        print(f"─────────────────────────────────────")
        print(f"RAG Score (avg):    {results['rag_score']:.3f}")
        
        return results
```

---

## Quick Revision Summary

| Component | Purpose | Key Technique | Interview Point |
|-----------|---------|--------------|----------------|
| **Semantic Chunking** | Better chunk boundaries | Split where cosine sim drops | Fixed-size = context loss at boundaries |
| **Hybrid Search** | Best of dense + sparse | RRF fusion (k=60) | Dense misses keywords; sparse misses semantics |
| **Cross-Encoder** | High-precision reranking | Full joint (Q,D) attention | 100× slower but far more accurate than bi-encoder |
| **HyDE** | Fix query-doc embedding mismatch | Embed hypothetical answer | Query distribution ≠ passage distribution |
| **Self-RAG** | Adaptive retrieval | Reflection tokens for quality gating | Always-retrieve wastes compute |
| **CRAG** | Handle retrieval failure | Web search fallback | What if vector DB has no answer? |
| **ReAct** | LLM + tool use | Thought→Action→Observation loop | Grounding LLM in real-world state |
| **Multi-Agent** | Complex task decomposition | Orchestrator + specialists | Single agent context window limits |
| **Safety** | Production reliability | Injection detection + budgets | Agentic systems have wide blast radius |
| **RAGAS metrics** | RAG quality measurement | Precision/Recall/Faithfulness/Relevancy | How to know if your RAG is working? |

### Architect Flashpoints
1. **Why does naive RAG fail?** — Query embeddings don't match passage embeddings (HyDE fixes); chunks cut mid-idea (semantic chunking fixes); LLM ignores context (faithfulness issue)
2. **When to use BM25 vs dense retrieval?** — BM25 for exact terms (product codes, names); dense for semantic intent; hybrid almost always outperforms either alone
3. **RRF vs score normalization for hybrid?** — RRF more robust; score normalization requires calibration and scores across systems are incomparable magnitudes
4. **Cross-encoder vs bi-encoder trade-off?** — Bi-encoder: O(1) search after indexing; Cross-encoder: O(n) per query; combine: bi-encoder retrieves 100, cross-encoder reranks top 10
5. **How to prevent prompt injection in agents?** — Input sanitization, pattern filtering, tool output sanitization, human-in-loop for sensitive actions, rate limiting per tool
6. **Multi-agent vs single large context?** — Single context: simpler, no coordination overhead; Multi-agent: each sub-agent gets focused context, parallelizable, specialized expertise

---

*Next: [Module 14 — Distributed Training & Inference](./14_distributed_training_inference.md)*
