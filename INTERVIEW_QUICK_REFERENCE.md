# NLP & LLM Interview Quick Reference
> **One file. Everything critical. Print this the night before your interview.**

---

## PART 1 — Mathematical Foundations (Must Know Cold)

### Attention & Transformers
```
Scaled Dot-Product:  Attention(Q,K,V) = softmax(QKᵀ / √d_k) V
Why √d_k?            Dot products grow with d_k; scale prevents softmax saturation

Multi-Head:          MultiHead(Q,K,V) = Concat(head₁,...,headₕ) Wᴼ
                     headᵢ = Attention(Q·Wqᵢ, K·Wkᵢ, V·Wvᵢ)

Positional Encoding: PE(pos,2i)   = sin(pos / 10000^(2i/d))
                     PE(pos,2i+1) = cos(pos / 10000^(2i/d))

Transformer FLOPs ≈  6 × N × T  (forward: 2NT, backward: 4NT)
                     N = params, T = tokens
```

### LSTM Gate Equations
```
fₜ = σ(Wf · [hₜ₋₁, xₜ] + bf)        ← Forget gate
iₜ = σ(Wi · [hₜ₋₁, xₜ] + bi)        ← Input gate  
ĉₜ = tanh(Wc · [hₜ₋₁, xₜ] + bc)    ← Candidate
cₜ = fₜ ⊙ cₜ₋₁ + iₜ ⊙ ĉₜ           ← Cell state
oₜ = σ(Wo · [hₜ₋₁, xₜ] + bo)        ← Output gate
hₜ = oₜ ⊙ tanh(cₜ)                   ← Hidden state
```

### TF-IDF
```
TF(t,d)     = count(t,d) / |d|
IDF(t,D)    = log((|D|+1) / (df(t)+1)) + 1
TF-IDF(t,d) = TF(t,d) × IDF(t,D)
```

### LoRA
```
ΔW = B × A    where B ∈ ℝ^(d×r), A ∈ ℝ^(r×d), r << d
Forward:  h = W₀x + (α/r) × BAx
Init:     A ~ N(0,σ²), B = 0  → ΔW=0 at start (= pretrained model)
Params saved: d×d → r(d+d) = 2rd  → reduction: d/(2r)
```

### Word2Vec Negative Sampling
```
L = log σ(vₒᵀvᵢ) + Σₙₑ𝓰 E[log σ(-vₙₑ𝓰ᵀvᵢ)]
Neg sampling dist: P(w) ∝ freq(w)^(3/4)   ← smooths rare word distribution
```

### KV Cache Memory
```
KV Cache = 2 × num_layers × num_kv_heads × head_dim × seq_len × bytes × batch
LLaMA-3-70B (GQA, 8 KV heads, FP16):
  2 × 80 × 8 × 128 × 4096 × 2 = 1.34 GB per request
```

### Perplexity
```
PPL = exp(-1/N × Σᵢ log P(wᵢ | w₁..wᵢ₋₁))
Lower = better. Human text ≈ 30-70. Random ≈ vocab_size.
```

### BLEU
```
BLEU = BP × exp(Σᵢ wᵢ log pᵢ)
BP   = min(1, exp(1 - len_ref/len_hyp))   ← brevity penalty
pᵢ   = n-gram precision for n-gram order i
```

---

## PART 2 — Architecture Comparison Tables

### BERT vs GPT vs T5

| | BERT | GPT | T5 |
|--|------|-----|-----|
| Architecture | Encoder only | Decoder only | Encoder-Decoder |
| Attention | **Bidirectional** | **Causal** | Bi (enc) + Causal (dec) |
| Pre-training | MLM + NSP | Next token pred | Span corruption |
| Best for | Understanding | Generation | Both (unified) |
| Input | [CLS] text [SEP] | text... | prefix: text |

### Parallelism Strategies

| Strategy | What's Sharded | Communication | Best For |
|----------|---------------|---------------|---------|
| Data Parallel (DP) | Nothing (model replicated) | Gradient AllReduce | Small models, large batch |
| Tensor Parallel (TP) | Weight matrices | AllReduce per layer | Within-node (NVLink) |
| Pipeline Parallel (PP) | Layers | Point-to-point | Cross-node (InfiniBand) |
| FSDP (ZeRO-3) | Params+Grads+Optim | AllGather+ReduceScatter | Training large models |

### Quantization Comparison

| Format | Size | Quality | Speed | Use Case |
|--------|------|---------|-------|---------|
| FP32 | 4B/param | Baseline | 1× | Training reference |
| BF16 | 2B/param | ~100% | 1.1× | GPU inference |
| FP16 | 2B/param | ~100% | 1× | GPU inference |
| INT8 | 1B/param | ~99% | 2-4× CPU | CPU serving |
| FP8 | 1B/param | ~99% | 2-3× | H100 GPU |
| INT4 (AWQ) | 0.5B/param | ~97% | 3-4× | Low-memory GPU |
| INT4 (GPTQ) | 0.5B/param | ~97% | 3-4× | Low-memory GPU |

### RAG Variants

| Variant | When Retrieves | Key Addition | Use When |
|---------|---------------|--------------|---------|
| Naive RAG | Always | Nothing | Baseline |
| Self-RAG | Decides dynamically | Reflection tokens | Reduce unnecessary retrieval |
| CRAG | Always + grades | Retrieval evaluator + web fallback | Noisy/incomplete KB |
| HyDE | Always | Hypothetical doc embedding | Query-document mismatch |
| Multi-query | Always | N paraphrases searched | Low recall |

### PEFT Methods

| Method | Params Trained | Memory | When |
|--------|---------------|--------|------|
| Full fine-tune | 100% | High | Max quality + data available |
| Head only | ~1% | Low | Few labeled samples |
| Adapter | 1-5% | Low | Modular, multi-task |
| Prefix Tuning | 0.1% | Very Low | Can't modify weights |
| LoRA | 0.1-1% | Very Low | **Standard for LLMs** |
| QLoRA | 0.1-1% | Minimal | Large models on small GPU |

---

## PART 3 — Classification Metrics

| Metric | Formula | When to Use |
|--------|---------|-------------|
| Accuracy | (TP+TN)/N | Balanced classes only |
| Precision | TP/(TP+FP) | FP is costly (spam) |
| Recall | TP/(TP+FN) | FN is costly (cancer) |
| F1 | 2PR/(P+R) | Imbalanced, balance P/R |
| MCC | (TP·TN-FP·FN)/√... | Best for imbalanced |
| ROC-AUC | Area under ROC curve | Ranking quality |
| PR-AUC | Area under PR curve | Imbalanced + care P+R |

### Generation Metrics

| Metric | Task | What It Measures | Limitation |
|--------|------|-----------------|------------|
| BLEU | Translation | N-gram precision | No semantics |
| ROUGE-L | Summarization | LCS recall | No semantics |
| BERTScore | Any gen | Semantic similarity | Slow, needs GPU |
| COMET | Translation | Human-correlated | Requires reference |
| Perplexity | LM eval | Confidence in sequence | Not task-aligned |

---

## PART 4 — The 30 Most Tested Interview Questions

### Fundamentals
1. **Stemming vs Lemmatization** → Speed vs accuracy; stem may not be real word; lemma needs POS
2. **BPE vs WordPiece** → BPE: merge most frequent pairs (GPT); WordPiece: maximize LM probability (BERT)
3. **Why TF-IDF over BoW** → IDF penalizes stopwords in every document
4. **Word2Vec CBOW vs Skip-gram** → CBOW: context→center (faster); Skip-gram: center→context (better for rare words)
5. **Why GloVe over Word2Vec** → GloVe uses global co-occurrence stats; more data-efficient

### Deep Learning
6. **LSTM vanishing gradient fix** → Cell state gradient path: ∂cₜ/∂cₜ₋₁ = fₜ (element-wise, not matrix product)
7. **Why √d_k scaling** → Dot products grow in magnitude with d_k; large values saturate softmax → vanishing gradients
8. **Self-attn vs cross-attn** → Self: Q=K=V from same sequence; Cross: Q from decoder, K/V from encoder
9. **Attention O(n²) complexity** → QKᵀ is n×n; Flash Attention doesn't reduce FLOPs but reduces HBM traffic
10. **Pre-LN vs Post-LN** → Pre-LN: LN before attn/FFN (more stable, modern); Post-LN: original paper (unstable deep)

### Fine-tuning & Alignment
11. **LoRA: why B=0 init** → ΔW=BA=0 at start; training begins from pretrained model, not random
12. **LoRA rank choice** → Higher r = more expressive; start r=8, increase if underfitting
13. **Gradient checkpointing trade-off** → Saves O(N) activation memory; costs 30% extra compute (recompute backward)
14. **RLHF vs DPO** → RLHF: explicit reward model + PPO (complex, online); DPO: direct preference, no RM (simpler)
15. **What is SFT** → Supervised Fine-Tuning on (instruction, response) pairs; Step 1 of alignment pipeline

### LLM Internals (Architect Level)
16. **KV cache purpose** → Avoid recomputing K,V for all past tokens at each decode step; decode becomes O(n·d) not O(n²·d)
17. **GQA vs MHA** → GQA: n_kv_heads << n_q_heads; K,V shared across Q groups → 8× KV cache memory reduction
18. **Flash Attention vs standard** → Same FLOPs! FA is IO-efficient: tiles Q,K,V to fit in SRAM; never writes O(n²) matrix to HBM
19. **Speculative decoding mechanism** → Draft model generates k tokens; target verifies all k in one parallel pass; accept via probability ratio min(1, p_target/p_draft)
20. **MoE load collapse fix** → Auxiliary load balancing loss: L_aux = α × E × Σ(f_i × p_i)

### Production & Systems
21. **TTFT vs TPOT** → TTFT: first impression metric (prefill); TPOT: streaming speed (decode step); both matter differently
22. **PagedAttention innovation** → Block-based KV cache (like OS virtual memory); eliminates 60-90% fragmentation
23. **Continuous batching benefit** → Static: GPU idles when short request finishes; continuous: insert new request immediately → 5-10× throughput
24. **DP vs TP vs PP** → DP: replicates model (doesn't solve size); TP: splits weights (needs NVLink); PP: splits layers (cross-node)
25. **FSDP ZeRO-3** → Shard params+grads+optimizer across all GPUs; memory per GPU = total/N

### RAG & Agents
26. **Naive RAG failure modes** → Query-passage embedding mismatch; chunk boundary splits ideas; lost-in-middle; LLM ignores context
27. **Why hybrid search** → Dense misses exact terms; sparse misses semantics; RRF fusion outperforms both individually
28. **HyDE intuition** → Query distribution ≠ passage distribution; hypothetical answer has same distribution as real passages
29. **Prompt injection defense** → Input sanitization + pattern filtering + tool output sanitization + human gates for sensitive actions
30. **RAGAS faithfulness metric** → Every claim in answer must be entailed by retrieved context; measures hallucination rate

---

## PART 5 — System Design One-Pager

### SCALE Framework
```
S — Scale:       QPS, data volume, context length, concurrency
C — Constraints: Latency SLA, cost ceiling, privacy, compliance
A — Accuracy:    "Good enough" threshold, failure cost
L — Lifecycle:   One-time / periodic batch / real-time / streaming
E — Evolution:   6-month and 2-year system trajectory
```

### Model Tier Selection
```
Need answer in < 100ms?   → DistilBERT INT8 on CPU or GPU
Need < 2s, quality good?  → Fine-tuned BERT/RoBERTa or GPT-4o-mini
Need best quality?        → GPT-4o or fine-tuned Llama-3-70B
Cost < $1K/month?         → Self-hosted Llama-3-8B (T4 GPU = $360/month)
Privacy / on-premise?     → Llama-3-70B via vLLM on own infrastructure
```

### LLM Cost Break-even (API vs Self-Host)
```
Self-host A100 = $3/hr × 24hr = $72/day = $2,160/month
GPT-4o = $15/1M output tokens

Break-even: $2,160/month / ($15/1M × avg_output_tokens)
            ≈ 144M output tokens/month = 4.8M/day
            If output > 5M tokens/day → self-host saves money
```

### Deployment Safety Checklist
```
□ Input validation (length, encoding, injection patterns)
□ Output filtering (toxicity, PII, hallucination check)
□ Rate limiting (per user, per tenant)
□ Audit logging (immutable, GDPR-compliant)
□ Canary deployment (1% → 5% → 25% → 100% with quality gates)
□ Rollback plan (keep previous model warm for 48hrs)
□ SLA monitoring (TTFT p95, TPOT p50, error rate, availability)
□ Drift detection (input distribution, confidence, label distribution)
```

---

## PART 6 — Architecture Anti-Patterns

| Anti-Pattern | Why Wrong | Correct Approach |
|-------------|-----------|-----------------|
| Always use GPT-4 | $100K+/month at scale | Model tiering + self-host for volume |
| Fixed-size chunking | Splits ideas mid-sentence | Semantic chunking |
| Only dense retrieval | Misses exact keyword matches | Hybrid (dense + BM25 + RRF) |
| Static batching LLM | GPU idle when short seq finishes | Continuous batching (vLLM) |
| Pre-allocate max_seq_len | 60-90% memory waste | PagedAttention (16-token blocks) |
| Same GPU for prefill+decode | Head-of-line blocking | Disaggregated serving |
| No warmup schedule | Early training divergence | 3-6% warmup_ratio with linear decay |
| Remove all stopwords | Breaks negation ("not good") | Keep: not, no, never, nor |
| Evaluate only on test set | Distribution shift in production | Shadow mode + production monitoring |
| Single threshold for all classes | Class imbalance ignored | Per-class threshold tuning |

---

## PART 7 — Key Numbers to Know

```
Model sizes (params):
  BERT-base: 110M    BERT-large: 340M
  GPT-2:     117M    GPT-3:      175B
  Llama-3-8B: 8B     Llama-3-70B: 70B
  Mixtral 8×7B: 47B total, 13B active

GPU specs (A100 SXM):
  VRAM:       80 GB
  HBM BW:     2 TB/s
  BF16 TFLOPS: 312 TFLOPS
  NVLink BW:  600 GB/s (intra-node)
  PCIe BW:    64 GB/s

GPU specs (H100 SXM):
  VRAM:       80 GB
  HBM BW:     3.35 TB/s
  BF16 TFLOPS: 989 TFLOPS
  FP8 TFLOPS:  1979 TFLOPS

Memory per parameter:
  FP32: 4 bytes    FP16/BF16: 2 bytes
  INT8: 1 byte     INT4: 0.5 bytes

Transformer FLOPs (forward):
  ≈ 2 × num_params × num_tokens

Attention complexity:
  Compute: O(n²·d)  Memory: O(n²) for attention matrix

Training rule of thumb (Chinchilla):
  Optimal tokens = 20 × num_params
  7B model → train on 140B tokens minimum
```

---

## PART 8 — The One-Liner Cheat Sheet

```python
ONE_LINERS = {
    # Preprocessing
    "Tokenization":    "Split text into atomic units — word/subword/char",
    "BPE":             "Merge most-frequent byte pairs until vocab size reached",
    "WordPiece":       "Add tokens that maximize LM log-likelihood",
    
    # Embeddings  
    "Word2Vec":        "Predict center from context (CBOW) or context from center (SG)",
    "GloVe":           "Factorize log co-occurrence matrix — global statistics",
    "FastText":        "Word = Σ character n-gram embeddings → handles OOV",
    "SBERT":           "Siamese BERT fine-tuned on NLI → sentence similarity",
    
    # Architectures
    "LSTM":            "Gates (forget/input/output) + cell state = long-range memory",
    "Attention":       "Soft DB lookup: Q finds relevant K, retrieves weighted V",
    "Transformer":     "N encoder blocks (BERT) or decoder blocks (GPT) with MHA + FFN",
    "BERT":            "Bidirectional MLM encoder; [CLS] represents full sentence",
    "GPT":             "Causal decoder; autoregressive token prediction",
    "T5":              "Every NLP task as text-to-text; span corruption pre-training",
    
    # Fine-tuning
    "LoRA":            "ΔW ≈ BA low-rank; B=0 init; only adapters train",
    "QLoRA":           "4-bit quantized base model + full-precision LoRA adapters",
    "DPO":             "Direct preference optimization — no reward model needed",
    "RLHF":            "Human prefs → reward model → PPO fine-tune with KL penalty",
    
    # LLM Internals
    "KV Cache":        "Store K,V per step → decode is O(nd) not O(n²d)",
    "GQA":             "Multiple Q heads share K,V heads → 8× KV cache reduction",
    "Flash Attn":      "IO-aware tiled attention in SRAM → no n² HBM write",
    "Spec Decoding":   "Draft k tokens fast → verify all k in parallel → 2-4× speedup",
    "MoE":             "Route each token to top-K of E experts → large params, small FLOPs",
    "PagedAttn":       "Block-based KV cache → near-zero memory fragmentation",
    "Cont Batching":   "Insert new requests mid-generation → GPU always saturated",
    
    # Distribution
    "FSDP":            "Shard params+grads+optimizer across GPUs → memory = total/N",
    "Tensor Parallel": "Split weight matrices across GPUs → needs NVLink",
    "Pipeline Parallel":"Split layers across nodes → pipeline bubble = (p-1)/(m+p-1)",
    
    # RAG & Agents
    "RAG":             "Retrieve external context → ground LLM generation",
    "HyDE":            "Embed hypothetical answer, not query → better distribution match",
    "Self-RAG":        "LLM decides when to retrieve + self-grades passage relevance",
    "CRAG":            "Grade retrieval quality → fallback to web if poor",
    "ReAct":           "Thought → Action → Observation loop → grounded reasoning",
    "RRF":             "Reciprocal Rank Fusion: score(d) = Σ 1/(k+rank) — no score normalization",
    
    # Metrics
    "BLEU":            "N-gram precision + brevity penalty — translation quality",
    "ROUGE":           "N-gram recall — summarization quality",
    "BERTScore":       "Contextual embedding similarity — semantic not lexical",
    "ECE":             "Expected Calibration Error — confidence ≠ actual accuracy gap",
    "TTFT":            "Time to First Token — prefill latency — UX metric",
    "TPOT":            "Time Per Output Token — decode latency — streaming metric",
    
    # Production
    "Canary Deploy":   "0→1→5→25→100% with automated quality gates at each step",
    "Data Flywheel":   "Feedback → labels → training → better model → more data",
    "PSI":             "Population Stability Index — detects distribution shift",
    "Prompt Injection":"User input overrides system instructions — filter + sanitize",
}
```

---

*This reference covers every concept tested at Senior → Architect level. Good luck.*
