# NLP Master Guide — End-to-End Reference for Interviews & Production

[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)
[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/downloads/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.0+-ee4c2c.svg)](https://pytorch.org/)
[![Transformers](https://img.shields.io/badge/🤗%20Transformers-4.35+-orange.svg)](https://huggingface.co/transformers/)
[![PRs Welcome](https://img.shields.io/badge/PRs-welcome-brightgreen.svg)](CONTRIBUTING.md)
[![Maintenance](https://img.shields.io/badge/Maintained%3F-yes-green.svg)](https://github.com/yourusername/NLP_Master_Guide/graphs/commit-activity)

> **Audience:** ML Engineers → Senior Engineers → AI Architects  
> **Level:** Fundamentals through Architect-grade production systems  
> **Goal:** Deep intuition + hands-on implementation + production system design + interview mastery

**A comprehensive, production-ready guide covering 15 modules from text preprocessing to distributed LLM serving.** This repository contains fully working Python implementations, mathematical foundations, system design patterns, and 100+ interview questions specifically designed for ML Engineer, Senior/Staff Engineer, and AI Architect roles at top tech companies.

**What makes this different:**
- ✅ **Fully runnable code** — Every example is tested and executable
- 🎯 **Interview-focused** — Quick revision summaries and flashpoints in every module
- 🏗️ **Production-grade** — Real system design patterns, not toy examples
- 🚀 **Architect-level content** — Modules 12-15 cover advanced topics (KV cache, Flash Attention, vLLM, RAG, Multi-agent systems)
- 📊 **Complete coverage** — From tokenization to distributed training to LLM serving
- 🔬 **Mathematical rigor** — Derivations and intuition for all key algorithms

---

## What This Guide Covers

A 15-module progressive learning path from raw text preprocessing to distributed LLM serving. Every module includes **concept explanations**, **mathematical foundations**, **fully working Python code**, **trade-off analysis**, and **interview-ready summaries**. Modules 12–15 are specifically targeted at **Senior / Staff / Architect** level interviews.

---

## Table of Contents

### Foundations (Modules 01–03)
| # | Module | Key Topics |
|---|--------|-----------|
| 01 | [Text Preprocessing](./01_text_preprocessing.md) | Tokenization, Stemming, Lemmatization, Normalization, Stopwords |
| 02 | [Feature Engineering](./02_feature_engineering.md) | Bag of Words, TF-IDF, N-grams, Co-occurrence Matrices, PPMI |
| 03 | [Word Embeddings](./03_word_embeddings.md) | Word2Vec (from scratch), GloVe, FastText, SBERT, Visualization |

### Core Deep Learning (Modules 04–06)
| # | Module | Key Topics |
|---|--------|-----------|
| 04 | [Sequence Models](./04_sequence_models.md) | RNN, LSTM (gate math), GRU, BiLSTM, Seq2Seq, Training Loop |
| 05 | [Attention Mechanisms](./05_attention_mechanisms.md) | Bahdanau, Luong, Scaled Dot-Product, Multi-Head, Causal Mask |
| 06 | [Transformers](./06_transformers.md) | Full Architecture, BERT/GPT/T5, RoPE, SwiGLU, GQA, Modern LLMs |

### Applied NLP (Modules 07–08)
| # | Module | Key Topics |
|---|--------|-----------|
| 07 | [Fine-Tuning](./07_fine_tuning.md) | Full Fine-tune, LoRA (from scratch), QLoRA, PEFT, SFT, RLHF/DPO |
| 08 | [NLP Tasks](./08_nlp_tasks.md) | Classification, NER (BIO alignment), POS, Extractive QA, RAG basics, Summarization, MT |

### Production Systems (Modules 09–11)
| # | Module | Key Topics |
|---|--------|-----------|
| 09 | [System Design](./09_system_design.md) | FastAPI serving, Dynamic batching, Kafka streams, Case studies, Cost analysis |
| 10 | [Evaluation & Optimization](./10_evaluation_optimization.md) | All metrics, BLEU/ROUGE/BERTScore, Error analysis, Optuna HPO, Fairness/WEAT |
| 11 | [Production Readiness](./11_production_readiness.md) | Project structure, Test suites, CI/CD YAML, Dockerfile, Quantization, Distillation, Drift |

### Architect Level (Modules 12–15) ⭐
| # | Module | Key Topics |
|---|--------|-----------|
| 12 | [Advanced LLM Internals](./12_advanced_llm_internals.md) | **KV Cache memory math**, **Flash Attention tiling**, **Speculative Decoding**, **MoE routing**, GQA, PagedAttention, Continuous Batching, Roofline model |
| 13 | [RAG & Agentic Systems](./13_rag_and_agentic_systems.md) | Semantic chunking, Hybrid search+RRF, Cross-encoder reranking, **HyDE**, **Self-RAG**, **CRAG**, **ReAct**, Multi-agent, Safety guardrails, RAGAS evaluation |
| 14 | [Distributed Training & Inference](./14_distributed_training_inference.md) | **TP/PP/DP/FSDP** with code, **vLLM deep dive**, TRT-LLM, Gradient checkpointing, TTFT/TPOT metrics, Prometheus monitoring |
| 15 | [Architect Interview Playbook](./15_architect_interview_playbook.md) | **SCALE framework**, System design templates, **60+ Q&A**, Cost optimization, Safety red-teaming, Zero-downtime deployment, Data flywheel, One-liner cheat sheet |

---

## Learning Paths

### Path 1: ML Engineer Interviews (2–3 weeks)
```
Week 1: Modules 01 → 02 → 03 → 04
Week 2: Modules 05 → 06 → 07 → 08
Week 3: Modules 09 → 10 → 11
Focus: Quick Revision Summaries + Interview Flashpoints in each module
```

### Path 2: Senior / Staff Engineer Interviews (3–4 weeks)
```
Week 1: Skim 01-03 (review) → Deep dive 04-06
Week 2: Deep dive 07-08 → System Design 09-11
Week 3: Architect modules 12-14
Week 4: Playbook 15 → Mock interviews → Revise weak areas
```

### Path 3: AI Architect / Principal Engineer (4–5 weeks)
```
Week 1: Review 01-08 (Quick Revision Summaries only)
Week 2: Deep dive 09-11 (implement case studies)
Week 3: Deep dive 12 (implement KV cache, Flash Attention, Speculative Decoding)
Week 4: Deep dive 13-14 (build RAG system, configure vLLM)
Week 5: Intensive on Module 15 (practice all design templates under time pressure)
```

### Path 4: Quick Revision (1 week before interview)
```
Day 1: Modules 01-03 Quick Revision Summaries
Day 2: Modules 04-06 Flashpoints + comparison tables
Day 3: Modules 07-08 implementation patterns
Day 4: Module 09 system design templates + Module 10 metrics
Day 5: Modules 12-13 Architect Flashpoints
Day 6: Module 15 — all Q&A + one-liner cheat sheet
Day 7: Rest + light review of weakest areas
```

---

## Installation

```bash
# Core NLP
pip install nltk spacy transformers datasets torch scikit-learn
pip install gensim sentence-transformers evaluate rouge-score

# Production serving
pip install fastapi uvicorn pydantic httpx prometheus-client

# Experiment tracking & optimization
pip install mlflow optuna wandb

# LLM ecosystem
pip install peft trl bitsandbytes accelerate
pip install langchain openai vllm  # optional (large)

# Download spaCy model
python -m spacy download en_core_web_sm
```

---

## Full NLP System Architecture

```
Raw Text
   │
   ▼
┌─────────────────────────────────────────────────┐
│              PREPROCESSING LAYER                 │
│  Cleaning → Tokenization → Normalization        │
│  Stemming/Lemmatization → Stopword Removal      │
└─────────────────────┬───────────────────────────┘
                      │
                      ▼
┌─────────────────────────────────────────────────┐
│             REPRESENTATION LAYER                 │
│  BoW / TF-IDF → Word Embeddings → Contextual   │
│  Embeddings (BERT, GPT) → Sentence Embeddings   │
└─────────────────────┬───────────────────────────┘
                      │
                      ▼
┌─────────────────────────────────────────────────┐
│               MODELING LAYER                     │
│  Classical ML → RNN/LSTM → Transformers         │
│  Fine-tuned LLMs → RAG → Agentic Systems        │
└─────────────────────┬───────────────────────────┘
                      │
                      ▼
┌─────────────────────────────────────────────────┐
│              EVALUATION LAYER                    │
│  Task Metrics → LLM-as-Judge → Error Analysis   │
│  Faithfulness → Fairness → A/B Testing          │
└─────────────────────┬───────────────────────────┘
                      │
                      ▼
┌─────────────────────────────────────────────────┐
│           PRODUCTION SERVING LAYER               │
│  vLLM / TRT-LLM → KV Cache → Paged Attention   │
│  Continuous Batching → FSDP Training            │
│  CI/CD → Drift Detection → Data Flywheel        │
└─────────────────────────────────────────────────┘
```

---

## Key Paradigm Shifts in NLP (Timeline)

| Era | Approach | Representative Technique |
|-----|----------|--------------------------|
| Pre-2013 | Rule-based + Statistical | TF-IDF, HMM, CRF |
| 2013–2017 | Neural + Distributional | Word2Vec, GloVe, LSTM |
| 2017–2019 | Attention + Transformers | Transformer, ELMo, BERT |
| 2019–2022 | Large Pre-trained Models | GPT-2/3, RoBERTa, T5 |
| 2022–2024 | Foundation Models + PEFT | GPT-4, LLaMA, LoRA, RAG |
| 2024–Now | Agents + MoE + Efficiency | Mixtral, Llama-3, Speculative Decoding, vLLM |

---

## Architect-Level Concept One-Liners (Module 15 Preview)

```
KV Cache:          "Store K,V per layer → decode is O(n·d) not O(n²·d)"
Flash Attention:   "Tile attention in SRAM → never write n×n matrix to HBM → 4× speedup"
Speculative Dec:   "Draft fast, verify parallel → 2-4× decode speedup, lossless"
MoE:               "Route to top-K of E experts → large param count, small compute cost"
GQA:               "Share KV heads across Q groups → 8× KV cache memory reduction"
PagedAttention:    "Block-based KV cache → near-zero fragmentation → 5-10× throughput"
Cont. Batching:    "Insert new requests mid-generation → GPU always saturated"
FSDP (ZeRO-3):    "Shard params+grads+optimizer → memory scales 1/N with num_GPUs"
LoRA:              "ΔW ≈ BA (low-rank); B=0 init → starts identical to pretrained"
RLHF:              "Human rankings → reward model → PPO optimization with KL penalty"
DPO:               "Direct preference optimization → no reward model, simpler than RLHF"
Self-RAG:          "LLM decides when to retrieve + self-evaluates passage relevance"
ReAct:             "Thought→Action→Observation loop → LLM reasoning + tool use"
TTFT:              "Time to First Token — UX metric for interactive applications"
TPOT:              "Time Per Output Token — streaming smoothness metric"
```

---

## Quick Concept Map

```
Modern AI Engineering
│
├── NLP Fundamentals (Modules 01-03)
│   └── Text → Features → Embeddings
│
├── Deep Learning (Modules 04-06)
│   └── Sequences → Attention → Transformers
│
├── Applied NLP (Modules 07-08)
│   └── Fine-tuning → Task implementations
│
├── Production Systems (Modules 09-11)
│   └── Serving → Evaluation → CI/CD
│
└── Architect Expertise (Modules 12-15)
    ├── LLM Internals (KV cache, Flash Attn, MoE, Spec. Dec.)
    ├── RAG + Agents (Self-RAG, CRAG, ReAct, Multi-agent)
    ├── Distributed Systems (FSDP, vLLM, TRT-LLM, Monitoring)
    └── Interview Playbook (60+ Q&A, Templates, Cost, Safety)
```

---

*15 modules | ~600KB content | Python 3.10+ compatible | Updated for 2025 LLM landscape*
