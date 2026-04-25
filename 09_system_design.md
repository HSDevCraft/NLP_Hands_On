# Module 09 — NLP System Design & Architecture

> **Prerequisites:** Modules 01-08  
> **Leads to:** Evaluation & Optimization (Module 10)  
> **Interview Weight:** ⭐⭐⭐⭐⭐ (Senior roles — most discriminating topic)

---

## System Design Interview Framework

When asked to design an NLP system, follow this structure:

```
1. Clarify requirements (2-3 min)
   ├── Functional: What does it do?
   ├── Scale: QPS, data volume, latency SLA
   └── Constraints: Budget, team size, privacy

2. High-level design (5 min)
   └── Draw end-to-end pipeline blocks

3. Deep-dive components (15 min)
   ├── Model choice + justification
   ├── Data pipeline
   └── Serving architecture

4. Trade-offs & bottlenecks (5 min)
   └── Latency vs accuracy, cost vs scale

5. Monitoring & iteration (3 min)
   └── How to detect failures + improve
```

---

## 1. End-to-End NLP Pipeline Architecture

```
┌────────────────────────────────────────────────────────────────────────┐
│                        FULL NLP SYSTEM ARCHITECTURE                     │
├────────────────────────────────────────────────────────────────────────┤
│                                                                         │
│  DATA LAYER              │  MODELING LAYER        │  SERVING LAYER      │
│                          │                        │                      │
│  ┌─────────────┐         │  ┌─────────────────┐  │  ┌────────────────┐ │
│  │ Data Sources │         │  │  Feature Store  │  │  │   REST API     │ │
│  │  • Databases │─────────►  │  (Feast/Redis)  │  │  │  (FastAPI)     │ │
│  │  • Streams   │         │  └────────┬────────┘  │  └───────┬────────┘ │
│  │  • Files     │         │           │           │          │          │
│  └──────┬──────┘         │  ┌────────▼────────┐  │  ┌───────▼────────┐ │
│         │                │  │  Model Registry │  │  │  Model Server  │ │
│  ┌──────▼──────┐         │  │   (MLflow)      │  │  │ (TorchServe/   │ │
│  │  Ingestion   │         │  └────────┬────────┘  │  │  Triton)       │ │
│  │  Pipeline    │─────────►           │           │  └───────┬────────┘ │
│  │  (Kafka/     │         │  ┌────────▼────────┐  │          │          │
│  │   Airflow)   │         │  │  Training Jobs  │  │  ┌───────▼────────┐ │
│  └──────┬──────┘         │  │  (Ray/SageMaker)│  │  │  Load Balancer │ │
│         │                │  └─────────────────┘  │  │  + Auto-scale  │ │
│  ┌──────▼──────┐         │                        │  └───────┬────────┘ │
│  │ Preprocessing│         │                        │          │          │
│  │  Pipeline   │         │                        │  ┌───────▼────────┐ │
│  └──────┬──────┘         │                        │  │    Clients      │ │
│         │                │                        │  │  (Web/Mobile)  │ │
│  ┌──────▼──────┐         │                        │  └────────────────┘ │
│  │  Data Lake   │         │                        │                      │
│  │  (S3/GCS)    │         │                        │                      │
│  └─────────────┘         │                        │                      │
├────────────────────────────────────────────────────────────────────────┤
│  MONITORING LAYER: Prometheus + Grafana | DataDog | Evidently           │
│  LOGGING: ELK Stack | Splunk | CloudWatch                               │
│  CI/CD: GitHub Actions → SageMaker Pipelines → Production              │
└────────────────────────────────────────────────────────────────────────┘
```

---

## 2. Real-Time NLP API Design

### FastAPI Production Server

```python
import asyncio
import time
import uuid
import logging
from contextlib import asynccontextmanager
from typing import List, Optional, Dict, Any
from pydantic import BaseModel, Field, validator
import torch
from transformers import AutoTokenizer, AutoModelForSequenceClassification
from fastapi import FastAPI, HTTPException, BackgroundTasks, Depends
from fastapi.middleware.cors import CORSMiddleware
import uvicorn
from functools import lru_cache
import threading
import queue


# ── Request/Response Models ──────────────────────────────────
class ClassificationRequest(BaseModel):
    texts: List[str] = Field(..., min_items=1, max_items=64)
    model_version: Optional[str] = "v1"
    
    @validator('texts')
    def validate_text_lengths(cls, texts):
        for text in texts:
            if len(text) > 10000:
                raise ValueError("Text too long (max 10,000 chars)")
            if not text.strip():
                raise ValueError("Empty text not allowed")
        return texts


class PredictionResult(BaseModel):
    text: str
    label: str
    confidence: float
    probabilities: Dict[str, float]


class ClassificationResponse(BaseModel):
    request_id: str
    model_version: str
    predictions: List[PredictionResult]
    latency_ms: float


class HealthResponse(BaseModel):
    status: str
    model_loaded: bool
    device: str
    uptime_seconds: float


# ── Model Manager ────────────────────────────────────────────
class ModelManager:
    """
    Thread-safe model manager.
    - Singleton pattern
    - Lazy loading
    - Batch inference optimization
    - Model versioning support
    """
    
    _instance = None
    _lock = threading.Lock()
    
    def __new__(cls):
        if cls._instance is None:
            with cls._lock:
                if cls._instance is None:
                    cls._instance = super().__new__(cls)
        return cls._instance
    
    def __init__(self):
        if hasattr(self, '_initialized'):
            return
        self._initialized = True
        self.models = {}
        self.tokenizers = {}
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.start_time = time.time()
        
        self.label_map = {0: "negative", 1: "neutral", 2: "positive"}
        self.logger = logging.getLogger(__name__)
    
    def load_model(self, model_name: str = "distilbert-base-uncased-finetuned-sst-2-english",
                   version: str = "v1"):
        """Load and cache model."""
        if version not in self.models:
            self.logger.info(f"Loading model {model_name} (version={version})")
            
            tokenizer = AutoTokenizer.from_pretrained(model_name)
            model = AutoModelForSequenceClassification.from_pretrained(model_name)
            model = model.to(self.device)
            model.eval()
            
            # Optimize with torch.compile (PyTorch 2.0+)
            # model = torch.compile(model, mode="reduce-overhead")
            
            self.tokenizers[version] = tokenizer
            self.models[version] = model
            
            self.logger.info(f"Model loaded. Device: {self.device}")
    
    @torch.inference_mode()
    def predict_batch(self, texts: List[str], version: str = "v1",
                      max_length: int = 512) -> List[Dict]:
        """
        Batch inference with automatic mixed precision.
        """
        if version not in self.models:
            raise RuntimeError(f"Model version {version} not loaded")
        
        tokenizer = self.tokenizers[version]
        model = self.models[version]
        
        # Tokenize batch
        inputs = tokenizer(
            texts,
            max_length=max_length,
            padding=True,
            truncation=True,
            return_tensors="pt"
        )
        inputs = {k: v.to(self.device) for k, v in inputs.items()}
        
        # Inference with AMP
        with torch.cuda.amp.autocast(
            enabled=self.device.type == 'cuda'
        ):
            outputs = model(**inputs)
        
        probs = torch.softmax(outputs.logits, dim=-1).cpu().numpy()
        
        results = []
        for i, text in enumerate(texts):
            pred_class = int(probs[i].argmax())
            num_labels = model.config.num_labels
            results.append({
                "text": text,
                "label": model.config.id2label.get(pred_class, str(pred_class)),
                "confidence": float(probs[i].max()),
                "probabilities": {
                    model.config.id2label.get(j, str(j)): float(probs[i][j])
                    for j in range(num_labels)
                }
            })
        
        return results


# ── Application Setup ────────────────────────────────────────
manager = ModelManager()


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Load models on startup, cleanup on shutdown."""
    manager.load_model(version="v1")
    logging.info("NLP API ready")
    yield
    logging.info("Shutting down")


app = FastAPI(
    title="NLP Classification API",
    description="Production-grade text classification service",
    version="1.0.0",
    lifespan=lifespan
)

# CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# ── Endpoints ────────────────────────────────────────────────
@app.get("/health", response_model=HealthResponse)
async def health_check():
    return HealthResponse(
        status="healthy",
        model_loaded=bool(manager.models),
        device=str(manager.device),
        uptime_seconds=time.time() - manager.start_time
    )


@app.post("/classify", response_model=ClassificationResponse)
async def classify(request: ClassificationRequest):
    """
    Classify a batch of texts.
    
    Rate limiting, auth, and input validation handled by middleware.
    """
    request_id = str(uuid.uuid4())
    start_time = time.perf_counter()
    
    try:
        predictions_raw = manager.predict_batch(
            request.texts, 
            version=request.model_version
        )
    except RuntimeError as e:
        raise HTTPException(status_code=503, detail=str(e))
    except Exception as e:
        logging.exception(f"Inference error for request {request_id}")
        raise HTTPException(status_code=500, detail="Inference failed")
    
    latency_ms = (time.perf_counter() - start_time) * 1000
    
    return ClassificationResponse(
        request_id=request_id,
        model_version=request.model_version,
        predictions=[PredictionResult(**p) for p in predictions_raw],
        latency_ms=round(latency_ms, 2)
    )


@app.post("/classify/async")
async def classify_async(request: ClassificationRequest, 
                          background_tasks: BackgroundTasks):
    """
    Async endpoint for large batches.
    Returns job_id immediately; client polls /job/{job_id} for result.
    """
    job_id = str(uuid.uuid4())
    background_tasks.add_task(
        _process_async_job, job_id, request.texts, request.model_version
    )
    return {"job_id": job_id, "status": "queued"}


async def _process_async_job(job_id: str, texts: List[str], version: str):
    """Background job processing."""
    try:
        results = manager.predict_batch(texts, version=version)
        # Store result in Redis/DB for client to poll
        # await redis.set(f"job:{job_id}", json.dumps(results), ex=3600)
        logging.info(f"Job {job_id} completed: {len(texts)} texts processed")
    except Exception as e:
        logging.exception(f"Job {job_id} failed: {e}")


# ── Startup ───────────────────────────────────────────────────
if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    uvicorn.run(
        "main:app",
        host="0.0.0.0",
        port=8000,
        workers=1,          # Single worker for GPU (GPU not shared across processes)
        reload=False,       # Disable in production
        access_log=True
    )
```

---

## 3. Scalable Batch Processing Architecture

```python
import asyncio
from concurrent.futures import ThreadPoolExecutor, ProcessPoolExecutor
from dataclasses import dataclass
from typing import Iterator
import queue
import threading


# ── Dynamic Batching ─────────────────────────────────────────
class DynamicBatcher:
    """
    Collects individual inference requests and groups them into batches.
    
    Problem: Individual requests waste GPU throughput.
    Solution: Wait up to max_wait_ms, batch up to max_batch_size requests.
    
    Latency vs Throughput trade-off:
    - Small max_batch: Low latency, low throughput
    - Large max_batch: Higher latency, high throughput
    """
    
    def __init__(self, model_fn,
                 max_batch_size: int = 32,
                 max_wait_ms: float = 50.0):
        self.model_fn = model_fn
        self.max_batch_size = max_batch_size
        self.max_wait_ms = max_wait_ms / 1000.0  # Convert to seconds
        
        self.request_queue = queue.Queue()
        self.results: Dict[str, asyncio.Future] = {}
        self._lock = threading.Lock()
        
        # Start the batch processing thread
        self.batch_thread = threading.Thread(
            target=self._process_loop, daemon=True
        )
        self.batch_thread.start()
    
    def predict(self, text: str) -> Dict:
        """
        Submit a prediction request.
        Blocks until the batch is processed.
        """
        request_id = str(uuid.uuid4())
        result_future = {"event": threading.Event(), "result": None}
        
        self.request_queue.put((request_id, text, result_future))
        result_future["event"].wait(timeout=30.0)
        
        return result_future["result"]
    
    def _process_loop(self):
        """Main batch processing loop."""
        while True:
            batch = []
            deadline = time.time() + self.max_wait_ms
            
            # Collect up to max_batch_size requests or wait for deadline
            while len(batch) < self.max_batch_size:
                timeout = max(0, deadline - time.time())
                try:
                    item = self.request_queue.get(timeout=timeout)
                    batch.append(item)
                except queue.Empty:
                    break  # Deadline reached
            
            if not batch:
                continue
            
            # Process batch
            request_ids = [b[0] for b in batch]
            texts = [b[1] for b in batch]
            futures = [b[2] for b in batch]
            
            try:
                results = self.model_fn(texts)
                for future, result in zip(futures, results):
                    future["result"] = result
                    future["event"].set()
            except Exception as e:
                error_result = {"error": str(e)}
                for future in futures:
                    future["result"] = error_result
                    future["event"].set()


# ── Kafka-based Streaming Pipeline ───────────────────────────
def design_streaming_pipeline():
    """
    Streaming NLP pipeline design for high-throughput scenarios.
    
    Use case: Real-time sentiment analysis on Twitter stream,
              Content moderation on user posts, etc.
    
    Architecture:
    
    Twitter API → Kafka Topic (raw_tweets)
                      ↓
              Kafka Consumer Group
              (preprocessing workers)
                      ↓
              Kafka Topic (clean_tweets)
                      ↓
              NLP Model Workers
              (GPU inference)
                      ↓
              Kafka Topic (predictions)
                      ↓
              Consumers:
              - Elasticsearch (search)
              - PostgreSQL (storage)
              - Grafana (dashboard)
              - Alert system
    """
    print("""
Streaming Pipeline Configuration:
  
  Input rate:      10,000 tweets/second
  Preprocessing:   5 worker nodes (CPU)
  NLP inference:   4 GPU workers (2× A10G each)
  Output rate:     10,000 predictions/second
  
  Kafka partitions: 32 (for parallelism)
  Consumer groups:  preprocessing=5, inference=4
  
  Latency budget:
    Preprocessing:  5ms
    Kafka transit:  10ms
    GPU inference:  20ms (batch_size=64)
    Total:          ~35ms p99
  
  Throughput:
    Per GPU batch:  64 texts × 50 batches/sec = 3,200/sec
    4 GPU workers:  12,800/sec (headroom for spikes)
    """)
```

---

## 4. System Design Case Studies

### Case Study 1: Sentiment Analysis for E-Commerce

**Requirements:**
- 1M product reviews per day
- Real-time sentiment for new reviews (<100ms)
- Historical analysis (batch)
- Multiple languages (top 10)

```
Architecture Decision:
─────────────────────────────────────────────────────
Requirement          Choice              Why
─────────────────────────────────────────────────────
Multilingual         XLM-RoBERTa        Handles 100 languages
Real-time (<100ms)   DistilBERT         2× faster than BERT
Batch (1M/day)       BERT-base          More accurate for batch
Serving              FastAPI + Redis     Cache frequent queries
Infrastructure       AWS SageMaker       Managed scaling
─────────────────────────────────────────────────────

Pipeline:
New Review → API Gateway → Lambda (validation) 
          → SQS → ECS Task (DistilBERT) → DynamoDB
          → S3 (raw) → Batch job (nightly) → Redshift
```

### Case Study 2: Intelligent Document Search

**Requirements:**
- 10M legal documents
- Semantic search (not keyword)
- Sub-second latency
- Fine-grained access control

```
Architecture:
──────────────────────────────────────────────────────
Component           Technology          Notes
──────────────────────────────────────────────────────
Embedding Model     all-mpnet-base-v2  768-dim, strong semantic
Vector Store        Pinecone/Weaviate   Approximate Nearest Neighbor
Sparse Index        Elasticsearch      Keyword fallback (hybrid)
Query Expansion     T5 (fine-tuned)    Improve query coverage
Re-ranking          CrossEncoder       Precision over recall
Caching             Redis              Hot queries cache
Auth                JWT + row-level    Document ACL
──────────────────────────────────────────────────────

Search Flow:
Query → [Query Expansion] → Embed → ANN Search (top-100)
     → [Keyword Search] → Merge (RRF fusion) → Re-rank → top-10
     → Access Control Filter → Return results
     
Latency breakdown:
  Query embedding:    10ms
  ANN search:         15ms
  Keyword search:     20ms (parallel)
  Re-ranking:         30ms
  ACL filter:         5ms
  Total:              ~80ms p99
```

### Case Study 3: Real-time Content Moderation

```python
class ContentModerationSystem:
    """
    Design: Real-time content moderation for a social platform.
    
    Requirements:
    - 50M posts/day (580/second average, 10K/sec peak)
    - Decision in <200ms
    - Categories: toxicity, spam, NSFW, hate speech, misinformation
    - Multi-modal: text + images
    - Human review queue for borderline cases
    
    Architecture:
    
    Post → Input Validation
         → [Fast Heuristics] → BLOCK (regex, keyword blacklist)
         → [ML Ensemble]:
              ├── Text Classifier (DistilBERT-toxicity) 
              ├── Spam Detector (LightGBM + TF-IDF)
              └── Entity Check (NER → verify claims)
         → Decision Engine:
              ├── Score > 0.9: Auto-block
              ├── Score 0.5-0.9: Human review queue
              └── Score < 0.5: Auto-approve
         → Action: Block / Queue / Approve
         → Feedback Loop: Human decisions → Retraining queue
    """
    
    THRESHOLDS = {
        "auto_block": 0.90,
        "human_review": 0.50,
        "auto_approve": 0.50   # Below this → approve
    }
    
    def __init__(self):
        # Fast path: heuristics (no ML)
        self.keyword_blacklist = self._load_blacklist()
        
        # ML models (in order of speed)
        # self.fast_classifier = ...  # DistilBERT quantized INT8
        # self.spam_detector = ...    # LightGBM (CPU, very fast)
        # self.ensemble_model = ...   # More models for ambiguous cases
    
    def _load_blacklist(self) -> set:
        return {"explicit_word_1", "explicit_word_2"}
    
    def moderate(self, text: str, user_id: str) -> dict:
        """
        Tiered moderation:
        Fast → Slow (stop early if confident)
        """
        # Tier 1: Heuristics (< 1ms)
        if self._heuristic_block(text):
            return {"decision": "block", "reason": "heuristic", 
                    "confidence": 1.0, "latency_ms": 0.5}
        
        # Tier 2: Fast ML model (< 20ms)
        fast_score = self._fast_classify(text)
        if fast_score > 0.95 or fast_score < 0.2:
            decision = "block" if fast_score > 0.95 else "approve"
            return {"decision": decision, "score": fast_score,
                    "reason": "fast_model", "latency_ms": 20}
        
        # Tier 3: Full ensemble (< 150ms)
        full_score = self._ensemble_classify(text)
        decision = self._make_decision(full_score)
        
        return {
            "decision": decision,
            "score": full_score,
            "reason": "ensemble",
            "requires_human_review": decision == "review"
        }
    
    def _heuristic_block(self, text: str) -> bool:
        text_lower = text.lower()
        return any(word in text_lower for word in self.keyword_blacklist)
    
    def _fast_classify(self, text: str) -> float:
        # Placeholder for quantized DistilBERT
        return 0.5
    
    def _ensemble_classify(self, text: str) -> float:
        # Placeholder for ensemble
        return 0.5
    
    def _make_decision(self, score: float) -> str:
        if score >= self.THRESHOLDS["auto_block"]:
            return "block"
        elif score >= self.THRESHOLDS["human_review"]:
            return "review"
        else:
            return "approve"
```

---

## 5. Latency Optimization Strategies

```python
import torch
import torch.nn as nn


class InferenceOptimizer:
    """
    Comprehensive guide to NLP inference optimization.
    """
    
    @staticmethod
    def quantize_model_int8(model: nn.Module) -> nn.Module:
        """
        INT8 dynamic quantization.
        - Weights stored as INT8, computed in INT8/FP32
        - 4× smaller model, 2-4× faster on CPU
        - Minimal accuracy loss (<1%)
        - Best for: CPU inference, edge deployment
        """
        quantized = torch.quantization.quantize_dynamic(
            model,
            {nn.Linear},    # Quantize linear layers only
            dtype=torch.qint8
        )
        return quantized
    
    @staticmethod
    def quantize_model_int4(model, tokenizer, 
                             calibration_texts: list) -> nn.Module:
        """
        INT4 quantization with calibration (GPTQ/AWQ).
        
        GPTQ: Group-wise Post-Training Quantization
        - Quantize layer by layer, minimizing output error
        - Requires calibration data (few hundred samples)
        - 4× smaller, good quality
        
        AWQ: Activation-aware Weight Quantization  
        - Protects salient weights (identified by activation magnitude)
        - Better quality than GPTQ for same bit-width
        """
        # Using bitsandbytes for quick int4
        from transformers import BitsAndBytesConfig
        
        config = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_compute_dtype=torch.bfloat16,
            bnb_4bit_quant_type="nf4"
        )
        return config
    
    @staticmethod
    def export_to_onnx(model: nn.Module, 
                        tokenizer,
                        output_path: str = "model.onnx",
                        seq_len: int = 128):
        """
        Export to ONNX for cross-platform deployment.
        
        Benefits:
        - Run on any hardware (CPU, GPU, mobile, edge)
        - Use ONNX Runtime (faster than PyTorch on CPU)
        - TensorRT optimization on NVIDIA GPUs
        """
        model.eval()
        
        # Dummy input for tracing
        dummy_input = tokenizer(
            "Sample text for ONNX export",
            max_length=seq_len,
            padding="max_length",
            return_tensors="pt"
        )
        
        torch.onnx.export(
            model,
            (dummy_input["input_ids"], dummy_input["attention_mask"]),
            output_path,
            opset_version=14,
            input_names=["input_ids", "attention_mask"],
            output_names=["logits"],
            dynamic_axes={
                "input_ids": {0: "batch_size", 1: "seq_len"},
                "attention_mask": {0: "batch_size", 1: "seq_len"},
                "logits": {0: "batch_size"}
            }
        )
        print(f"Model exported to {output_path}")
    
    @staticmethod
    def optimize_with_onnxruntime(onnx_path: str, texts: list, 
                                   tokenizer):
        """
        Inference with ONNX Runtime — 2-4× faster than PyTorch on CPU.
        """
        import onnxruntime as ort
        import numpy as np
        
        # Create inference session with optimizations
        session_options = ort.SessionOptions()
        session_options.graph_optimization_level = (
            ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        )
        session_options.intra_op_num_threads = 4  # CPU threads
        
        sess = ort.InferenceSession(
            onnx_path,
            session_options,
            providers=['CUDAExecutionProvider', 'CPUExecutionProvider']
        )
        
        # Tokenize
        inputs = tokenizer(
            texts, max_length=128, padding=True, 
            truncation=True, return_tensors="np"
        )
        
        # Run inference
        outputs = sess.run(
            ["logits"],
            {
                "input_ids": inputs["input_ids"].astype(np.int64),
                "attention_mask": inputs["attention_mask"].astype(np.int64)
            }
        )
        
        return outputs[0]
    
    @staticmethod
    def model_distillation_setup():
        """
        Knowledge Distillation for smaller, faster models.
        
        Teacher model (large, accurate) → teaches → Student model (small, fast)
        
        Distillation loss:
        L = α × L_task + (1-α) × L_distill
        
        L_task:    CrossEntropy(student_logits, true_labels)
        L_distill: KL_divergence(
                     softmax(student_logits / T),
                     softmax(teacher_logits / T)
                   )
        
        T = temperature: Higher T = softer distributions = more info transfer
        α = mix ratio: 0.5 works well in practice
        
        Examples:
        - DistilBERT: 6L BERT distilled from 12L BERT (40% smaller, 97% quality)
        - TinyBERT: 4L BERT distilled from BERT (7.5× smaller, 96.7% quality)
        """
        pass


class LatencyBudgetAnalysis:
    """Framework for analyzing and optimizing inference latency."""
    
    LATENCY_TARGETS = {
        "interactive": 100,   # ms — search, chatbot
        "real_time": 500,     # ms — content moderation
        "near_real_time": 2000,  # ms — batch API
        "batch": float('inf')    # No strict requirement
    }
    
    OPTIMIZATION_IMPACT = {
        "GPU vs CPU": "10-50× speedup",
        "Batch size 1→32": "8-15× throughput",
        "INT8 quantization": "2-4× speedup on CPU",
        "INT4 quantization": "3-6× speedup",
        "ONNX Runtime": "1.5-4× speedup on CPU",
        "TensorRT": "3-8× speedup on NVIDIA GPU",
        "Flash Attention": "2-4× speedup on long sequences",
        "Model distillation": "2-10× smaller + faster",
        "Caching": "100× for repeated queries",
        "Mixed precision": "1.5-2× throughput on GPU"
    }
    
    def print_optimization_guide(self, target_latency_ms: float):
        print(f"\n=== Optimization Guide for {target_latency_ms}ms target ===")
        print("\nRecommended optimizations (by impact):")
        
        recommendations = []
        if target_latency_ms < 50:
            recommendations = [
                "1. Move to GPU (if not already)",
                "2. Use DistilBERT/MiniLM instead of BERT",
                "3. Enable INT8 quantization",
                "4. Use dynamic batching",
                "5. Pre-cache embeddings for static queries",
                "6. Enable Flash Attention",
            ]
        elif target_latency_ms < 200:
            recommendations = [
                "1. GPU inference",
                "2. Batch size optimization (16-32)",
                "3. ONNX Runtime",
                "4. Smaller model (DistilBERT)",
            ]
        else:
            recommendations = [
                "1. Standard PyTorch inference is fine",
                "2. Consider CPU inference to save costs",
            ]
        
        for rec in recommendations:
            print(f"  {rec}")
```

---

## 6. Data Pipeline Design

```python
from dataclasses import dataclass
from typing import Generator
import hashlib


@dataclass 
class DataPipelineConfig:
    """Configuration for an NLP data pipeline."""
    
    # Ingestion
    batch_size: int = 1000
    num_workers: int = 4
    
    # Quality filtering  
    min_text_length: int = 10
    max_text_length: int = 10000
    language: str = "en"
    dedup_strategy: str = "exact"  # "exact", "near-dup", "none"
    
    # Preprocessing
    lowercase: bool = True
    remove_html: bool = True
    remove_urls: bool = True
    
    # Splits
    train_ratio: float = 0.80
    val_ratio: float = 0.10
    test_ratio: float = 0.10


class NLPDataPipeline:
    """
    Production data pipeline for NLP systems.
    
    Key responsibilities:
    1. Data ingestion (multiple sources)
    2. Quality filtering
    3. Near-deduplication
    4. Train/val/test splitting (reproducible)
    5. Versioning and lineage tracking
    """
    
    def __init__(self, config: DataPipelineConfig = None):
        self.config = config or DataPipelineConfig()
        self.seen_hashes = set()
    
    def compute_hash(self, text: str) -> str:
        """Compute hash for exact deduplication."""
        normalized = text.lower().strip()
        return hashlib.md5(normalized.encode()).hexdigest()
    
    def is_quality(self, text: str) -> tuple:
        """
        Quality filters — returns (is_valid, reason).
        Run BEFORE expensive ML processing.
        """
        if len(text) < self.config.min_text_length:
            return False, "too_short"
        
        if len(text) > self.config.max_text_length:
            return False, "too_long"
        
        # Language detection
        try:
            from langdetect import detect
            lang = detect(text)
            if lang != self.config.language:
                return False, f"wrong_language_{lang}"
        except Exception:
            pass
        
        # Check for boilerplate (ratio of unique words < 30%)
        words = text.lower().split()
        if len(set(words)) / max(len(words), 1) < 0.3:
            return False, "low_diversity"
        
        return True, "ok"
    
    def deduplicate(self, text: str) -> bool:
        """Returns True if text should be kept (not a duplicate)."""
        doc_hash = self.compute_hash(text)
        
        if doc_hash in self.seen_hashes:
            return False
        
        self.seen_hashes.add(doc_hash)
        return True
    
    def process_batch(self, texts: list) -> dict:
        """Process a batch with tracking."""
        filtered = {"kept": [], "stats": {
            "total": len(texts), 
            "too_short": 0, "too_long": 0,
            "wrong_language": 0, "duplicates": 0, 
            "low_diversity": 0, "kept": 0
        }}
        
        for text in texts:
            is_valid, reason = self.is_quality(text)
            
            if not is_valid:
                filtered["stats"][reason.split("_")[0] + 
                                  ("_" + reason.split("_")[1] 
                                   if len(reason.split("_")) > 1 
                                   else "")] = filtered["stats"].get(reason, 0) + 1
                continue
            
            if not self.deduplicate(text):
                filtered["stats"]["duplicates"] += 1
                continue
            
            filtered["kept"].append(text)
            filtered["stats"]["kept"] += 1
        
        return filtered
```

---

## 7. Model Selection Framework

### Decision Matrix

```
Given constraints: latency, accuracy, cost, data size, team expertise

STEP 1: Establish baseline
  → TF-IDF + Logistic Regression (always run this first!)
  
STEP 2: If baseline < target accuracy:
  data_size < 1K:  
    → Try: data augmentation, few-shot with GPT-4
  data_size 1K-10K:
    → Try: DistilBERT fine-tuning
  data_size > 10K:
    → Try: RoBERTa / DeBERTa-v3 fine-tuning

STEP 3: If latency is critical (<50ms):
  → Quantize (INT8)
  → Use smaller model (DistilBERT, MiniLM)
  → Consider caching

STEP 4: If cost is critical:
  → CPU inference + quantization
  → Smaller models
  → Caching for repeated queries

STEP 5: If multilingual:
  → XLM-RoBERTa (understanding)
  → mBART / NLLB (generation)
```

---

## 8. LLM-Specific Serving Architecture (Architect Level)

### TTFT vs TPOT — The Two LLM Latency Metrics

```
Time to First Token (TTFT):
  = Time from request received → first token streamed to user
  = Prefill phase duration + network overhead
  = O(prompt_length)  ← scales with input
  
  Why it matters: User stares at a blank screen until TTFT
  Target: < 500ms for chat, < 2s for complex tasks
  Fix if slow: Chunked prefill, dedicated prefill cluster, shorter prompts

Time Per Output Token (TPOT):
  = Time between successive tokens during streaming
  = Decode phase step duration  
  = O(model_size / GPU_bandwidth)  ← dominated by weight loading
  
  Why it matters: Perceived streaming smoothness
  Target: < 50ms (= 20 tokens/sec = comfortable reading speed)
  Fix if slow: Quantization (weights smaller → faster load), batch increase, GQA

Total Latency = TTFT + (num_output_tokens × TPOT)

Example:
  Llama-3-70B (FP16), A100, 500-token prompt, 200-token output:
  TTFT ≈ 500ms (prefill)
  TPOT ≈ 35ms per token
  Total ≈ 0.5 + 200×0.035 = 7.5 seconds  ← streaming makes this tolerable
```

```python
class LLMServingSLATracker:
    """
    Track TTFT and TPOT for SLA compliance.
    Production SLA example:
      TTFT p95 < 1.5s
      TPOT p50 < 50ms
      Availability > 99.9%
    """
    
    def __init__(self, ttft_p95_sla: float = 1.5,
                 tpot_p50_sla: float = 0.05):
        self.ttft_sla = ttft_p95_sla
        self.tpot_sla = tpot_p50_sla
        self.ttft_samples: list = []
        self.tpot_samples: list = []
    
    def record(self, ttft: float, tpot_values: list):
        self.ttft_samples.append(ttft)
        self.tpot_samples.extend(tpot_values)
    
    def sla_report(self) -> dict:
        import numpy as np
        ttft_arr = np.array(self.ttft_samples)
        tpot_arr = np.array(self.tpot_samples)
        
        ttft_p95 = float(np.percentile(ttft_arr, 95))
        tpot_p50 = float(np.percentile(tpot_arr, 50))
        
        return {
            "ttft_p50": float(np.percentile(ttft_arr, 50)),
            "ttft_p95": ttft_p95,
            "ttft_p99": float(np.percentile(ttft_arr, 99)),
            "tpot_p50": tpot_p50,
            "tpot_p95": float(np.percentile(tpot_arr, 95)),
            "ttft_sla_met": ttft_p95 <= self.ttft_sla,
            "tpot_sla_met": tpot_p50 <= self.tpot_sla,
        }
```

### Prompt Caching — High-Impact, Often Overlooked

```python
class PromptCacheLayer:
    """
    Prompt prefix caching — cache KV states for shared prefixes.
    
    Use case: All requests share a long system prompt (1K-4K tokens).
    Without caching: Every request processes the full system prompt.
    With caching:    System prompt KV computed once, reused.
    
    Savings: TTFT reduction proportional to prefix/total length.
    Example: 2K system prompt + 500 user message = 80% TTFT reduction!
    
    Supported by: vLLM (--enable-prefix-caching), Anthropic API, OpenAI API.
    
    Semantic caching: Cache (embed(query), response) pairs.
    Use when: Many semantically similar queries hit the same endpoint.
    Redis + vector similarity can achieve 30-50% cache hit rates in practice.
    """
    
    def __init__(self, redis_client, encoder_model,
                 exact_ttl: int = 3600,
                 semantic_ttl: int = 1800,
                 semantic_threshold: float = 0.95):
        self.redis = redis_client
        self.encoder = encoder_model
        self.exact_ttl = exact_ttl
        self.semantic_ttl = semantic_ttl
        self.threshold = semantic_threshold
        self.hits = 0
        self.misses = 0
    
    def _exact_key(self, prompt: str) -> str:
        import hashlib
        return f"exact:{hashlib.sha256(prompt.encode()).hexdigest()}"
    
    def get_exact(self, prompt: str) -> str | None:
        """Exact string match cache lookup."""
        cached = self.redis.get(self._exact_key(prompt))
        if cached:
            self.hits += 1
            return cached.decode()
        self.misses += 1
        return None
    
    def set_exact(self, prompt: str, response: str):
        self.redis.setex(self._exact_key(prompt), self.exact_ttl, response)
    
    def get_semantic(self, prompt: str, top_k: int = 1) -> str | None:
        """
        Semantic similarity cache — find cached responses to similar queries.
        Uses Redis vector similarity search (Redis Stack with RediSearch).
        """
        import numpy as np
        query_emb = self.encoder.encode([prompt], normalize_embeddings=True)[0]
        
        # Redis vector similarity search (requires redis-stack)
        # results = self.redis.ft("cache_idx").search(
        #     Query(f"*=>[KNN {top_k} @embedding $vec AS score]")
        #     .sort_by("score").paging(0, top_k)
        #     .return_fields("response", "score"),
        #     query_params={"vec": query_emb.tobytes()}
        # )
        # Simplified: check if best match exceeds threshold
        # return results.docs[0].response if results.docs[0].score > threshold else None
        return None  # Placeholder (requires redis-stack)
    
    @property
    def hit_rate(self) -> float:
        total = self.hits + self.misses
        return self.hits / total if total > 0 else 0.0
```

### Disaggregated Prefill-Decode Serving

```
Standard serving: Same GPU does both prefill AND decode
Problem:
  - Long prefill (2K tokens) blocks decode for other requests
  - Head-of-line blocking: 5s prefill → all other requests wait 5s
  - Prefill is compute-bound; decode is memory-bandwidth-bound
  - Using compute-optimized GPU (A100) for decode is wasteful

Disaggregated serving (used by DeepSpeed-FastGen, Splitwise):
  Prefill cluster: High-compute GPUs (A100 SXM, H100)
  Decode cluster:  Memory-bandwidth-optimized GPUs (A10G, L40S, H100 NVL)
  
  Flow:
  Request → Prefill GPU (full KV computed) 
           → KV transfer (NVLink/PCIe/InfiniBand) 
           → Decode GPU pool (generates tokens)
  
  Benefits:
  - Eliminate head-of-line blocking
  - Right-size each cluster for its compute pattern
  - Decode cluster can handle 10× more concurrent users
  
  Cost: KV transfer overhead (typically 5-20ms for 4K context)
  
  When to use:
  - Mixed workloads (short + long prompts)
  - Latency SLA requires < 500ms TTFT for ALL requests
  - Decode throughput is the bottleneck
```

### Cost-Per-Token Analysis Framework

```python
class LLMCostAnalyzer:
    """
    Calculate and optimize LLM serving costs.
    
    Cost drivers:
    1. GPU cost: $/hr × utilization
    2. Input tokens: $/1M tokens (API) or proportional GPU time
    3. Output tokens: ~3-4× more expensive than input (decode vs prefill)
    4. KV cache memory: Limits concurrent requests
    5. Networking: Token delivery to clients
    """
    
    GPU_COSTS_PER_HOUR = {
        "a100_80gb_sxm":  4.00,
        "a100_80gb_pcie": 3.00,
        "h100_80gb_sxm":  8.00,
        "a10g_24gb":      1.20,
        "l40s_48gb":      2.50,
        "t4_16gb":        0.50,
    }
    
    API_COSTS_PER_1M_TOKENS = {
        "gpt-4o":          {"input": 5.00,  "output": 15.00},
        "gpt-4o-mini":     {"input": 0.15,  "output": 0.60},
        "claude-3-5-sonnet":{"input": 3.00, "output": 15.00},
        "claude-3-haiku":  {"input": 0.25,  "output": 1.25},
        "gemini-1.5-pro":  {"input": 3.50,  "output": 10.50},
        "llama-3-70b-api": {"input": 0.59,  "output": 0.79},
    }
    
    def cost_self_hosted(self, model: str, 
                          gpu: str,
                          tokens_per_day: int,
                          avg_input_tokens: int = 500,
                          avg_output_tokens: int = 200,
                          gpu_util: float = 0.80) -> dict:
        """Calculate daily cost for self-hosted serving."""
        gpu_cost_hr = self.GPU_COSTS_PER_HOUR.get(gpu, 4.0)
        daily_gpu_cost = gpu_cost_hr * 24
        
        # Estimate GPU hours needed
        # Output tokens are ~3× more expensive (slower decode)
        effective_tokens = avg_input_tokens + 3 * avg_output_tokens
        
        return {
            "daily_gpu_cost_usd": daily_gpu_cost,
            "monthly_cost_usd": daily_gpu_cost * 30,
            "cost_per_1k_tokens": daily_gpu_cost * 1000 / max(tokens_per_day, 1),
            "break_even_vs_gpt4o": daily_gpu_cost * 30 / (
                self.API_COSTS_PER_1M_TOKENS["gpt-4o"]["output"] / 1e6 * 
                avg_output_tokens * tokens_per_day * 30
            ),
            "recommendation": (
                "Self-host is cheaper" 
                if tokens_per_day > 1e6 
                else "API is cheaper for this volume"
            )
        }
    
    def cost_api(self, model: str,
                  tokens_per_day: int,
                  avg_input: int = 500,
                  avg_output: int = 200) -> dict:
        """Calculate API costs."""
        costs = self.API_COSTS_PER_1M_TOKENS.get(model, 
                    {"input": 5.0, "output": 15.0})
        
        daily_input_cost = (avg_input * tokens_per_day / 1e6) * costs["input"]
        daily_output_cost = (avg_output * tokens_per_day / 1e6) * costs["output"]
        daily_total = daily_input_cost + daily_output_cost
        
        return {
            "daily_input_cost": daily_input_cost,
            "daily_output_cost": daily_output_cost,
            "daily_total": daily_total,
            "monthly_total": daily_total * 30,
            "cost_per_request": daily_total / max(tokens_per_day, 1),
        }
    
    def compare_options(self, tokens_per_day: int,
                         avg_input: int = 500,
                         avg_output: int = 200) -> None:
        """Print cost comparison across serving options."""
        print(f"\n=== LLM Cost Comparison ({tokens_per_day:,} tokens/day) ===")
        print(f"{'Option':<30} {'Monthly Cost':>14} {'Cost/1K tokens':>16}")
        print("-" * 65)
        
        # API options
        for model in ["gpt-4o", "gpt-4o-mini", "claude-3-haiku", "llama-3-70b-api"]:
            result = self.cost_api(model, tokens_per_day, avg_input, avg_output)
            cost_per_1k = result["daily_total"] * 1000 / max(tokens_per_day, 1)
            print(f"API: {model:<25} ${result['monthly_total']:>12,.0f} "
                  f"${cost_per_1k:>14.4f}")
        
        print()
        
        # Self-hosted options
        for model_gpu in [("llama-3-70b", "a100_80gb_sxm"), 
                           ("llama-3-70b", "a10g_24gb"),
                           ("llama-3-8b", "t4_16gb")]:
            model, gpu = model_gpu
            result = self.cost_self_hosted(model, gpu, tokens_per_day, 
                                            avg_input, avg_output)
            cost_per_1k = result["daily_gpu_cost_usd"] * 1000 / max(tokens_per_day, 1)
            print(f"Self-host {model} on {gpu:<15} ${result['monthly_cost_usd']:>8,.0f} "
                  f"${cost_per_1k:>14.4f}")
        
        print(f"\nNote: Self-hosted costs include GPU only; add ops overhead (~20%)")


# Usage
if __name__ == "__main__":
    analyzer = LLMCostAnalyzer()
    analyzer.compare_options(
        tokens_per_day=10_000_000,  # 10M tokens/day
        avg_input=800, 
        avg_output=300
    )
```

---

## Quick Revision Summary

| Component | Technology | Why |
|-----------|-----------|-----|
| **API Server** | FastAPI + uvicorn | Fast async, auto OpenAPI docs |
| **LLM Serving** | vLLM / TRT-LLM | PagedAttention, continuous batching |
| **Message Queue** | Kafka | High-throughput stream processing |
| **Vector Search** | Pinecone/Weaviate | ANN for semantic search |
| **Prompt Cache** | Redis + prefix cache | Eliminate redundant KV computation |
| **Orchestration** | Airflow | Batch pipeline DAGs |
| **Monitoring** | Prometheus + Grafana | TTFT, TPOT, KV cache utilization |
| **Experiment Tracking** | MLflow/W&B | Model versioning, metrics |

### TTFT/TPOT Quick Reference

| Metric | Formula | Target | Fix If Slow |
|--------|---------|--------|------------|
| **TTFT** | Time from req → first token | < 1s (chat) | Chunked prefill, shorter prompts |
| **TPOT** | Time between tokens | < 50ms | Quantize, increase batch, GQA |
| **Throughput** | Tokens/sec across all users | Maximize | Continuous batching, larger batch |
| **KV util** | Cache blocks in use / total | 70-90% | Tune gpu_memory_utilization |

### Interview Flashpoints
1. **GPU vs CPU serving?** — GPU for high QPS; CPU for low QPS, cost-sensitive, or edge
2. **Dynamic batching?** — Group requests into batches to saturate GPU; trade 20-50ms latency for 10× throughput
3. **TTFT vs TPOT which to optimize first?** — TTFT for chat (first impression); TPOT for batch (total time)
4. **Horizontal vs vertical scaling?** — Horizontal (more replicas) preferred for resilience; vertical (bigger GPU) for model-won't-fit scenarios
5. **Prompt caching ROI?** — If system prompt is 2K tokens, 100% of requests benefit; can cut TTFT by 80% for free
6. **Disaggregated serving when?** — When mixed prompt lengths cause head-of-line blocking; prefill > 1s p95 TTFT

---

*Next: [Module 10 — Evaluation & Optimization](./10_evaluation_optimization.md)*
