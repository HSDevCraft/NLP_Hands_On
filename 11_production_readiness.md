# Module 11 — Production Readiness: CI/CD, Quantization, Distillation & Monitoring

> **Prerequisites:** All previous modules  
> **Interview Weight:** ⭐⭐⭐⭐⭐ (Senior/Staff roles — the differentiator)

---

## The Production Gap

Most NLP engineers can build a model that works in a notebook. Production-ready NLP requires:

```
Notebook Model              Production System
─────────────────────────  ──────────────────────────────────
Works on my machine         Works everywhere, always
Single test case            Handles edge cases at scale
Hardcoded paths             Configurable, containerized
Manual evaluation           Automated regression tests
"Let me retrain"            Automated retraining pipelines
No versioning               Data + model + code versioned
Forget it after deploy      Monitored, alertable, rollbackable
```

---

## 1. Code Modularization & Best Practices

### Project Structure

```
nlp_project/
├── src/
│   ├── __init__.py
│   ├── data/
│   │   ├── __init__.py
│   │   ├── dataset.py          # Dataset classes
│   │   ├── preprocessing.py    # Text preprocessing
│   │   └── augmentation.py     # Data augmentation
│   ├── models/
│   │   ├── __init__.py
│   │   ├── classifier.py       # Model architectures
│   │   └── embeddings.py       # Embedding utilities
│   ├── training/
│   │   ├── __init__.py
│   │   ├── trainer.py          # Training loops
│   │   ├── losses.py           # Custom loss functions
│   │   └── schedulers.py       # LR schedulers
│   ├── evaluation/
│   │   ├── __init__.py
│   │   ├── metrics.py          # Evaluation metrics
│   │   └── analysis.py         # Error analysis
│   ├── serving/
│   │   ├── __init__.py
│   │   ├── api.py              # FastAPI application
│   │   └── predictor.py        # Inference logic
│   └── utils/
│       ├── __init__.py
│       ├── logging_config.py   # Structured logging
│       └── config.py           # Configuration management
├── tests/
│   ├── unit/
│   │   ├── test_preprocessing.py
│   │   └── test_models.py
│   ├── integration/
│   │   └── test_api.py
│   └── performance/
│       └── test_latency.py
├── configs/
│   ├── training_config.yaml
│   └── serving_config.yaml
├── notebooks/
│   └── exploration.ipynb
├── Dockerfile
├── docker-compose.yml
├── requirements.txt
├── setup.py
└── README.md
```

### Configuration Management

```python
from dataclasses import dataclass, field, asdict
from typing import Optional, List
import yaml
import os
from pathlib import Path


@dataclass
class ModelConfig:
    """Immutable model configuration."""
    model_name: str = "bert-base-uncased"
    num_labels: int = 2
    max_length: int = 128
    dropout: float = 0.3
    hidden_size: Optional[int] = None  # None = use model default


@dataclass  
class TrainingConfig:
    """Training hyperparameters."""
    learning_rate: float = 2e-5
    batch_size: int = 32
    num_epochs: int = 5
    warmup_ratio: float = 0.06
    weight_decay: float = 0.01
    gradient_accumulation_steps: int = 1
    max_grad_norm: float = 1.0
    fp16: bool = True
    seed: int = 42
    output_dir: str = "outputs/"
    logging_steps: int = 50
    eval_steps: int = 200
    save_steps: int = 200
    early_stopping_patience: int = 3


@dataclass
class DataConfig:
    """Data pipeline configuration."""
    train_path: str = "data/train.csv"
    val_path: str = "data/val.csv"
    test_path: str = "data/test.csv"
    text_column: str = "text"
    label_column: str = "label"
    num_workers: int = 4
    cache_dir: str = ".cache/"


@dataclass
class ServingConfig:
    """Production serving configuration."""
    host: str = "0.0.0.0"
    port: int = 8000
    workers: int = 1
    max_batch_size: int = 32
    max_wait_ms: float = 50.0
    model_path: str = "models/best_model"
    enable_cors: bool = True
    log_level: str = "INFO"


class Config:
    """
    Unified configuration with environment variable override support.
    
    Priority: env vars > config file > defaults
    """
    
    def __init__(self, config_path: Optional[str] = None):
        self.model = ModelConfig()
        self.training = TrainingConfig()
        self.data = DataConfig()
        self.serving = ServingConfig()
        
        # Load from file
        if config_path and Path(config_path).exists():
            self._load_from_yaml(config_path)
        
        # Override with env vars
        self._load_from_env()
    
    def _load_from_yaml(self, path: str):
        """Load config from YAML file."""
        with open(path) as f:
            raw = yaml.safe_load(f)
        
        if "model" in raw:
            for k, v in raw["model"].items():
                if hasattr(self.model, k):
                    setattr(self.model, k, v)
        
        if "training" in raw:
            for k, v in raw["training"].items():
                if hasattr(self.training, k):
                    setattr(self.training, k, v)
    
    def _load_from_env(self):
        """Override config with environment variables."""
        env_map = {
            "NLP_MODEL_NAME": ("model", "model_name"),
            "NLP_BATCH_SIZE": ("training", "batch_size"),
            "NLP_LEARNING_RATE": ("training", "learning_rate"),
            "NLP_PORT": ("serving", "port"),
            "NLP_WORKERS": ("serving", "workers"),
        }
        
        for env_key, (section, attr) in env_map.items():
            if env_key in os.environ:
                value = os.environ[env_key]
                config_section = getattr(self, section)
                current = getattr(config_section, attr)
                # Cast to same type as default
                setattr(config_section, attr, type(current)(value))
    
    def save(self, path: str):
        """Save current config to YAML."""
        config_dict = {
            "model": asdict(self.model),
            "training": asdict(self.training),
            "data": asdict(self.data),
            "serving": asdict(self.serving),
        }
        with open(path, "w") as f:
            yaml.dump(config_dict, f, default_flow_style=False)
        print(f"Config saved to {path}")
```

---

## 2. Testing for NLP Systems

```python
import pytest
import torch
import numpy as np
from unittest.mock import MagicMock, patch


# ── Unit Tests ───────────────────────────────────────────────
class TestPreprocessing:
    """Unit tests for preprocessing functions."""
    
    def test_clean_text_removes_html(self, preprocessor):
        assert "<p>" not in preprocessor.clean("<p>Hello</p>")
    
    def test_clean_text_empty_input(self, preprocessor):
        assert preprocessor.clean("") == ""
        assert preprocessor.clean(None) == ""
    
    def test_clean_text_url_removal(self, preprocessor):
        text = "Visit https://example.com for more info"
        cleaned = preprocessor.clean(text)
        assert "https://" not in cleaned
    
    def test_tokenizer_preserves_content(self, tokenizer):
        text = "Hello world"
        tokens = tokenizer.tokenize(text)
        assert len(tokens) > 0
        assert all(isinstance(t, str) for t in tokens)
    
    def test_max_length_truncation(self, tokenizer):
        long_text = " ".join(["word"] * 1000)
        encoding = tokenizer(long_text, max_length=128, truncation=True)
        assert len(encoding['input_ids']) <= 128


class TestModel:
    """Unit tests for model components."""
    
    def test_model_output_shape(self, model, tokenizer):
        """Model output shape should match expected."""
        texts = ["Hello world", "Test sentence"]
        inputs = tokenizer(texts, return_tensors='pt', 
                          padding=True, truncation=True)
        
        model.eval()
        with torch.no_grad():
            outputs = model(**inputs)
        
        assert outputs.logits.shape == (len(texts), model.config.num_labels)
    
    def test_model_predictions_sum_to_one(self, model, tokenizer):
        """Probabilities should sum to 1."""
        texts = ["Test text"]
        inputs = tokenizer(texts, return_tensors='pt', truncation=True)
        
        model.eval()
        with torch.no_grad():
            logits = model(**inputs).logits
        
        probs = torch.softmax(logits, dim=-1)
        assert torch.allclose(probs.sum(dim=-1), torch.ones(len(texts)), atol=1e-5)
    
    def test_model_deterministic(self, model, tokenizer):
        """Same input should always produce same output."""
        model.eval()
        texts = ["Determinism test"]
        inputs = tokenizer(texts, return_tensors='pt', truncation=True)
        
        with torch.no_grad():
            out1 = model(**inputs).logits
            out2 = model(**inputs).logits
        
        assert torch.allclose(out1, out2)
    
    def test_model_handles_edge_cases(self, model, tokenizer):
        """Model should handle edge case inputs."""
        edge_cases = [
            "a",                          # Single char
            "!" * 10,                     # All punctuation
            "The " * 100,                 # Repetitive
        ]
        
        for text in edge_cases:
            inputs = tokenizer(text, return_tensors='pt', 
                              max_length=128, truncation=True)
            with torch.no_grad():
                outputs = model(**inputs)
            assert outputs.logits is not None, f"Failed for: {text[:20]}"


# ── Integration Tests ────────────────────────────────────────
class TestAPI:
    """Integration tests for the REST API."""
    
    @pytest.fixture
    def client(self):
        from fastapi.testclient import TestClient
        from src.serving.api import app
        return TestClient(app)
    
    def test_health_endpoint(self, client):
        response = client.get("/health")
        assert response.status_code == 200
        data = response.json()
        assert data["status"] == "healthy"
        assert data["model_loaded"] is True
    
    def test_classify_valid_input(self, client):
        response = client.post("/classify", json={
            "texts": ["I love this product!", "This is terrible."]
        })
        assert response.status_code == 200
        data = response.json()
        assert len(data["predictions"]) == 2
        assert "label" in data["predictions"][0]
        assert "confidence" in data["predictions"][0]
        assert 0 <= data["predictions"][0]["confidence"] <= 1
    
    def test_classify_empty_input(self, client):
        response = client.post("/classify", json={"texts": []})
        assert response.status_code == 422  # Validation error
    
    def test_classify_too_many_inputs(self, client):
        response = client.post("/classify", json={
            "texts": ["text"] * 100  # Over max_items=64 limit
        })
        assert response.status_code == 422
    
    def test_classify_latency(self, client):
        import time
        texts = ["Sample text for latency testing"] * 10
        
        start = time.perf_counter()
        response = client.post("/classify", json={"texts": texts})
        latency = (time.perf_counter() - start) * 1000
        
        assert response.status_code == 200
        assert latency < 500, f"Latency {latency:.0f}ms exceeds 500ms budget"
        print(f"Latency: {latency:.1f}ms for {len(texts)} texts")


# ── Performance Tests ─────────────────────────────────────────
class TestPerformance:
    """Performance regression tests."""
    
    def test_throughput(self, predictor):
        """Throughput should exceed minimum baseline."""
        texts = ["Sample text for throughput testing"] * 100
        
        import time
        start = time.time()
        results = predictor.predict_batch(texts, batch_size=32)
        elapsed = time.time() - start
        
        throughput = len(texts) / elapsed
        print(f"Throughput: {throughput:.0f} texts/second")
        
        # Minimum viable throughput
        assert throughput >= 50, f"Throughput {throughput:.0f}/s < minimum 50/s"
    
    def test_memory_footprint(self, model):
        """Model should fit within memory budget."""
        param_count = sum(p.numel() for p in model.parameters())
        param_mb = param_count * 4 / (1024 ** 2)  # FP32
        
        print(f"Model size: {param_mb:.1f} MB ({param_count/1e6:.1f}M params)")
        assert param_mb < 1000, f"Model {param_mb:.0f}MB exceeds 1GB budget"
    
    def test_accuracy_regression(self, model, test_dataset):
        """Model accuracy should not regress below baseline."""
        from sklearn.metrics import f1_score
        
        y_true, y_pred = [], []
        # Run evaluation...
        f1 = f1_score(y_true, y_pred, average='macro')
        
        BASELINE_F1 = 0.85  # Set from last known good model
        assert f1 >= BASELINE_F1 - 0.02, \
            f"F1 regression: {f1:.4f} < {BASELINE_F1-0.02:.4f}"
```

---

## 3. Model Quantization

### INT8 Static Quantization (Best Quality)

```python
import torch
import torch.nn as nn
from torch.quantization import (
    quantize_dynamic, prepare, convert,
    get_default_qconfig, QConfig
)
from transformers import AutoModelForSequenceClassification, AutoTokenizer
import time
import os


class QuantizationPipeline:
    """
    Model quantization for production deployment.
    
    INT8 Dynamic:  2-4× faster on CPU, <1% accuracy drop
    INT8 Static:   Better than dynamic (calibrated)
    INT4:          4× smaller, GPTQ/AWQ needed for quality
    FP16:          2× smaller, nearly lossless on GPU
    """
    
    def __init__(self, model: nn.Module, tokenizer):
        self.model = model
        self.tokenizer = tokenizer
    
    def dynamic_quantization(self) -> nn.Module:
        """
        Dynamic quantization — weights pre-quantized to INT8,
        activations quantized on-the-fly.
        
        Best for: LSTM, Linear layers
        Fastest to apply — no calibration data needed
        """
        quantized = torch.quantization.quantize_dynamic(
            self.model,
            {nn.Linear, nn.Embedding},
            dtype=torch.qint8
        )
        return quantized
    
    def fp16_conversion(self) -> nn.Module:
        """
        Convert to FP16 (half precision).
        
        Savings: 2× memory reduction
        Speed: 1.5-2× on GPU (uses Tensor Cores)
        Accuracy: Nearly identical (FP16 has sufficient range for inference)
        Limitation: CPU inference may be SLOWER in FP16
        """
        return self.model.half()  # .half() = FP16
    
    def benchmark_quantization(self, texts: list, runs: int = 100) -> dict:
        """Compare original vs quantized model."""
        def benchmark(model, label):
            inputs = self.tokenizer(
                texts, return_tensors='pt', 
                padding=True, truncation=True, max_length=128
            )
            
            # Warmup
            for _ in range(5):
                with torch.no_grad():
                    model(**inputs)
            
            # Measure
            start = time.perf_counter()
            for _ in range(runs):
                with torch.no_grad():
                    model(**inputs)
            elapsed = time.perf_counter() - start
            
            avg_latency = (elapsed / runs) * 1000
            
            # Model size
            size_mb = sum(
                p.numel() * p.element_size() 
                for p in model.parameters()
            ) / (1024 ** 2)
            
            print(f"{label:25}: {avg_latency:8.1f}ms | {size_mb:8.1f}MB")
            return avg_latency, size_mb
        
        print(f"\n{'Model':<25} {'Latency (ms)':>12} {'Size (MB)':>12}")
        print("-" * 52)
        
        orig_latency, orig_size = benchmark(self.model, "Original (FP32)")
        
        quantized = self.dynamic_quantization()
        quant_latency, quant_size = benchmark(quantized, "INT8 Dynamic")
        
        speedup = orig_latency / quant_latency
        compression = orig_size / quant_size
        print(f"\nSpeedup: {speedup:.2f}× | Compression: {compression:.2f}×")
        
        return {
            "original": {"latency_ms": orig_latency, "size_mb": orig_size},
            "int8": {"latency_ms": quant_latency, "size_mb": quant_size},
            "speedup": speedup,
            "compression": compression
        }
    
    def save_quantized(self, model: nn.Module, path: str):
        """Save quantized model with tokenizer."""
        os.makedirs(path, exist_ok=True)
        torch.save(model.state_dict(), f"{path}/model_quant.pt")
        self.tokenizer.save_pretrained(path)
        print(f"Quantized model saved to {path}")
```

---

## 4. Knowledge Distillation

```python
import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoModelForSequenceClassification


class DistillationTrainer:
    """
    Knowledge Distillation Training.
    
    Teacher: Large, accurate model (e.g., BERT-large)
    Student: Small, fast model (e.g., DistilBERT or custom 4-layer)
    
    The student learns from:
    1. Hard targets (true labels) — same as standard training
    2. Soft targets (teacher's probability distribution) — knowledge transfer
    
    The soft targets contain "dark knowledge":
    - Teacher assigns 0.001 prob to wrong classes (informative!)
    - E.g., "cat" → 98% cat, 1.5% tiger, 0.5% lion (not random zeros)
    - Student learns relative similarity between classes
    
    Temperature T:
    - T=1: Use teacher logits as-is
    - T>1: Soften distribution (more entropy, more "knowledge" transfers)
    - Typical: T=4 or T=6
    """
    
    def __init__(self, teacher: nn.Module, 
                 student: nn.Module,
                 temperature: float = 4.0,
                 alpha: float = 0.5,
                 device: str = None):
        """
        Args:
            teacher: Large pre-trained/fine-tuned model (frozen)
            student: Smaller model to be trained
            temperature: Softens probability distributions (T>1)
            alpha: Weight between hard and soft targets
                   alpha=0: Only use teacher (pure distillation)
                   alpha=1: Only use true labels (standard training)
                   alpha=0.5: Equal mix (recommended)
        """
        self.device = torch.device(device or 
                                   ('cuda' if torch.cuda.is_available() else 'cpu'))
        self.teacher = teacher.to(self.device)
        self.student = student.to(self.device)
        self.temperature = temperature
        self.alpha = alpha
        
        # Freeze teacher
        for param in self.teacher.parameters():
            param.requires_grad = False
        self.teacher.eval()
    
    def distillation_loss(self, 
                           student_logits: torch.Tensor,
                           teacher_logits: torch.Tensor,
                           true_labels: torch.Tensor) -> torch.Tensor:
        """
        Combined distillation + task loss.
        
        L = α × L_CE(student, labels) 
          + (1-α) × T² × KL(student_soft, teacher_soft)
        
        Note: T² scaling because gradients of soft targets are 1/T² smaller
        """
        # Hard label loss (cross-entropy with true labels)
        L_hard = F.cross_entropy(student_logits, true_labels)
        
        # Soft label loss (KL divergence with teacher)
        # Compute soft probabilities with temperature scaling
        student_soft = F.log_softmax(student_logits / self.temperature, dim=-1)
        teacher_soft = F.softmax(teacher_logits / self.temperature, dim=-1)
        
        # KL Divergence: Σ p_teacher × log(p_teacher / p_student)
        L_soft = F.kl_div(
            student_soft, 
            teacher_soft,
            reduction='batchmean'
        ) * (self.temperature ** 2)  # T² scaling to normalize gradient magnitude
        
        # Combined loss
        L_total = self.alpha * L_hard + (1 - self.alpha) * L_soft
        
        return L_total, L_hard.item(), L_soft.item()
    
    def train_epoch(self, loader, optimizer) -> dict:
        """Single training epoch."""
        self.student.train()
        total_loss = total_hard = total_soft = 0
        correct = total = 0
        
        for batch in loader:
            input_ids = batch['input_ids'].to(self.device)
            attention_mask = batch['attention_mask'].to(self.device)
            labels = batch['labels'].to(self.device)
            
            # Get teacher predictions (no grad)
            with torch.no_grad():
                teacher_out = self.teacher(
                    input_ids=input_ids, 
                    attention_mask=attention_mask
                )
                teacher_logits = teacher_out.logits
            
            # Student forward pass
            student_out = self.student(
                input_ids=input_ids,
                attention_mask=attention_mask
            )
            student_logits = student_out.logits
            
            # Compute distillation loss
            loss, hard_loss, soft_loss = self.distillation_loss(
                student_logits, teacher_logits, labels
            )
            
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(
                self.student.parameters(), 1.0
            )
            optimizer.step()
            
            total_loss += loss.item()
            total_hard += hard_loss
            total_soft += soft_loss
            
            preds = student_logits.argmax(dim=-1)
            correct += (preds == labels).sum().item()
            total += labels.size(0)
        
        n = len(loader)
        return {
            "loss": total_loss / n,
            "hard_loss": total_hard / n,
            "soft_loss": total_soft / n,
            "accuracy": correct / total
        }
```

---

## 5. CI/CD for ML Systems

### GitHub Actions Workflow Example

```yaml
# Example .github/workflows/nlp_ci_cd.yml

name: NLP Model CI/CD

on:
  push:
    branches: [main, develop]
  pull_request:
    branches: [main]

env:
  PYTHON_VERSION: "3.10"
  MODEL_REGISTRY: "s3://my-models/"

jobs:
  # ── Code Quality ─────────────────────────────────────────
  lint-and-type-check:
    runs-on: ubuntu-latest
    steps:
      - uses: actions/checkout@v3
      
      - name: Set up Python
        uses: actions/setup-python@v4
        with:
          python-version: ${{ env.PYTHON_VERSION }}
      
      - name: Install dev dependencies
        run: pip install ruff mypy black isort
      
      - name: Lint with ruff
        run: ruff check src/ tests/
      
      - name: Type check with mypy
        run: mypy src/ --ignore-missing-imports
      
      - name: Format check
        run: black --check src/ tests/

  # ── Unit Tests ────────────────────────────────────────────
  unit-tests:
    runs-on: ubuntu-latest
    needs: lint-and-type-check
    steps:
      - uses: actions/checkout@v3
      
      - name: Set up Python
        uses: actions/setup-python@v4
        with:
          python-version: ${{ env.PYTHON_VERSION }}
          cache: 'pip'
      
      - name: Install dependencies
        run: pip install -r requirements.txt -r requirements-dev.txt
      
      - name: Run unit tests
        run: |
          pytest tests/unit/ -v \
            --cov=src \
            --cov-report=xml \
            --cov-report=term \
            --cov-fail-under=80
      
      - name: Upload coverage
        uses: codecov/codecov-action@v3
        with:
          file: coverage.xml

  # ── Model Evaluation ──────────────────────────────────────
  model-evaluation:
    runs-on: ubuntu-latest
    needs: unit-tests
    if: github.event_name == 'push' && github.ref == 'refs/heads/main'
    steps:
      - uses: actions/checkout@v3
      
      - name: Set up Python + GPU
        uses: actions/setup-python@v4
        with:
          python-version: ${{ env.PYTHON_VERSION }}
      
      - name: Install dependencies
        run: pip install -r requirements.txt
      
      - name: Run model evaluation
        run: |
          python scripts/evaluate_model.py \
            --model_path models/current \
            --test_data data/test.json \
            --output_file metrics.json \
            --min_f1 0.85
      
      - name: Check metrics regression
        run: python scripts/check_regression.py --metrics metrics.json
      
      - name: Upload metrics artifact
        uses: actions/upload-artifact@v3
        with:
          name: evaluation-metrics
          path: metrics.json

  # ── Build & Push Docker ───────────────────────────────────
  build-and-push:
    runs-on: ubuntu-latest
    needs: model-evaluation
    steps:
      - uses: actions/checkout@v3
      
      - name: Build Docker image
        run: |
          docker build -t nlp-api:${{ github.sha }} .
          docker tag nlp-api:${{ github.sha }} nlp-api:latest
      
      - name: Run integration tests on Docker
        run: |
          docker run -d -p 8000:8000 --name nlp-api nlp-api:latest
          sleep 10
          pytest tests/integration/ -v
          docker stop nlp-api
      
      - name: Push to registry
        run: |
          docker push myregistry/nlp-api:${{ github.sha }}
          docker push myregistry/nlp-api:latest

  # ── Deploy ────────────────────────────────────────────────
  deploy-staging:
    runs-on: ubuntu-latest
    needs: build-and-push
    environment: staging
    steps:
      - name: Deploy to staging
        run: |
          kubectl set image deployment/nlp-api \
            nlp-api=myregistry/nlp-api:${{ github.sha }} \
            --namespace=staging
          kubectl rollout status deployment/nlp-api --namespace=staging
```

### Dockerfile

```dockerfile
# Multi-stage build for minimal production image

# ── Build Stage ──────────────────────────────────────────────
FROM python:3.10-slim as builder

WORKDIR /build
COPY requirements.txt .
RUN pip install --user --no-cache-dir -r requirements.txt


# ── Production Stage ─────────────────────────────────────────
FROM python:3.10-slim

# Security: non-root user
RUN useradd --create-home --shell /bin/bash appuser

WORKDIR /app

# Copy dependencies from builder
COPY --from=builder /root/.local /home/appuser/.local

# Copy source code
COPY --chown=appuser:appuser src/ ./src/
COPY --chown=appuser:appuser configs/ ./configs/

# Download model at build time (cache in layer)
ARG MODEL_NAME=distilbert-base-uncased
RUN python -c "
from transformers import AutoTokenizer, AutoModel
AutoTokenizer.from_pretrained('${MODEL_NAME}')
AutoModel.from_pretrained('${MODEL_NAME}')
"

USER appuser

ENV PATH=/home/appuser/.local/bin:$PATH
ENV PYTHONPATH=/app
ENV MODEL_NAME=${MODEL_NAME}

EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=10s --retries=3 \
  CMD curl -f http://localhost:8000/health || exit 1

CMD ["uvicorn", "src.serving.api:app", \
     "--host", "0.0.0.0", "--port", "8000", \
     "--workers", "1", "--log-level", "info"]
```

---

## 6. Monitoring & Drift Detection

```python
import time
import json
import logging
from collections import defaultdict, deque
from typing import Dict, List, Optional, Callable
from datetime import datetime, timedelta
import numpy as np
from dataclasses import dataclass, asdict


@dataclass
class PredictionRecord:
    """Single prediction log entry."""
    timestamp: float
    request_id: str
    input_text: str
    prediction: str
    confidence: float
    latency_ms: float
    model_version: str


class ProductionMonitor:
    """
    Comprehensive production monitoring for NLP systems.
    
    Monitors:
    1. Performance metrics (latency, throughput, error rate)
    2. Prediction distribution (has it shifted?)
    3. Confidence distribution (are predictions getting uncertain?)
    4. Input distribution (has input text changed?)
    5. Data drift alerts
    """
    
    def __init__(self, window_size: int = 1000,
                 alert_fn: Optional[Callable] = None):
        """
        window_size: Number of recent predictions to analyze
        alert_fn: Function called when an alert is triggered
        """
        self.window_size = window_size
        self.alert_fn = alert_fn or self._default_alert
        
        self.records = deque(maxlen=window_size)
        self.baseline_stats = {}  # Set during initial deployment
        self.logger = logging.getLogger("production_monitor")
        
        # Real-time metrics
        self.metrics = defaultdict(list)
        self.alert_history = []
    
    def log_prediction(self, record: PredictionRecord):
        """Log a prediction record."""
        self.records.append(record)
        
        # Update rolling metrics
        self.metrics["latency"].append(record.latency_ms)
        self.metrics["confidence"].append(record.confidence)
        self.metrics["predictions"].append(record.prediction)
        
        # Trigger analysis periodically
        if len(self.records) % 100 == 0:
            self.analyze()
    
    def set_baseline(self):
        """
        Set baseline stats from current distribution.
        Call after initial deployment stabilizes (first 1K+ predictions).
        """
        if len(self.records) < 100:
            self.logger.warning("Not enough data to set baseline")
            return
        
        confidences = [r.confidence for r in self.records]
        predictions = [r.prediction for r in self.records]
        latencies = [r.latency_ms for r in self.records]
        
        all_labels = list(set(predictions))
        
        self.baseline_stats = {
            "confidence": {
                "mean": np.mean(confidences),
                "std": np.std(confidences),
                "p5": np.percentile(confidences, 5),
                "p95": np.percentile(confidences, 95)
            },
            "latency": {
                "p50": np.percentile(latencies, 50),
                "p95": np.percentile(latencies, 95),
                "p99": np.percentile(latencies, 99)
            },
            "prediction_distribution": {
                label: predictions.count(label) / len(predictions)
                for label in all_labels
            }
        }
        
        self.logger.info(f"Baseline set from {len(self.records)} predictions")
        self.logger.info(f"Baseline: {json.dumps(self.baseline_stats, indent=2)}")
    
    def analyze(self) -> Dict:
        """
        Analyze recent predictions for anomalies.
        Compares current window against baseline.
        """
        if not self.records or not self.baseline_stats:
            return {}
        
        recent = list(self.records)[-min(200, len(self.records)):]
        alerts = []
        
        # ── Confidence Drift ─────────────────────────────────
        recent_conf = [r.confidence for r in recent]
        current_conf_mean = np.mean(recent_conf)
        baseline_conf = self.baseline_stats["confidence"]["mean"]
        baseline_conf_std = self.baseline_stats["confidence"]["std"]
        
        # Z-score test: is current mean more than 2σ from baseline?
        z_score = abs(current_conf_mean - baseline_conf) / (baseline_conf_std + 1e-10)
        if z_score > 2.5:
            alerts.append({
                "type": "confidence_drift",
                "severity": "high" if z_score > 4 else "medium",
                "message": f"Confidence dropped: {current_conf_mean:.3f} vs baseline {baseline_conf:.3f}",
                "z_score": z_score
            })
        
        # ── Label Distribution Drift ──────────────────────────
        recent_preds = [r.prediction for r in recent]
        recent_dist = {
            label: recent_preds.count(label) / len(recent_preds)
            for label in set(recent_preds)
        }
        
        baseline_dist = self.baseline_stats["prediction_distribution"]
        for label, baseline_rate in baseline_dist.items():
            current_rate = recent_dist.get(label, 0)
            if abs(current_rate - baseline_rate) > 0.15:
                alerts.append({
                    "type": "label_distribution_drift",
                    "severity": "medium",
                    "message": f"Label '{label}' rate shifted: "
                               f"{current_rate:.3f} vs baseline {baseline_rate:.3f}",
                    "label": label
                })
        
        # ── Latency Degradation ───────────────────────────────
        recent_latencies = [r.latency_ms for r in recent]
        current_p99 = np.percentile(recent_latencies, 99)
        baseline_p99 = self.baseline_stats["latency"]["p99"]
        
        if current_p99 > baseline_p99 * 1.5:
            alerts.append({
                "type": "latency_degradation",
                "severity": "high",
                "message": f"P99 latency increased: {current_p99:.0f}ms vs baseline {baseline_p99:.0f}ms"
            })
        
        # ── Trigger alerts ────────────────────────────────────
        for alert in alerts:
            alert["timestamp"] = datetime.utcnow().isoformat()
            self.alert_history.append(alert)
            self.alert_fn(alert)
        
        return {
            "window_size": len(recent),
            "alerts": alerts,
            "current_stats": {
                "confidence_mean": float(current_conf_mean),
                "p99_latency": float(current_p99),
                "label_distribution": recent_dist
            }
        }
    
    def _default_alert(self, alert: Dict):
        """Default alert handler — logs to stderr and could call PagerDuty."""
        severity = alert.get("severity", "unknown").upper()
        self.logger.warning(
            f"[ALERT-{severity}] {alert['type']}: {alert['message']}"
        )
        # In production: send to PagerDuty, Slack, OpsGenie, etc.
    
    def dashboard_summary(self) -> Dict:
        """Summary for monitoring dashboard."""
        if not self.records:
            return {"status": "no_data"}
        
        all_records = list(self.records)
        latencies = [r.latency_ms for r in all_records]
        confidences = [r.confidence for r in all_records]
        
        return {
            "total_predictions": len(all_records),
            "time_range": {
                "first": datetime.fromtimestamp(all_records[0].timestamp).isoformat(),
                "last": datetime.fromtimestamp(all_records[-1].timestamp).isoformat()
            },
            "latency": {
                "p50_ms": float(np.percentile(latencies, 50)),
                "p95_ms": float(np.percentile(latencies, 95)),
                "p99_ms": float(np.percentile(latencies, 99)),
                "mean_ms": float(np.mean(latencies))
            },
            "confidence": {
                "mean": float(np.mean(confidences)),
                "std": float(np.std(confidences)),
                "low_confidence_rate": float(np.mean(
                    np.array(confidences) < 0.7
                ))
            },
            "active_alerts": len([
                a for a in self.alert_history
                if (datetime.utcnow() - datetime.fromisoformat(a["timestamp"])) 
                   < timedelta(hours=1)
            ])
        }


# ── Data Drift Detection (Statistical) ──────────────────────
class DataDriftDetector:
    """
    Statistical drift detection using population stability index (PSI)
    and Kolmogorov-Smirnov test.
    """
    
    def __init__(self, reference_data: np.ndarray):
        """
        reference_data: Feature distribution from training/baseline period.
        """
        self.reference = reference_data
    
    def psi(self, current_data: np.ndarray, 
            buckets: int = 10) -> float:
        """
        Population Stability Index (PSI).
        
        Measures shift in a variable's distribution.
        PSI = Σ (Current% - Reference%) × ln(Current% / Reference%)
        
        PSI < 0.1:   No significant change
        PSI 0.1-0.2: Moderate change, monitor
        PSI > 0.2:   Significant drift, investigate!
        """
        # Create equal-frequency buckets from reference
        breakpoints = np.percentile(
            self.reference, 
            np.linspace(0, 100, buckets + 1)
        )
        breakpoints[0] = -np.inf
        breakpoints[-1] = np.inf
        
        ref_counts = np.histogram(self.reference, bins=breakpoints)[0]
        cur_counts = np.histogram(current_data, bins=breakpoints)[0]
        
        # Convert to proportions (avoid zero division)
        ref_pct = (ref_counts + 0.0001) / (len(self.reference) + 0.0001 * buckets)
        cur_pct = (cur_counts + 0.0001) / (len(current_data) + 0.0001 * buckets)
        
        psi = np.sum((cur_pct - ref_pct) * np.log(cur_pct / ref_pct))
        
        status = ("✓ Stable" if psi < 0.1 
                  else "⚠ Moderate Drift" if psi < 0.2 
                  else "🚨 Significant Drift")
        
        print(f"PSI: {psi:.4f} — {status}")
        return float(psi)
    
    def ks_test(self, current_data: np.ndarray) -> dict:
        """
        Kolmogorov-Smirnov test for distribution shift.
        Tests if two samples come from the same distribution.
        """
        from scipy import stats
        
        stat, p_value = stats.ks_2samp(self.reference, current_data)
        
        drift_detected = p_value < 0.05
        print(f"KS statistic: {stat:.4f}, p-value: {p_value:.4f}")
        print(f"Drift detected: {'YES ⚠️' if drift_detected else 'No ✓'}")
        
        return {
            "ks_statistic": float(stat),
            "p_value": float(p_value),
            "drift_detected": drift_detected
        }
```

---

## 7. Model Versioning & Registry

```python
import mlflow
import mlflow.pytorch
from pathlib import Path


class ModelRegistry:
    """
    MLflow-based model versioning and registry.
    
    Workflow:
    1. Train model
    2. Log to MLflow (metrics, params, artifacts)
    3. Register in model registry
    4. Promote to staging → production
    5. Load production model for serving
    """
    
    def __init__(self, tracking_uri: str = "sqlite:///mlflow.db",
                 experiment_name: str = "nlp-classifier"):
        mlflow.set_tracking_uri(tracking_uri)
        mlflow.set_experiment(experiment_name)
        self.experiment_name = experiment_name
    
    def log_training_run(self, model, tokenizer, config: dict, 
                         metrics: dict, artifacts: dict = None):
        """Log a complete training run to MLflow."""
        with mlflow.start_run() as run:
            # Log hyperparameters
            mlflow.log_params(config)
            
            # Log metrics
            mlflow.log_metrics(metrics)
            
            # Log model with signature
            from mlflow.models.signature import infer_signature
            import pandas as pd
            
            # Log artifacts (confusion matrix, config file, etc.)
            if artifacts:
                for name, path in artifacts.items():
                    mlflow.log_artifact(path, name)
            
            # Log the PyTorch model
            mlflow.pytorch.log_model(
                model,
                "model",
                pip_requirements=["transformers", "torch"]
            )
            
            # Save tokenizer as artifact
            tokenizer_path = Path(f"/tmp/tokenizer_{run.info.run_id}")
            tokenizer_path.mkdir(exist_ok=True)
            tokenizer.save_pretrained(str(tokenizer_path))
            mlflow.log_artifacts(str(tokenizer_path), "tokenizer")
            
            run_id = run.info.run_id
            print(f"Run logged: {run_id}")
            print(f"Metrics: {metrics}")
            
            return run_id
    
    def register_model(self, run_id: str, 
                       model_name: str = "nlp-classifier",
                       description: str = "") -> str:
        """Register model in MLflow Model Registry."""
        model_uri = f"runs:/{run_id}/model"
        
        registered = mlflow.register_model(
            model_uri=model_uri,
            name=model_name,
            tags={"framework": "pytorch", "task": "classification"}
        )
        
        # Add description
        client = mlflow.tracking.MlflowClient()
        client.update_model_version(
            name=model_name,
            version=registered.version,
            description=description
        )
        
        print(f"Model registered: {model_name} v{registered.version}")
        return registered.version
    
    def promote_model(self, model_name: str, version: str,
                      stage: str = "Production"):
        """
        Promote a model version to a stage.
        Stages: None → Staging → Production → Archived
        
        Best practice:
        1. Deploy to Staging, run shadow mode (compare with Production)
        2. If metrics are equivalent or better, promote to Production
        3. Archive old Production version
        """
        client = mlflow.tracking.MlflowClient()
        
        # Archive current production
        current_prod = client.get_latest_versions(
            model_name, stages=["Production"]
        )
        for old_model in current_prod:
            client.transition_model_version_stage(
                name=model_name,
                version=old_model.version,
                stage="Archived"
            )
            print(f"Archived v{old_model.version}")
        
        # Promote new version
        client.transition_model_version_stage(
            name=model_name,
            version=version,
            stage=stage
        )
        print(f"✓ Promoted {model_name} v{version} to {stage}")
    
    def load_production_model(self, model_name: str):
        """Load the current production model."""
        model = mlflow.pytorch.load_model(
            f"models:/{model_name}/Production"
        )
        return model
```

---

## Quick Revision Summary

| Area | Key Practice | Why |
|------|-------------|-----|
| **Code Structure** | src/ layout + configs | Maintainable, testable |
| **Configuration** | YAML + env override | Flexible, environment-aware |
| **Testing** | Unit + Integration + Perf | Catch bugs before production |
| **CI/CD** | GitHub Actions pipeline | Automated quality gates |
| **Quantization** | INT8 dynamic on CPU | 2-4× speedup, <1% drop |
| **Distillation** | Soft labels + temperature | Transfer "dark knowledge" |
| **Dockerization** | Multi-stage + non-root | Small image, secure |
| **Monitoring** | Confidence + latency + distribution | Catch silent failures |
| **Drift Detection** | PSI + KS test | Statistical rigor |
| **Model Registry** | MLflow + staging | Reproducible deployments |

### Interview Flashpoints
1. **Why multi-stage Docker builds?** — Build stage has compilers and dev tools; final image only has what's needed → much smaller (GB→MB), faster deploys
2. **How to detect model drift without labels?** — Monitor input distribution (PSI, KS test), prediction distribution, confidence distribution; label drift requires delayed feedback
3. **INT8 vs FP16 quantization?** — INT8: best for CPU (uses INT8 arithmetic); FP16: best for GPU (Tensor Cores, maintains range); FP16 often lossless, INT8 needs calibration
4. **What is the KL divergence term in distillation?** — Measures how much student's soft probability distribution diverges from teacher's; minimizing it aligns their probability distributions
5. **Why T² scaling in distillation loss?** — When computing gradients w.r.t. logits through softmax with temperature T, gradients are 1/T² smaller; multiply by T² to compensate and have consistent gradient magnitudes
6. **Blue-green deployment for ML?** — Run old and new model in parallel; route small % traffic to new; monitor metrics; gradually shift; allows instant rollback without downtime

---

## Master Guide Complete — Final Summary

```
Module  01: Text Preprocessing      → Foundation: Clean → Tokenize → Normalize
Module  02: Feature Engineering     → Sparse representations: BoW, TF-IDF, N-grams
Module  03: Word Embeddings         → Dense semantic vectors: W2V, GloVe, FastText
Module  04: Sequence Models         → Sequential memory: RNN → LSTM → GRU → Seq2Seq
Module  05: Attention Mechanisms    → Dynamic context: Bahdanau → Self-Attn → MHA
Module  06: Transformers            → Parallel architecture: BERT / GPT / T5 family
Module  07: Fine-Tuning             → Efficient adaptation: Full → LoRA → QLoRA → SFT
Module  08: NLP Tasks               → Applied NLP: Classification → NER → QA → MT
Module  09: System Design           → Production systems: APIs → Streams → Scale
Module  10: Evaluation              → Rigorous measurement: Metrics → Error → Fairness
Module  11: Production Readiness    → Operations: CI/CD → Quant → Monitor → Registry
```

> **You are now equipped to understand, implement, design, and deploy NLP systems at production scale.**

---

*This guide is complete. Return to [README](./README.md) for the full table of contents.*
