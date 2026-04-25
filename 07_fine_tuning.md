# Module 07 — Fine-Tuning Pre-trained Models

> **Prerequisites:** Module 06 (Transformers)  
> **Leads to:** NLP Tasks (Module 08)  
> **Interview Weight:** ⭐⭐⭐⭐⭐ (Production-critical — asked in all ML engineer interviews)

---

## Transfer Learning Paradigm

```
Pre-training (Expensive, done once):
  Massive corpus → Train LLM → Generalist model with world knowledge
  
Fine-tuning (Cheap, task-specific):
  Task-specific data → Adapt LLM → Specialist model

Key insight: Instead of training from scratch (months, millions $),
             fine-tune in hours on one GPU.
```

### Fine-tuning Strategies Overview

| Strategy | Params Trained | GPU Memory | Data Needed | Use Case |
|----------|---------------|------------|-------------|---------|
| Full Fine-tuning | All | High | Moderate | Maximum performance |
| Frozen Encoder | Head only | Low | Small | Very limited data |
| Layer-wise LR | All (graded) | High | Moderate | Stable fine-tuning |
| Adapter Tuning | ~1-5% | Low | Small | Efficient, modular |
| Prefix Tuning | ~0.1% | Very Low | Small | No weight modification |
| LoRA | ~0.1-1% | Very Low | Small | **Current standard** |
| QLoRA | ~0.1% | Minimal | Small | Large models on small GPU |

---

## 1. Full Fine-tuning

### Conceptual Understanding

Update **all** parameters of the pre-trained model on your task. Most data-efficient but requires significant compute.

### Implementation

```python
import torch
import torch.nn as nn
from torch.optim import AdamW
from torch.optim.lr_scheduler import get_linear_schedule_with_warmup
from transformers import (
    AutoTokenizer, AutoModelForSequenceClassification,
    AutoModelForTokenClassification, DataCollatorWithPadding
)
from torch.utils.data import Dataset, DataLoader
from sklearn.metrics import classification_report
import numpy as np
from typing import List, Dict, Optional


# ── Dataset ─────────────────────────────────────────────────
class TextClassificationDataset(Dataset):
    """
    Tokenized dataset for sequence classification.
    Handles variable-length sequences with padding.
    """
    
    def __init__(self, texts: List[str], 
                 labels: List[int],
                 tokenizer,
                 max_length: int = 512):
        self.texts = texts
        self.labels = labels
        self.tokenizer = tokenizer
        self.max_length = max_length
    
    def __len__(self) -> int:
        return len(self.texts)
    
    def __getitem__(self, idx: int) -> Dict:
        encoding = self.tokenizer(
            self.texts[idx],
            max_length=self.max_length,
            padding=False,        # Pad in collator (batch-level)
            truncation=True,
            return_tensors=None   # Return lists, not tensors
        )
        return {
            'input_ids': encoding['input_ids'],
            'attention_mask': encoding['attention_mask'],
            'labels': self.labels[idx]
        }


# ── Full Fine-tuning Trainer ─────────────────────────────────
class FullFineTuner:
    """
    Full fine-tuning with key production best practices:
    - Warmup schedule
    - Gradient accumulation (simulate large batch on small GPU)
    - Mixed precision (fp16/bf16) — 2× speed
    - Gradient clipping
    - Early stopping
    - Checkpointing
    """
    
    def __init__(self, model_name: str,
                 num_labels: int,
                 learning_rate: float = 2e-5,
                 warmup_ratio: float = 0.06,
                 weight_decay: float = 0.01,
                 max_epochs: int = 5,
                 batch_size: int = 32,
                 gradient_accumulation: int = 1,
                 max_grad_norm: float = 1.0,
                 use_fp16: bool = True,
                 device: str = None):
        
        self.device = torch.device(
            device or ('cuda' if torch.cuda.is_available() else 'cpu')
        )
        self.learning_rate = learning_rate
        self.warmup_ratio = warmup_ratio
        self.weight_decay = weight_decay
        self.max_epochs = max_epochs
        self.batch_size = batch_size
        self.gradient_accumulation = gradient_accumulation
        self.max_grad_norm = max_grad_norm
        self.use_fp16 = use_fp16 and torch.cuda.is_available()
        
        # Load model and tokenizer
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModelForSequenceClassification.from_pretrained(
            model_name, num_labels=num_labels
        ).to(self.device)
        
        # Mixed precision scaler
        self.scaler = torch.cuda.amp.GradScaler() if self.use_fp16 else None
    
    def setup_optimizer(self, total_steps: int):
        """
        AdamW with layer-wise learning rate decay.
        
        Why AdamW over Adam?
        - Adam: L2 regularization applied to gradient scale (buggy)
        - AdamW: Decoupled weight decay — actually applies regularization
        """
        # Separate parameters: no weight decay for biases and LayerNorm
        no_decay = ['bias', 'LayerNorm.weight', 'layer_norm.weight']
        
        optimizer_groups = [
            {
                'params': [p for n, p in self.model.named_parameters()
                          if not any(nd in n for nd in no_decay)],
                'weight_decay': self.weight_decay
            },
            {
                'params': [p for n, p in self.model.named_parameters()
                          if any(nd in n for nd in no_decay)],
                'weight_decay': 0.0
            }
        ]
        
        self.optimizer = AdamW(optimizer_groups, lr=self.learning_rate)
        
        # Linear warmup then linear decay
        warmup_steps = int(total_steps * self.warmup_ratio)
        self.scheduler = get_linear_schedule_with_warmup(
            self.optimizer,
            num_warmup_steps=warmup_steps,
            num_training_steps=total_steps
        )
    
    def train_epoch(self, loader: DataLoader) -> Dict:
        self.model.train()
        total_loss = 0
        correct = 0
        total = 0
        
        self.optimizer.zero_grad()
        
        for step, batch in enumerate(loader):
            input_ids = batch['input_ids'].to(self.device)
            attention_mask = batch['attention_mask'].to(self.device)
            labels = batch['labels'].to(self.device)
            
            # Mixed precision forward pass
            with torch.cuda.amp.autocast(enabled=self.use_fp16):
                outputs = self.model(
                    input_ids=input_ids,
                    attention_mask=attention_mask,
                    labels=labels
                )
                loss = outputs.loss / self.gradient_accumulation
            
            # Backward pass
            if self.use_fp16:
                self.scaler.scale(loss).backward()
            else:
                loss.backward()
            
            total_loss += loss.item() * self.gradient_accumulation
            preds = outputs.logits.argmax(dim=-1)
            correct += (preds == labels).sum().item()
            total += labels.size(0)
            
            # Gradient accumulation: only update every N steps
            if (step + 1) % self.gradient_accumulation == 0:
                if self.use_fp16:
                    self.scaler.unscale_(self.optimizer)
                
                # Gradient clipping
                torch.nn.utils.clip_grad_norm_(
                    self.model.parameters(), self.max_grad_norm
                )
                
                if self.use_fp16:
                    self.scaler.step(self.optimizer)
                    self.scaler.update()
                else:
                    self.optimizer.step()
                
                self.scheduler.step()
                self.optimizer.zero_grad()
        
        return {'loss': total_loss / len(loader), 'accuracy': correct / total}
    
    def evaluate(self, loader: DataLoader) -> Dict:
        self.model.eval()
        all_preds, all_labels = [], []
        total_loss = 0
        
        with torch.no_grad():
            for batch in loader:
                input_ids = batch['input_ids'].to(self.device)
                attention_mask = batch['attention_mask'].to(self.device)
                labels = batch['labels'].to(self.device)
                
                with torch.cuda.amp.autocast(enabled=self.use_fp16):
                    outputs = self.model(
                        input_ids=input_ids,
                        attention_mask=attention_mask,
                        labels=labels
                    )
                
                total_loss += outputs.loss.item()
                all_preds.extend(outputs.logits.argmax(dim=-1).cpu().numpy())
                all_labels.extend(labels.cpu().numpy())
        
        return {
            'loss': total_loss / len(loader),
            'accuracy': np.mean(np.array(all_preds) == np.array(all_labels)),
            'predictions': all_preds,
            'labels': all_labels
        }
    
    def fit(self, train_loader, val_loader,
            save_path: str = 'best_model'):
        total_steps = (len(train_loader) // self.gradient_accumulation) * self.max_epochs
        self.setup_optimizer(total_steps)
        
        best_val_loss = float('inf')
        patience = 3
        patience_counter = 0
        
        for epoch in range(self.max_epochs):
            train_metrics = self.train_epoch(train_loader)
            val_metrics = self.evaluate(val_loader)
            
            print(f"Epoch {epoch+1}/{self.max_epochs}")
            print(f"  Train: loss={train_metrics['loss']:.4f}, "
                  f"acc={train_metrics['accuracy']:.4f}")
            print(f"  Val:   loss={val_metrics['loss']:.4f}, "
                  f"acc={val_metrics['accuracy']:.4f}")
            
            if val_metrics['loss'] < best_val_loss:
                best_val_loss = val_metrics['loss']
                patience_counter = 0
                self.model.save_pretrained(save_path)
                self.tokenizer.save_pretrained(save_path)
                print(f"  → Saved best model to '{save_path}'")
            else:
                patience_counter += 1
                if patience_counter >= patience:
                    print(f"Early stopping at epoch {epoch+1}")
                    break
        
        return self.model
```

---

## 2. LoRA — Low-Rank Adaptation

### Conceptual Understanding

LoRA (Hu et al., 2021) freezes the pre-trained model weights and injects **trainable low-rank decomposition matrices** into each Transformer layer. 

**Core idea:** Large models have low "intrinsic dimensionality" — the actual changes needed for adaptation live in a much lower-dimensional subspace.

```
Original weight matrix update:
  W₀ + ΔW    ← ΔW is full d×d matrix (millions of params)

LoRA approximation:
  W₀ + BA   where B ∈ ℝᵈˣʳ, A ∈ ℝʳˣᵈ, r << d

Example: d=768, r=8
  ΔW params:  768 × 768 = 589,824
  LoRA params: 768×8 + 8×768 = 12,288  ← 48× fewer!
```

### Mathematical Foundation

```
Forward pass with LoRA:
  h = W₀x + ΔWx = W₀x + BAx

Initialization:
  A ~ N(0, σ²)    (random Gaussian)
  B = 0            (so ΔW = BA = 0 at start → same as original model)

Scaling:
  ΔW = (α/r) × BA    where α is a hyperparameter
  (α/r scaling = implicit learning rate tuning for the adapter)
```

### Implementation

```python
import torch
import torch.nn as nn
import math
from typing import Optional


class LoRALinear(nn.Module):
    """
    LoRA wrapper around nn.Linear.
    Keeps original weights frozen; adds trainable A and B matrices.
    """
    
    def __init__(self, original_linear: nn.Linear,
                 rank: int = 8,
                 alpha: float = 16.0,
                 dropout: float = 0.0):
        """
        Args:
            original_linear: The pre-trained linear layer to adapt
            rank: Rank of the low-rank decomposition (r)
            alpha: Scaling factor (α). Effective scale = α/r
            dropout: Dropout on LoRA input
        """
        super().__init__()
        
        self.original = original_linear
        self.rank = rank
        self.scaling = alpha / rank
        
        in_features = original_linear.in_features
        out_features = original_linear.out_features
        
        # Freeze original weights
        for param in self.original.parameters():
            param.requires_grad = False
        
        # LoRA matrices
        self.lora_A = nn.Linear(in_features, rank, bias=False)
        self.lora_B = nn.Linear(rank, out_features, bias=False)
        self.lora_dropout = nn.Dropout(dropout)
        
        # Initialize: A ~ N(0, σ²), B = 0
        nn.init.kaiming_uniform_(self.lora_A.weight, a=math.sqrt(5))
        nn.init.zeros_(self.lora_B.weight)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Original frozen computation
        base_output = self.original(x)
        
        # LoRA adaptation: B(A(dropout(x))) * scaling
        lora_output = self.lora_B(self.lora_A(self.lora_dropout(x)))
        
        return base_output + lora_output * self.scaling
    
    def merge_weights(self) -> nn.Linear:
        """
        Merge LoRA weights into base model for inference.
        After merging: inference is same speed as original model!
        """
        merged = nn.Linear(
            self.original.in_features,
            self.original.out_features,
            bias=self.original.bias is not None
        )
        # W_merged = W₀ + BA * scaling
        merged.weight = nn.Parameter(
            self.original.weight + 
            (self.lora_B.weight @ self.lora_A.weight) * self.scaling
        )
        if self.original.bias is not None:
            merged.bias = nn.Parameter(self.original.bias.clone())
        return merged


def apply_lora_to_model(model: nn.Module,
                         target_modules: list = ['q_proj', 'v_proj'],
                         rank: int = 8,
                         alpha: float = 16.0,
                         dropout: float = 0.05) -> nn.Module:
    """
    Apply LoRA to specified modules in a model.
    
    Best practice targets:
    - Attention: q_proj, v_proj (sometimes k_proj, o_proj too)
    - Avoidng FFN modules (less impact on performance)
    """
    trainable_params = 0
    all_params = 0
    
    for name, module in model.named_modules():
        if isinstance(module, nn.Linear):
            all_params += module.weight.numel()
            
            # Check if this module should get LoRA
            if any(target in name for target in target_modules):
                parent_name, child_name = name.rsplit('.', 1)
                parent = model.get_submodule(parent_name)
                
                lora_layer = LoRALinear(module, rank, alpha, dropout)
                setattr(parent, child_name, lora_layer)
                
                # Only LoRA params are trainable
                trainable_params += (
                    lora_layer.lora_A.weight.numel() +
                    lora_layer.lora_B.weight.numel()
                )
    
    print(f"Trainable params: {trainable_params:,} / {all_params:,} "
          f"({100 * trainable_params / all_params:.2f}%)")
    return model


# ── Using PEFT Library (Production) ────────────────────────
def peft_lora_demo():
    """
    HuggingFace PEFT library — production LoRA implementation.
    pip install peft
    """
    from peft import (
        get_peft_model, LoraConfig, TaskType,
        PeftModel, prepare_model_for_kbit_training
    )
    from transformers import AutoModelForSequenceClassification
    
    model_name = "bert-base-uncased"
    model = AutoModelForSequenceClassification.from_pretrained(
        model_name, num_labels=2
    )
    
    # LoRA configuration
    lora_config = LoraConfig(
        task_type=TaskType.SEQ_CLS,
        r=8,                          # Rank
        lora_alpha=16,               # Alpha (scaling = alpha/r = 2)
        target_modules=["query", "key", "value"],  # Which layers to adapt
        lora_dropout=0.05,
        bias="none",                  # Don't add bias to LoRA
        modules_to_save=["classifier"]  # Train classifier head fully
    )
    
    # Wrap model with LoRA
    peft_model = get_peft_model(model, lora_config)
    peft_model.print_trainable_parameters()
    
    # After training, save only the LoRA adapters (tiny!)
    # peft_model.save_pretrained("lora_adapters/")
    
    # Load: merge adapters with base model
    # loaded = PeftModel.from_pretrained(base_model, "lora_adapters/")
    # merged = loaded.merge_and_unload()  # Full model ready for inference
    
    return peft_model
```

---

## 3. QLoRA — Quantized LoRA

### Conceptual Understanding

QLoRA (Dettmers et al., 2023) enables fine-tuning of **very large models** (65B+) on a single consumer GPU by combining:

1. **4-bit NormalFloat quantization** (NF4) — store base model in 4-bit
2. **Double Quantization** — quantize the quantization constants too
3. **Paged Optimizers** — use unified CPU/GPU memory for optimizer states
4. **LoRA** on top of quantized base — only adapters in full precision

```
65B model memory:
  FP16:  ~130 GB VRAM (impossible on single GPU)
  QLoRA:  ~48 GB VRAM (fits on 2× A100 80GB)
  
7B model memory:
  FP16:  ~14 GB
  QLoRA: ~6 GB  (fits on single 8GB GPU!)
```

```python
def qlora_setup_demo():
    """
    QLoRA setup with bitsandbytes + PEFT.
    pip install bitsandbytes peft transformers accelerate
    """
    from transformers import AutoModelForCausalLM, BitsAndBytesConfig
    from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
    
    # 4-bit quantization config
    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,                   # 4-bit quantization
        bnb_4bit_compute_dtype=torch.bfloat16,  # Compute in bf16
        bnb_4bit_quant_type="nf4",           # NormalFloat4 (better than int4)
        bnb_4bit_use_double_quant=True,       # Double quantization
    )
    
    # Load model in 4-bit
    model = AutoModelForCausalLM.from_pretrained(
        "meta-llama/Llama-2-7b-hf",  # or any large model
        quantization_config=bnb_config,
        device_map="auto",           # Automatic GPU placement
        trust_remote_code=True
    )
    
    # Prepare for k-bit training (handles frozen weights, upcasting, etc.)
    model = prepare_model_for_kbit_training(
        model,
        use_gradient_checkpointing=True  # Saves more memory
    )
    
    # Add LoRA adapters (only these train in fp32/bf16)
    lora_config = LoraConfig(
        r=64,
        lora_alpha=16,
        target_modules=[
            "q_proj", "k_proj", "v_proj", "o_proj",  # Attention
            "gate_proj", "up_proj", "down_proj"        # FFN (SwiGLU)
        ],
        lora_dropout=0.05,
        bias="none",
        task_type="CAUSAL_LM"
    )
    
    model = get_peft_model(model, lora_config)
    model.print_trainable_parameters()
    
    return model
```

---

## 4. Other PEFT Methods

### Prefix Tuning

```python
class PrefixTuning(nn.Module):
    """
    Prefix Tuning (Li & Liang, 2021).
    
    Instead of modifying weights, prepend LEARNED prefix tokens
    to the key and value matrices at each attention layer.
    
    Model input:    [prefix_tokens] + [actual_tokens]
    Prefix tokens are virtual — they don't appear in output.
    """
    
    def __init__(self, num_prefix_tokens: int,
                 d_model: int,
                 num_layers: int,
                 num_heads: int):
        super().__init__()
        
        self.num_prefix_tokens = num_prefix_tokens
        self.num_layers = num_layers
        
        # Learnable prefix embeddings for K and V in each layer
        # Shape: (num_layers, 2, num_prefix_tokens, d_model)
        # 2 = key and value
        self.prefix_embeddings = nn.Parameter(
            torch.randn(num_layers, 2, num_prefix_tokens, d_model)
        )
        
        # Reparameterization MLP (prevents training instability)
        hidden_dim = d_model * 2
        self.mlp = nn.Sequential(
            nn.Linear(d_model, hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, num_layers * 2 * d_model)
        )
    
    def get_prefix_for_layer(self, layer_idx: int) -> tuple:
        """Get prefix key and value tensors for a specific layer."""
        prefix_k = self.prefix_embeddings[layer_idx, 0]  # (prefix_len, d_model)
        prefix_v = self.prefix_embeddings[layer_idx, 1]
        return prefix_k, prefix_v


### Prompt Tuning

class SoftPromptTuning(nn.Module):
    """
    Prompt Tuning (Lester et al., 2021).
    
    Simplest PEFT: Only learn k soft prompt tokens prepended to input.
    Works well for T5-sized models and larger.
    
    Frozen model + Learnable: [P₁, P₂, ..., Pₖ] + [actual tokens]
    """
    
    def __init__(self, num_prompt_tokens: int, 
                 d_model: int):
        super().__init__()
        self.prompt_embeddings = nn.Parameter(
            torch.randn(num_prompt_tokens, d_model)
        )
    
    def forward(self, input_embeds: torch.Tensor) -> torch.Tensor:
        """
        Prepend soft prompts to input embeddings.
        input_embeds: (batch, seq_len, d_model)
        Returns:      (batch, num_prompts + seq_len, d_model)
        """
        batch_size = input_embeds.size(0)
        prompts = self.prompt_embeddings.unsqueeze(0).expand(batch_size, -1, -1)
        return torch.cat([prompts, input_embeds], dim=1)
```

---

## 5. SFT + RLHF (Instruction Fine-tuning)

### The Modern LLM Alignment Pipeline

```
Stage 1: Pre-training
  Massive text → Next token prediction → Foundation model

Stage 2: Supervised Fine-Tuning (SFT)
  (instruction, response) pairs → Train to follow instructions
  → SFT model

Stage 3: RLHF (Reinforcement Learning from Human Feedback)
  a) Collect preference data: human ranks responses A vs B
  b) Train Reward Model: predicts human preference score
  c) PPO fine-tuning: optimize SFT model to maximize reward
  → Aligned model (ChatGPT, Claude, etc.)

Stage 4: Constitutional AI / RLAIF (Alternative to RLHF)
  Use AI feedback instead of human feedback (cheaper, more scalable)
```

```python
from datasets import Dataset as HFDataset
from trl import SFTTrainer, DataCollatorForCompletionOnlyLM
from transformers import TrainingArguments


def sft_training_demo():
    """
    Supervised Fine-Tuning with TRL library.
    pip install trl
    """
    from trl import SFTTrainer
    from peft import LoraConfig
    from transformers import TrainingArguments, AutoModelForCausalLM
    
    # Prepare instruction dataset
    def format_instruction(sample: dict) -> str:
        """Format (instruction, response) into training string."""
        return f"""### Instruction:
{sample['instruction']}

### Response:
{sample['output']}"""
    
    # Training args
    training_args = TrainingArguments(
        output_dir="sft_output",
        num_train_epochs=3,
        per_device_train_batch_size=4,
        gradient_accumulation_steps=4,
        learning_rate=2e-4,
        warmup_ratio=0.03,
        lr_scheduler_type="cosine",
        fp16=True,
        logging_steps=10,
        save_strategy="epoch",
        evaluation_strategy="epoch",
        load_best_model_at_end=True,
        report_to="none"  # or "wandb" for logging
    )
    
    lora_config = LoraConfig(
        r=64, lora_alpha=16,
        target_modules=["q_proj", "v_proj"],
        lora_dropout=0.05, bias="none",
        task_type="CAUSAL_LM"
    )
    
    print("SFTTrainer configuration:")
    print(f"  Epochs: {training_args.num_train_epochs}")
    print(f"  Batch: {training_args.per_device_train_batch_size}")
    print(f"  Grad accum: {training_args.gradient_accumulation_steps}")
    print(f"  Effective batch: "
          f"{training_args.per_device_train_batch_size * training_args.gradient_accumulation_steps}")
```

---

## 6. Hyperparameter Guide for Fine-tuning

### Recommended Starting Points

```
BERT/RoBERTa classification:
  learning_rate:     2e-5 to 5e-5
  batch_size:        16 or 32
  epochs:            3 to 5
  warmup_ratio:      0.06
  weight_decay:      0.01
  max_length:        128 or 256 (512 if long docs)

LoRA for LLMs:
  rank (r):          8, 16, 32, 64 (higher = more expressive, more params)
  alpha:             16, 32 (or r × 2)
  dropout:           0.05
  learning_rate:     1e-4 to 3e-4 (higher than full fine-tuning!)
  optimizer:         paged_adamw_32bit (with QLoRA)
```

### Layer-wise Learning Rate Decay (LLRD)

```python
def get_llrd_optimizer_groups(model: nn.Module,
                               base_lr: float = 2e-5,
                               decay_factor: float = 0.9) -> list:
    """
    Layer-wise Learning Rate Decay.
    
    Intuition: Lower layers contain more general features (don't need much change).
               Higher layers are more task-specific (can change more).
    
    Layer 0 (embedding): lr × decay^(num_layers)   → smallest LR
    Layer N (top):       lr                         → largest LR
    """
    groups = []
    
    # Embedding layers
    embedding_params = [
        p for n, p in model.named_parameters() 
        if 'embedding' in n.lower() and p.requires_grad
    ]
    groups.append({'params': embedding_params, 'lr': base_lr * (decay_factor ** 12)})
    
    # Transformer layers
    num_layers = model.config.num_hidden_layers
    for layer_idx in range(num_layers):
        layer_params = [
            p for n, p in model.named_parameters()
            if f'layer.{layer_idx}.' in n and p.requires_grad
        ]
        layer_lr = base_lr * (decay_factor ** (num_layers - layer_idx))
        groups.append({'params': layer_params, 'lr': layer_lr})
    
    # Classifier head — full learning rate
    head_params = [
        p for n, p in model.named_parameters()
        if 'classifier' in n and p.requires_grad
    ]
    groups.append({'params': head_params, 'lr': base_lr})
    
    return groups
```

---

## 7. Domain Adaptation

### Continued Pre-training

Before task fine-tuning, continue MLM pre-training on **domain-specific text** (medical notes, legal documents, code):

```python
from transformers import (
    AutoModelForMaskedLM, DataCollatorForLanguageModeling,
    Trainer, TrainingArguments, AutoTokenizer
)
from datasets import load_dataset


def domain_adaptation_demo():
    """
    Domain adaptation via continued pre-training with MLM.
    Strategy:
    1. Load BERT
    2. Continue MLM on domain corpus (no task labels needed!)
    3. Then fine-tune on downstream task
    
    Result: Huge improvements for domain-specific tasks
    Examples: BioBERT (medical), LegalBERT, FinBERT (finance), CodeBERT
    """
    model_name = "bert-base-uncased"
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForMaskedLM.from_pretrained(model_name)
    
    # Domain-specific text (e.g., medical records, legal docs)
    domain_texts = [
        "The patient presents with acute myocardial infarction...",
        "The defendant filed a motion for summary judgment...",
        # ... thousands of domain documents
    ]
    
    def tokenize_function(examples):
        return tokenizer(
            examples['text'],
            truncation=True,
            max_length=512,
            padding=False
        )
    
    # MLM data collator: automatically masks 15% of tokens
    data_collator = DataCollatorForLanguageModeling(
        tokenizer=tokenizer,
        mlm=True,
        mlm_probability=0.15
    )
    
    training_args = TrainingArguments(
        output_dir="domain_adapted_bert",
        num_train_epochs=5,
        per_device_train_batch_size=32,
        learning_rate=1e-4,  # Higher LR for pre-training
        save_strategy="epoch",
        fp16=True
    )
    
    print("Domain adaptation config:")
    print(f"  Starting from: {model_name}")
    print(f"  Task: MLM (no labels needed)")
    print(f"  Expected: Better downstream performance on domain tasks")
```

---

## PEFT Methods Comparison

| Method | Trainable Params | Memory | Speed | When to Use |
|--------|-----------------|--------|-------|-------------|
| **Full Fine-tuning** | 100% | High | Moderate | Maximum performance, enough data |
| **Frozen + Head** | 1-5% | Low | Fast | Very little data, feature extraction |
| **Adapter Tuning** | 1-5% | Low | Slightly slower (extra layers) | Modular adapters per task |
| **Prefix Tuning** | ~0.1% | Very Low | Same speed | When can't modify base model |
| **Prompt Tuning** | ~0.01% | Minimal | Same speed | Large models (>10B), soft prompting |
| **LoRA** | 0.1-1% | Very Low | Same speed | **Current standard** for LLMs |
| **QLoRA** | 0.1-1% | Minimal | Slightly slower | Large models on small GPU |

---

## Quick Revision Summary

| Concept | Key Idea | Interview Point |
|---------|---------|----------------|
| **Full Fine-tuning** | Update all weights on task data | Most powerful but expensive |
| **AdamW** | Decoupled weight decay | Better than Adam for transformers |
| **Warmup** | Slowly increase LR at start | Prevents early divergence |
| **LoRA** | ΔW ≈ BA (low-rank) | Frozen base + trainable adapters |
| **QLoRA** | 4-bit base + LoRA adapters | Fine-tune 65B on one GPU |
| **LLRD** | Lower LR for lower layers | General features → less change |
| **SFT** | Learn instruction → response | First step in alignment |
| **RLHF** | Human preference → reward → RL | How ChatGPT was made |

### Interview Flashpoints
1. **Why LoRA works?** — LLMs have "low intrinsic dimension" for adaptation; weight changes ΔW lie in low-rank subspace
2. **LoRA rank choice?** — Higher rank = more expressive = more params; start with 8-16, increase if underfitting
3. **Why A initialized as Gaussian and B as zero?** — So ΔW = BA = 0 at start; training begins from pre-trained weights (not random)
4. **When NOT to use LoRA?** — When you need maximum performance and have enough data/compute for full fine-tuning
5. **What is gradient checkpointing?** — Don't store intermediate activations; recompute during backward pass; saves ~70% memory at ~30% speed cost
6. **Why warmup?** — Optimizer statistics (Adam's m, v) are unreliable early; large LR with bad estimates = divergence

---

*Next: [Module 08 — NLP Tasks](./08_nlp_tasks.md)*
