# Module 06 — Transformers: BERT, GPT, T5 & Architecture Deep-Dive

> **Prerequisites:** Module 05 (Attention Mechanisms)  
> **Leads to:** Fine-Tuning (Module 07)  
> **Interview Weight:** ⭐⭐⭐⭐⭐ (Most critical module — tested extensively)

---

## The Transformer Revolution

The paper "Attention Is All You Need" (Vaswani et al., 2017) replaced recurrence entirely with attention. Key advantages over LSTM:

| Aspect | LSTM | Transformer |
|--------|------|-------------|
| Parallelism | Sequential (cannot parallelize) | Fully parallel |
| Long-range deps | Degrades with distance | Direct attention any distance |
| Training speed | Slow | Fast (GPU-optimized matmuls) |
| Positional info | Inherent (sequential) | Requires positional encoding |
| Complexity | O(n·d²) | O(n²·d) — quadratic in n |

---

## 1. The Transformer Architecture

### Complete Architecture Overview

```
                        ┌──────────────────────────────┐
                        │         TRANSFORMER           │
                        │                              │
         ┌──────────────┤       ENCODER-DECODER        ├──────────────┐
         │              └──────────────────────────────┘              │
         │                                                            │
    ┌────▼────┐                                               ┌───────▼──────┐
    │ ENCODER │ × N_encoder                                   │   DECODER    │ × N_decoder
    │  Block  │                                               │    Block     │
    ├─────────┤                                               ├──────────────┤
    │Layer    │                                               │  Layer Norm  │
    │Norm     │                                               │      ↑       │
    │  ↑      │                                               │  FFN + Res.  │
    │  FFN    │                                               │      ↑       │
    │  + Res. │                                               │  Layer Norm  │
    │  ↑      │                                               │      ↑       │
    │Layer    │  ─── encoder output ───────────────────────▶  │Cross-Attn   │
    │Norm     │                                               │  + Res.     │
    │  ↑      │                                               │      ↑       │
    │Self-Attn│                                               │  Layer Norm  │
    │+ Residual│                                              │      ↑       │
    └─────────┘                                               │Masked Self   │
                                                              │Attn + Res.   │
         ↑                                                    └──────────────┘
    ┌────┴───────────────┐                                          ↑
    │  Input Embeddings  │                               ┌──────────┴──────────┐
    │+ Positional Enc.   │                               │   Output Embeddings  │
    └────────────────────┘                               │  + Positional Enc.  │
                                                         └─────────────────────┘
```

### 1.1 Positional Encoding

Since Transformers process all tokens in parallel, they have no inherent sense of order. Positional encodings inject position information.

**Sinusoidal Positional Encoding (original paper):**
```
PE(pos, 2i)   = sin(pos / 10000^(2i/d_model))
PE(pos, 2i+1) = cos(pos / 10000^(2i/d_model))

Properties:
- Each position gets a unique encoding
- Encodings have bounded magnitude
- Can extrapolate to unseen lengths
- Linear relationships between nearby positions
```

```python
import torch
import torch.nn as nn
import math
import numpy as np


class SinusoidalPositionalEncoding(nn.Module):
    """
    Fixed (non-learnable) sinusoidal positional encoding.
    Used in the original Transformer paper.
    """
    
    def __init__(self, d_model: int, max_seq_len: int = 5000,
                 dropout: float = 0.1):
        super().__init__()
        self.dropout = nn.Dropout(dropout)
        
        # Create encoding matrix (max_seq_len × d_model)
        pe = torch.zeros(max_seq_len, d_model)
        position = torch.arange(0, max_seq_len, dtype=torch.float).unsqueeze(1)
        
        # Frequency terms: 1 / 10000^(2i/d_model)
        div_term = torch.exp(
            torch.arange(0, d_model, 2, dtype=torch.float) * 
            -(math.log(10000.0) / d_model)
        )
        
        # Even dimensions: sin; odd dimensions: cos
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        
        # Register as buffer (not a parameter — not updated by optimizer)
        pe = pe.unsqueeze(0)  # (1, max_seq_len, d_model)
        self.register_buffer('pe', pe)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: (batch, seq_len, d_model) — input embeddings
        Returns:
            x + positional encodings
        """
        x = x + self.pe[:, :x.size(1), :]
        return self.dropout(x)


class LearnablePositionalEncoding(nn.Module):
    """
    Learnable positional embeddings (used by BERT, GPT-2).
    Simpler but doesn't extrapolate beyond trained length.
    """
    
    def __init__(self, d_model: int, max_seq_len: int = 512,
                 dropout: float = 0.1):
        super().__init__()
        self.pos_embedding = nn.Embedding(max_seq_len, d_model)
        self.dropout = nn.Dropout(dropout)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        seq_len = x.size(1)
        positions = torch.arange(seq_len, device=x.device).unsqueeze(0)
        return self.dropout(x + self.pos_embedding(positions))
```

### 1.2 Feed-Forward Network

Each Transformer layer has a position-wise feed-forward network:

```
FFN(x) = max(0, xW₁ + b₁)W₂ + b₂   ← ReLU activation (original)
       = GELU(xW₁ + b₁)W₂ + b₂      ← GELU (BERT, GPT-2, modern)

Typical expansion: d_ff = 4 × d_model
(e.g., d_model=512 → d_ff=2048)
```

```python
class FeedForwardNetwork(nn.Module):
    """
    Position-wise FFN — applied independently to each position.
    """
    
    def __init__(self, d_model: int, d_ff: int = None, 
                 dropout: float = 0.1,
                 activation: str = 'gelu'):
        super().__init__()
        d_ff = d_ff or 4 * d_model
        
        self.linear1 = nn.Linear(d_model, d_ff)
        self.linear2 = nn.Linear(d_ff, d_model)
        self.dropout = nn.Dropout(dropout)
        
        if activation == 'relu':
            self.activation = nn.ReLU()
        elif activation == 'gelu':
            self.activation = nn.GELU()
        elif activation == 'swish':
            self.activation = nn.SiLU()  # Swish = x * sigmoid(x)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        x: (batch, seq_len, d_model)
        Each position processed independently and identically.
        """
        return self.linear2(self.dropout(self.activation(self.linear1(x))))
```

### 1.3 Full Encoder Block

```python
from typing import Optional, Tuple


class EncoderBlock(nn.Module):
    """
    Single Transformer Encoder Block:
    
    x → LayerNorm → Self-Attention → Residual → 
      → LayerNorm → FFN → Residual → output
    
    Pre-LN (modern, more stable):
      x + Attn(LayerNorm(x)) + FFN(LayerNorm(x + Attn(LayerNorm(x))))
    
    Post-LN (original paper, harder to train):
      LayerNorm(x + Attn(x)) + FFN(LayerNorm(x + Attn(x)))
    """
    
    def __init__(self, d_model: int = 512, 
                 num_heads: int = 8,
                 d_ff: int = 2048,
                 dropout: float = 0.1,
                 pre_norm: bool = True):
        super().__init__()
        
        self.self_attn = MultiHeadAttention(d_model, num_heads, dropout)
        self.ffn = FeedForwardNetwork(d_model, d_ff, dropout)
        
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.dropout = nn.Dropout(dropout)
        self.pre_norm = pre_norm
    
    def forward(self, x: torch.Tensor, 
                mask: Optional[torch.Tensor] = None) -> Tuple:
        if self.pre_norm:
            # Pre-LN (more stable gradients)
            attn_out, weights = self.self_attn(
                self.norm1(x), self.norm1(x), self.norm1(x), mask
            )
            x = x + self.dropout(attn_out)
            x = x + self.dropout(self.ffn(self.norm2(x)))
        else:
            # Post-LN (original paper)
            attn_out, weights = self.self_attn(x, x, x, mask)
            x = self.norm1(x + self.dropout(attn_out))
            x = self.norm2(x + self.dropout(self.ffn(x)))
        
        return x, weights


class TransformerEncoder(nn.Module):
    """Stack of N encoder blocks."""
    
    def __init__(self, vocab_size: int,
                 d_model: int = 512,
                 num_heads: int = 8,
                 num_layers: int = 6,
                 d_ff: int = 2048,
                 max_seq_len: int = 512,
                 dropout: float = 0.1):
        super().__init__()
        
        self.embedding = nn.Embedding(vocab_size, d_model, padding_idx=0)
        self.pos_encoding = SinusoidalPositionalEncoding(
            d_model, max_seq_len, dropout
        )
        
        self.layers = nn.ModuleList([
            EncoderBlock(d_model, num_heads, d_ff, dropout)
            for _ in range(num_layers)
        ])
        self.norm = nn.LayerNorm(d_model)
    
    def forward(self, src: torch.Tensor, 
                mask: Optional[torch.Tensor] = None) -> Tuple:
        """
        src: (batch, seq_len) token ids
        Returns:
            output: (batch, seq_len, d_model)
            all_weights: list of attention weight tensors per layer
        """
        x = self.pos_encoding(self.embedding(src) * math.sqrt(self.d_model 
                if hasattr(self, 'd_model') else 512))
        
        all_weights = []
        for layer in self.layers:
            x, weights = layer(x, mask)
            all_weights.append(weights)
        
        return self.norm(x), all_weights
```

---

## 2. BERT — Bidirectional Encoder Representations

### Architecture
- **Encoder-only** (no decoder)
- **Bidirectional** — each token attends to ALL other tokens (no causal mask)
- **Pre-trained** with Masked Language Modeling (MLM) + Next Sentence Prediction (NSP)

### Pre-training Tasks

**Masked Language Modeling (MLM):**
```
Input:  "The [MASK] sat on the mat"
Target: "cat"

15% of tokens are masked:
  80%: replaced with [MASK]
  10%: replaced with random word
  10%: kept as-is
(Prevents model from just learning to predict [MASK] tokens)
```

**Next Sentence Prediction (NSP):**
```
[CLS] First sentence [SEP] Second sentence [SEP]
Label: IsNext (1) or NotNext (0)
```
*(NSP was later shown to be less useful — RoBERTa removed it)*

### BERT Variants

| Model | Layers | Heads | Hidden | Params | Use Case |
|-------|--------|-------|--------|--------|----------|
| BERT-base | 12 | 12 | 768 | 110M | Standard tasks |
| BERT-large | 24 | 16 | 1024 | 340M | Better performance |
| RoBERTa-base | 12 | 12 | 768 | 125M | Better pre-training |
| DistilBERT | 6 | 12 | 768 | 66M | 40% smaller, 97% of BERT |
| ALBERT | 12 | 12 | 768 | 11M | Parameter sharing |
| DeBERTa-v3 | 12 | 12 | 768 | 184M | SOTA on many benchmarks |

### Implementation with HuggingFace

```python
from transformers import (
    BertTokenizer, BertModel, BertForSequenceClassification,
    BertForTokenClassification, BertForQuestionAnswering,
    AutoTokenizer, AutoModel, AutoModelForSequenceClassification
)
import torch


# ── BERT Feature Extraction ─────────────────────────────────
class BERTFeatureExtractor:
    """
    Use BERT as a feature extractor (frozen weights).
    Extract contextual embeddings for downstream tasks.
    """
    
    def __init__(self, model_name: str = 'bert-base-uncased',
                 device: str = None):
        self.device = device or ('cuda' if torch.cuda.is_available() else 'cpu')
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModel.from_pretrained(model_name)
        self.model = self.model.to(self.device)
        self.model.eval()
    
    def get_embeddings(self, texts: list,
                        strategy: str = 'cls',
                        max_length: int = 512) -> torch.Tensor:
        """
        Get sentence embeddings from BERT.
        
        strategy:
            'cls'       → [CLS] token embedding (BERT's sentence repr)
            'mean'      → Mean of all token embeddings (usually better)
            'mean_last4' → Mean of last 4 layers averaged (more info)
        """
        encoded = self.tokenizer(
            texts,
            max_length=max_length,
            padding=True,
            truncation=True,
            return_tensors='pt'
        )
        
        input_ids = encoded['input_ids'].to(self.device)
        attention_mask = encoded['attention_mask'].to(self.device)
        
        with torch.no_grad():
            outputs = self.model(
                input_ids=input_ids,
                attention_mask=attention_mask,
                output_hidden_states=True  # Get all layer outputs
            )
        
        if strategy == 'cls':
            # [CLS] token — first token, aggregates sentence info
            return outputs.last_hidden_state[:, 0, :]
        
        elif strategy == 'mean':
            # Mean of non-padding tokens
            token_embeddings = outputs.last_hidden_state
            mask_expanded = attention_mask.unsqueeze(-1).float()
            sum_embeddings = (token_embeddings * mask_expanded).sum(1)
            sum_mask = mask_expanded.sum(1).clamp(min=1e-9)
            return sum_embeddings / sum_mask
        
        elif strategy == 'mean_last4':
            # Average last 4 hidden states, then mean pool
            hidden_states = outputs.hidden_states  # tuple of (batch, seq, dim)
            last_4 = torch.stack(hidden_states[-4:]).mean(0)
            mask_expanded = attention_mask.unsqueeze(-1).float()
            sum_embeddings = (last_4 * mask_expanded).sum(1)
            sum_mask = mask_expanded.sum(1).clamp(min=1e-9)
            return sum_embeddings / sum_mask


# ── BERT for Classification ─────────────────────────────────
class BERTClassifier(nn.Module):
    """
    Fine-tuned BERT for sequence classification.
    BERT handles [CLS] + sentence + [SEP] structure.
    """
    
    def __init__(self, num_classes: int,
                 model_name: str = 'bert-base-uncased',
                 dropout: float = 0.3,
                 freeze_bert: bool = False):
        super().__init__()
        
        self.bert = BertModel.from_pretrained(model_name)
        
        if freeze_bert:
            # Freeze BERT — only train classifier head
            for param in self.bert.parameters():
                param.requires_grad = False
        
        hidden_size = self.bert.config.hidden_size  # 768 for base
        
        self.classifier = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(hidden_size, hidden_size // 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_size // 2, num_classes)
        )
    
    def forward(self, input_ids: torch.Tensor,
                attention_mask: torch.Tensor,
                token_type_ids: Optional[torch.Tensor] = None) -> torch.Tensor:
        outputs = self.bert(
            input_ids=input_ids,
            attention_mask=attention_mask,
            token_type_ids=token_type_ids
        )
        # Use [CLS] representation
        cls_output = outputs.last_hidden_state[:, 0, :]
        return self.classifier(cls_output)
```

---

## 3. GPT — Generative Pre-trained Transformer

### Architecture
- **Decoder-only** (no encoder)
- **Causal (unidirectional)** — each token only sees previous tokens
- **Pre-trained** with standard Language Modeling (predict next token)
- **Autoregressive generation** — generate one token at a time

### GPT Family Evolution

| Model | Params | Context | Key Innovation |
|-------|--------|---------|---------------|
| GPT-1 | 117M | 512 | Unsupervised pre-training + fine-tuning |
| GPT-2 | 1.5B | 1024 | Scale → emergent zero-shot abilities |
| GPT-3 | 175B | 2048 | Few-shot learning, prompt engineering |
| GPT-4 | ~1T est | 8K-128K | Multimodal, RLHF alignment |
| ChatGPT | ~20B? | 4K | RLHF fine-tuned for dialogue |

### Decoder Block Implementation

```python
class DecoderBlock(nn.Module):
    """
    GPT-style Decoder-only block.
    Uses ONLY masked self-attention (no cross-attention since no encoder).
    """
    
    def __init__(self, d_model: int = 768,
                 num_heads: int = 12,
                 d_ff: int = 3072,
                 dropout: float = 0.1):
        super().__init__()
        
        # Causal self-attention
        self.self_attn = MultiHeadAttention(d_model, num_heads, dropout)
        self.ffn = FeedForwardNetwork(d_model, d_ff, dropout, activation='gelu')
        
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.dropout = nn.Dropout(dropout)
    
    def forward(self, x: torch.Tensor,
                causal_mask: torch.Tensor,
                padding_mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        # Combine causal and padding masks
        mask = causal_mask
        if padding_mask is not None:
            mask = mask | padding_mask
        
        # Pre-LN style (more stable)
        attn_out, _ = self.self_attn(
            self.norm1(x), self.norm1(x), self.norm1(x), mask
        )
        x = x + self.dropout(attn_out)
        x = x + self.dropout(self.ffn(self.norm2(x)))
        return x


class GPTLanguageModel(nn.Module):
    """
    GPT-style decoder-only language model.
    """
    
    def __init__(self, vocab_size: int,
                 d_model: int = 768,
                 num_heads: int = 12,
                 num_layers: int = 12,
                 max_seq_len: int = 1024,
                 dropout: float = 0.1):
        super().__init__()
        
        self.d_model = d_model
        self.max_seq_len = max_seq_len
        
        self.token_embedding = nn.Embedding(vocab_size, d_model)
        self.pos_embedding = nn.Embedding(max_seq_len, d_model)
        self.dropout = nn.Dropout(dropout)
        
        self.blocks = nn.ModuleList([
            DecoderBlock(d_model, num_heads, d_model * 4, dropout)
            for _ in range(num_layers)
        ])
        
        self.norm = nn.LayerNorm(d_model)
        self.lm_head = nn.Linear(d_model, vocab_size, bias=False)
        
        # Weight tying: share weights between embedding and LM head
        self.lm_head.weight = self.token_embedding.weight
        
        self._init_weights()
    
    def _init_weights(self):
        for module in self.modules():
            if isinstance(module, nn.Linear):
                nn.init.normal_(module.weight, std=0.02)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)
            elif isinstance(module, nn.Embedding):
                nn.init.normal_(module.weight, std=0.02)
    
    def forward(self, token_ids: torch.Tensor,
                targets: Optional[torch.Tensor] = None) -> Tuple:
        """
        token_ids: (batch, seq_len)
        targets:   (batch, seq_len) — for computing loss (next-token prediction)
        """
        batch, seq_len = token_ids.shape
        device = token_ids.device
        
        # Token + position embeddings
        positions = torch.arange(seq_len, device=device).unsqueeze(0)
        x = self.dropout(
            self.token_embedding(token_ids) + 
            self.pos_embedding(positions)
        )
        
        # Causal mask (upper triangular)
        causal_mask = torch.triu(
            torch.ones(seq_len, seq_len, device=device, dtype=torch.bool),
            diagonal=1
        ).unsqueeze(0).unsqueeze(0)  # (1, 1, seq, seq)
        
        # Process through decoder blocks
        for block in self.blocks:
            x = block(x, causal_mask)
        
        x = self.norm(x)
        logits = self.lm_head(x)  # (batch, seq_len, vocab_size)
        
        loss = None
        if targets is not None:
            # Shift: predict token at position i from positions 0..i-1
            loss = nn.functional.cross_entropy(
                logits[:, :-1].reshape(-1, logits.size(-1)),
                targets[:, 1:].reshape(-1),
                ignore_index=0
            )
        
        return logits, loss
    
    @torch.no_grad()
    def generate(self, prompt_ids: torch.Tensor,
                 max_new_tokens: int = 100,
                 temperature: float = 1.0,
                 top_k: int = 50,
                 top_p: float = 0.95) -> torch.Tensor:
        """
        Autoregressive text generation with sampling strategies.
        
        temperature: > 1 = more random, < 1 = more focused
        top_k:       Only sample from top k tokens
        top_p:       Nucleus sampling — sample from smallest set summing to p
        """
        self.eval()
        generated = prompt_ids.clone()
        
        for _ in range(max_new_tokens):
            # Crop context to max_seq_len
            context = generated[:, -self.max_seq_len:]
            
            logits, _ = self(context)
            
            # Get logits for the last position
            next_logits = logits[:, -1, :] / temperature
            
            # Top-k filtering
            if top_k > 0:
                top_k_vals, _ = torch.topk(next_logits, 
                                            min(top_k, next_logits.size(-1)))
                threshold = top_k_vals[:, -1].unsqueeze(-1)
                next_logits = next_logits.masked_fill(
                    next_logits < threshold, float('-inf')
                )
            
            # Top-p (nucleus) filtering
            if 0 < top_p < 1.0:
                sorted_logits, sorted_indices = torch.sort(
                    next_logits, descending=True
                )
                cumulative_probs = torch.cumsum(
                    torch.softmax(sorted_logits, dim=-1), dim=-1
                )
                # Remove tokens above cumulative probability p
                sorted_to_remove = cumulative_probs > top_p
                sorted_to_remove[:, 1:] = sorted_to_remove[:, :-1].clone()
                sorted_to_remove[:, 0] = False
                
                indices_to_remove = sorted_indices[sorted_to_remove]
                next_logits[:, indices_to_remove] = float('-inf')
            
            # Sample next token
            probs = torch.softmax(next_logits, dim=-1)
            next_token = torch.multinomial(probs, num_samples=1)
            
            generated = torch.cat([generated, next_token], dim=1)
        
        return generated
```

---

## 4. T5 — Text-to-Text Transfer Transformer

### Architecture
- **Encoder-Decoder** (full Transformer)
- **Unified text-to-text framework** — every NLP task cast as text generation
- **Span corruption** pre-training objective (better than MLM)

### The Text-to-Text Paradigm

```
Classification:    "sentiment: This movie is amazing"
                   → "positive"

Translation:       "translate English to French: Hello world"
                   → "Bonjour le monde"

Summarization:     "summarize: The researchers found..."
                   → "Researchers discovered..."

QA:                "question: What is NLP? context: NLP is a field of AI"
                   → "a field of AI"
```

**Key insight:** No task-specific architecture changes needed — just format the input as text!

### T5 Variants

| Model | Params | Use Case |
|-------|--------|----------|
| T5-small | 60M | Fast experiments |
| T5-base | 220M | Standard use |
| T5-large | 770M | Better quality |
| T5-xl | 3B | High performance |
| T5-xxl | 11B | Near-SOTA |
| Flan-T5 | 60M-11B | Instruction tuned |

```python
from transformers import T5ForConditionalGeneration, T5Tokenizer

def t5_demo():
    """
    T5 text-to-text examples with HuggingFace.
    """
    model_name = "t5-small"  # or "google/flan-t5-base" for better quality
    tokenizer = T5Tokenizer.from_pretrained(model_name)
    model = T5ForConditionalGeneration.from_pretrained(model_name)
    
    tasks = {
        "summarize: ": 
            "The Tower of Babel story from the Book of Genesis explains the origin of different languages. "
            "According to the story, humans tried to build a tower to reach heaven, and God responded by "
            "confusing their language so they could no longer understand each other.",
        
        "translate English to German: ": 
            "Natural language processing is a fascinating field of artificial intelligence.",
        
        "question: What is machine learning? context: ":
            "Machine learning is a subset of artificial intelligence that enables computers to learn "
            "from data without being explicitly programmed."
    }
    
    for prefix, text in tasks.items():
        input_text = prefix + text
        inputs = tokenizer(
            input_text, 
            max_length=512, 
            truncation=True,
            return_tensors="pt"
        )
        
        outputs = model.generate(
            inputs.input_ids,
            max_new_tokens=100,
            num_beams=4,          # Beam search
            early_stopping=True,
            no_repeat_ngram_size=2
        )
        
        result = tokenizer.decode(outputs[0], skip_special_tokens=True)
        print(f"Task: {prefix.strip()}")
        print(f"Output: {result}\n")
```

---

## 5. Model Architecture Comparison

### BERT vs GPT vs T5

| Aspect | BERT | GPT | T5 |
|--------|------|-----|-----|
| Architecture | Encoder-only | Decoder-only | Encoder-Decoder |
| Attention | Bidirectional | Causal (unidirectional) | Bi (enc) + Causal (dec) |
| Pre-training | MLM + NSP | Next token prediction | Span corruption |
| Best for | Understanding tasks | Generation tasks | Both (unified) |
| Examples | Classification, NER, QA | Text gen, completion | Translation, Summ, QA |
| Input format | [CLS] text [SEP] | text... | prefix: text |

### RoPE and ALiBi — Modern Positional Encodings

```python
class RotaryPositionalEmbedding(nn.Module):
    """
    RoPE (Su et al., 2021) — used in LLaMA, GPT-NeoX, Mistral.
    
    Key advantages over sinusoidal PE:
    1. Relative position info naturally encoded
    2. Decaying effect with distance (far tokens = less attention)
    3. Better extrapolation to longer sequences
    4. Applied to Q and K (not the full embeddings)
    """
    
    def __init__(self, d_k: int, max_seq_len: int = 4096,
                 base: int = 10000):
        super().__init__()
        
        # Frequency bands
        theta = 1.0 / (base ** (
            torch.arange(0, d_k, 2, dtype=torch.float) / d_k
        ))
        self.register_buffer('theta', theta)
        
        # Precompute for efficiency
        self._build_cache(max_seq_len)
    
    def _build_cache(self, seq_len: int):
        positions = torch.arange(seq_len, dtype=torch.float)
        # Outer product: (seq_len, d_k/2)
        freqs = torch.outer(positions, self.theta)
        # Build cos and sin caches
        self.register_buffer('cos_cache', freqs.cos())
        self.register_buffer('sin_cache', freqs.sin())
    
    def rotate_half(self, x: torch.Tensor) -> torch.Tensor:
        """Rotate each pair of dimensions by 90 degrees."""
        x1, x2 = x.chunk(2, dim=-1)
        return torch.cat([-x2, x1], dim=-1)
    
    def forward(self, q: torch.Tensor, 
                k: torch.Tensor) -> Tuple:
        """Apply RoPE to queries and keys."""
        seq_len = q.size(-2)
        cos = self.cos_cache[:seq_len].unsqueeze(0).unsqueeze(0)
        sin = self.sin_cache[:seq_len].unsqueeze(0).unsqueeze(0)
        
        # Apply rotation: q_rotated = q * cos + rotate_half(q) * sin
        q_rotated = q * cos + self.rotate_half(q) * sin
        k_rotated = k * cos + self.rotate_half(k) * sin
        
        return q_rotated, k_rotated
```

---

## 6. Modern LLMs Architecture Innovations

### Key Improvements Over Original Transformer

| Innovation | What It Does | Used In |
|------------|-------------|---------|
| **RoPE** | Better positional encoding | LLaMA, GPT-NeoX |
| **GQA** (Grouped Query Attention) | K,V shared across head groups → less memory | LLaMA-2, Mistral |
| **SwiGLU activation** | Better than ReLU/GELU in FFN | LLaMA, PaLM |
| **RMSNorm** | Faster than LayerNorm | LLaMA |
| **Flash Attention** | IO-aware → 2-4× faster | LLaMA-2, Mistral, etc. |
| **Sliding Window Attn** | O(n) instead of O(n²) for local patterns | Mistral |

```python
class RMSNorm(nn.Module):
    """
    Root Mean Square Layer Normalization.
    Faster than LayerNorm (no mean subtraction).
    Used in LLaMA, Mistral.
    
    RMSNorm(x) = x / RMS(x) * weight
    RMS(x) = sqrt(mean(x²) + ε)
    """
    
    def __init__(self, d_model: int, eps: float = 1e-8):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(d_model))
        self.eps = eps
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        rms = x.pow(2).mean(-1, keepdim=True).add(self.eps).sqrt()
        return x / rms * self.weight


class SwiGLU(nn.Module):
    """
    SwiGLU activation for FFN (LLaMA-style).
    
    SwiGLU(x, W, V, W2) = (Swish(xW) ⊙ xV) W2
    Swish(x) = x * sigmoid(x) = x * σ(x)
    
    Uses expansion factor 8/3 instead of 4 to keep params similar.
    """
    
    def __init__(self, d_model: int):
        super().__init__()
        d_hidden = int(d_model * 8 / 3)
        # Make divisible by common chunk sizes
        d_hidden = 64 * ((d_hidden + 63) // 64)
        
        self.gate = nn.Linear(d_model, d_hidden, bias=False)
        self.up = nn.Linear(d_model, d_hidden, bias=False)
        self.down = nn.Linear(d_hidden, d_model, bias=False)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.down(
            torch.nn.functional.silu(self.gate(x)) * self.up(x)
        )
```

---

## 7. Using Pre-trained Models with HuggingFace

```python
from transformers import (
    AutoTokenizer, AutoModel,
    AutoModelForSequenceClassification,
    AutoModelForTokenClassification,
    AutoModelForQuestionAnswering,
    AutoModelForSeq2SeqLM,
    pipeline
)
import torch


def huggingface_quick_demo():
    """
    HuggingFace pipeline API — fastest way to use pre-trained models.
    """
    # ── Text Classification ─────────────────────────────────
    classifier = pipeline(
        "text-classification", 
        model="distilbert-base-uncased-finetuned-sst-2-english"
    )
    result = classifier("I absolutely love this NLP guide!")
    print("Sentiment:", result)
    # [{'label': 'POSITIVE', 'score': 0.9998}]
    
    # ── Named Entity Recognition ────────────────────────────
    ner = pipeline("ner", 
                   model="dslim/bert-base-NER",
                   aggregation_strategy="simple")
    result = ner("Apple CEO Tim Cook announced the new iPhone in San Francisco.")
    print("\nNER:", result)
    
    # ── Question Answering ──────────────────────────────────
    qa = pipeline("question-answering", 
                  model="deepset/roberta-base-squad2")
    result = qa(
        question="What is BERT?",
        context="BERT is a transformer-based language model developed by Google "
                "for NLP pre-training. It stands for Bidirectional Encoder "
                "Representations from Transformers."
    )
    print("\nQA:", result)
    
    # ── Text Summarization ──────────────────────────────────
    summarizer = pipeline("summarization", 
                          model="facebook/bart-large-cnn")
    text = """
    Transformers have revolutionized natural language processing since 
    their introduction in 2017. The attention mechanism at their core 
    allows models to capture long-range dependencies in text more 
    effectively than previous approaches like recurrent neural networks.
    BERT, introduced in 2018, achieved state-of-the-art results across
    a wide range of NLP tasks through bidirectional pre-training.
    """
    result = summarizer(text, max_length=50, min_length=20)
    print("\nSummary:", result[0]['summary_text'])
    
    # ── Zero-Shot Classification ────────────────────────────
    zero_shot = pipeline("zero-shot-classification",
                         model="facebook/bart-large-mnli")
    result = zero_shot(
        "The stock market crashed today due to inflation concerns.",
        candidate_labels=["finance", "sports", "technology", "politics"]
    )
    print("\nZero-shot:", result['labels'][0], result['scores'][0])
```

---

## Quick Revision Summary

| Model | Architecture | Pre-training | Best Use |
|-------|-------------|--------------|---------|
| **BERT** | Encoder-only | MLM + NSP | Classification, NER, QA |
| **RoBERTa** | Encoder-only | MLM (more data) | Better BERT replacement |
| **DistilBERT** | Encoder (6L) | Distillation | Fast, memory-efficient |
| **GPT-2/3** | Decoder-only | Next token | Text generation |
| **T5** | Encoder-Decoder | Span corruption | All tasks (unified) |
| **BART** | Encoder-Decoder | Denoising | Summarization, translation |
| **LLaMA** | Decoder-only (RoPE+SwiGLU) | Next token | General open-source LLM |

### Interview Flashpoints
1. **BERT vs GPT architecture difference?** — BERT=encoder(bidirectional); GPT=decoder(causal). BERT sees full context; GPT only sees past
2. **Why MLM instead of CLM for BERT?** — Bidirectional context → richer representations; CLM is left-to-right only
3. **What is weight tying in GPT?** — Input embedding and output LM head share the same weight matrix; reduces params, improves performance
4. **Why LayerNorm before (Pre-LN) vs after (Post-LN) attention?** — Pre-LN = more stable gradients, easier to train deep models; Post-LN = original paper, harder to train without warmup
5. **What is the transformer complexity bottleneck?** — O(n²) in sequence length due to QKᵀ attention matrix
6. **What makes RoPE better than sinusoidal PE?** — Encodes relative positions (not absolute); decays with distance; better extrapolation to longer sequences than trained on
7. **T5 vs BERT for classification?** — Both work, but T5 is slower (encoder-decoder); BERT faster for discriminative tasks; T5 better for generative tasks

---

*Next: [Module 07 — Fine-Tuning Pre-trained Models](./07_fine_tuning.md)*
