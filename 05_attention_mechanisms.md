# Module 05 — Attention Mechanisms

> **Prerequisites:** Module 04 (Sequence Models)  
> **Leads to:** Transformers (Module 06)  
> **Interview Weight:** ⭐⭐⭐⭐⭐ (Core to all modern NLP — tested deeply)

---

## The Seq2Seq Bottleneck Problem

The Seq2Seq model compresses the entire source sequence into a **single fixed-size vector** (the encoder's final hidden state). For long sequences, this is catastrophic:

```
"The animal didn't cross the street because it was too tired"

Seq2Seq encoder: [0.3, -0.7, 0.5, ...] ← 256 numbers to encode EVERYTHING
                                           → What does "it" refer to?

Human translator: Looks BACK at the source sentence while translating each word.
```

**Attention** gives the decoder the ability to **look at all encoder states**, not just the last one.

---

## 1. Bahdanau Attention (Additive Attention)

### Conceptual Understanding

Bahdanau et al. (2015) introduced attention for neural machine translation. Instead of using only the final encoder hidden state, the decoder **dynamically creates a context vector** at each decoding step by taking a **weighted sum** of all encoder hidden states.

**Key insight:** The weights tell the decoder which encoder positions to "pay attention to" when generating each target token.

```
Translating: "I love NLP" → "J'aime le NLP"

When generating "aime":
  - encoder_h₁ ("I"):   attention weight = 0.05
  - encoder_h₂ ("love"): attention weight = 0.88  ← High attention!
  - encoder_h₃ ("NLP"):  attention weight = 0.07

Context vector = 0.05*h₁ + 0.88*h₂ + 0.07*h₃
               ≈ h₂ (mostly about "love")
```

### Mathematical Foundation

```
Step 1: Compute alignment scores (how well decoder state matches each encoder state)
  eᵢⱼ = atten_score(hᵢ, sⱼ) = vᵃᵀ · tanh(Wₐ·hᵢ + Uₐ·sⱼ)
  
  Where:
  - hᵢ = encoder hidden state at position i  (source context)
  - sⱼ = decoder hidden state at position j  (what decoder wants)
  - Wₐ, Uₐ, vᵃ = learned attention parameters

Step 2: Convert scores to probabilities (softmax)
  αᵢⱼ = exp(eᵢⱼ) / Σₖ exp(eₖⱼ)     ← attention weights sum to 1

Step 3: Compute context vector (weighted sum)
  cⱼ = Σᵢ αᵢⱼ · hᵢ

Step 4: Use context vector in decoder
  sⱼ = LSTM(sⱼ₋₁, [yⱼ₋₁; cⱼ])    ← Context combined with previous output
```

### Visual Intuition

```
Source positions:  h₁    h₂    h₃    h₄
                  (I)  (love)  (NLP) (!)
                   │      │     │     │
   Alignment     0.05  0.88  0.07  0.00
   scores         │      │     │     │
                  └──────┴──────┴─────┘
                          │
                    Softmax (→ weights)
                          │
                  Context vector cⱼ
                  (weighted average of h₁..h₄)
                          │
                    Decoder LSTM
                          │
                    output token yⱼ
```

### Implementation

```python
import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Tuple, Optional


class BahdanauAttention(nn.Module):
    """
    Additive (Bahdanau) Attention Mechanism.
    
    Alignment score: eᵢⱼ = vᵀ tanh(W·hᵢ + U·sⱼ)
    """
    
    def __init__(self, encoder_hidden: int, 
                 decoder_hidden: int,
                 attention_dim: int = 256):
        super().__init__()
        
        # Project encoder hidden states
        self.encoder_projection = nn.Linear(encoder_hidden, attention_dim,
                                             bias=False)
        # Project decoder hidden state
        self.decoder_projection = nn.Linear(decoder_hidden, attention_dim, 
                                             bias=False)
        # Score vector (maps from attention_dim to scalar)
        self.score_vector = nn.Linear(attention_dim, 1, bias=False)
    
    def forward(self, encoder_outputs: torch.Tensor,
                decoder_hidden: torch.Tensor,
                mask: Optional[torch.Tensor] = None) -> Tuple:
        """
        Args:
            encoder_outputs: (batch, src_len, encoder_hidden)
            decoder_hidden:  (batch, decoder_hidden) — current decoder state
            mask:            (batch, src_len) — True for padding positions
        
        Returns:
            context:  (batch, encoder_hidden) — weighted encoder context
            weights:  (batch, src_len) — attention distribution
        """
        src_len = encoder_outputs.size(1)
        
        # Expand decoder hidden to match encoder sequence length
        # (batch, 1, attention_dim) → broadcast over src_len
        dec_proj = self.decoder_projection(decoder_hidden).unsqueeze(1)
        
        # (batch, src_len, attention_dim)
        enc_proj = self.encoder_projection(encoder_outputs)
        
        # Compute alignment scores
        # tanh of sum, then dot with score vector
        energy = self.score_vector(
            torch.tanh(enc_proj + dec_proj)
        ).squeeze(-1)  # (batch, src_len)
        
        # Mask padding positions (set to -inf before softmax)
        if mask is not None:
            energy = energy.masked_fill(mask, float('-inf'))
        
        # Attention weights: softmax over source positions
        weights = F.softmax(energy, dim=-1)  # (batch, src_len)
        
        # Context vector: weighted sum of encoder outputs
        # (batch, 1, src_len) @ (batch, src_len, encoder_hidden)
        # = (batch, 1, encoder_hidden) → squeeze → (batch, encoder_hidden)
        context = torch.bmm(weights.unsqueeze(1), encoder_outputs).squeeze(1)
        
        return context, weights


class AttentionDecoder(nn.Module):
    """Seq2Seq Decoder with Bahdanau Attention."""
    
    def __init__(self, output_vocab_size: int,
                 embedding_dim: int,
                 encoder_hidden: int,
                 decoder_hidden: int,
                 dropout: float = 0.3):
        super().__init__()
        
        self.embedding = nn.Embedding(output_vocab_size, embedding_dim,
                                       padding_idx=0)
        self.attention = BahdanauAttention(encoder_hidden, decoder_hidden)
        
        # LSTM input: embedding + context vector (from attention)
        self.lstm = nn.LSTMCell(
            embedding_dim + encoder_hidden, decoder_hidden
        )
        
        # Output projection: combines decoder state + context + embedding
        self.fc = nn.Linear(decoder_hidden + encoder_hidden + embedding_dim,
                            output_vocab_size)
        self.dropout = nn.Dropout(dropout)
    
    def forward(self, target_token: torch.Tensor,
                decoder_state: Tuple,
                encoder_outputs: torch.Tensor,
                mask: Optional[torch.Tensor] = None) -> Tuple:
        """
        Args:
            target_token:    (batch,) — current input token index
            decoder_state:   (h, c) each (batch, decoder_hidden)
            encoder_outputs: (batch, src_len, encoder_hidden)
            mask:            (batch, src_len)
        
        Returns:
            logits:   (batch, vocab_size)
            new_state: (h, c)
            attn_weights: (batch, src_len) — for visualization
        """
        h, c = decoder_state
        
        # Embed input token
        embedded = self.dropout(
            self.embedding(target_token)
        )  # (batch, embedding_dim)
        
        # Compute attention and get context
        context, attn_weights = self.attention(encoder_outputs, h, mask)
        
        # Concatenate embedding + context as LSTM input
        lstm_input = torch.cat([embedded, context], dim=1)
        
        # LSTM step
        h_new, c_new = self.lstm(lstm_input, (h, c))
        
        # Deep output: combine hidden state, context, embedding
        output_input = torch.cat([h_new, context, embedded], dim=1)
        logits = self.fc(self.dropout(output_input))
        
        return logits, (h_new, c_new), attn_weights
```

---

## 2. Luong Attention (Multiplicative Attention)

### Conceptual Understanding

Luong et al. (2015) introduced a simpler and more efficient attention variant. Instead of a learnable alignment network, it computes similarity using **dot product** or a **bilinear function**.

### Mathematical Foundation

Three variants:

```
1. Dot-product:    eᵢⱼ = hᵢᵀ · sⱼ
   (No parameters — just measure alignment via dot product)

2. General:        eᵢⱼ = hᵢᵀ · Wₐ · sⱼ
   (Learned bilinear form — adds expressiveness)

3. Concat:         eᵢⱼ = vᵀ tanh(Wₐ[hᵢ; sⱼ])
   (Same as Bahdanau — they renamed it!)
```

**Luong vs Bahdanau:**
| Aspect | Bahdanau | Luong |
|--------|----------|-------|
| Score function | Additive (tanh) | Multiplicative (dot) |
| When computed | Before LSTM step | After LSTM step |
| Parameters | More (3 weight matrices) | Fewer (1 or none) |
| Speed | Slower | Faster |

### Implementation

```python
class LuongAttention(nn.Module):
    """
    Multiplicative (Luong) Attention — three variants.
    Applied AFTER the decoder LSTM step.
    """
    
    def __init__(self, hidden_size: int, 
                 method: str = 'general'):
        """
        method: 'dot' | 'general' | 'concat'
        """
        super().__init__()
        self.method = method
        self.hidden_size = hidden_size
        
        if method == 'general':
            self.W = nn.Linear(hidden_size, hidden_size, bias=False)
        elif method == 'concat':
            self.W = nn.Linear(hidden_size * 2, hidden_size, bias=False)
            self.v = nn.Linear(hidden_size, 1, bias=False)
    
    def score(self, decoder_hidden: torch.Tensor,
              encoder_output: torch.Tensor) -> torch.Tensor:
        """
        decoder_hidden:  (batch, hidden)
        encoder_output:  (batch, src_len, hidden)
        Returns: (batch, src_len) scores
        """
        if self.method == 'dot':
            # (batch, src_len, hidden) × (batch, hidden, 1) → (batch, src_len)
            return torch.bmm(encoder_output, 
                            decoder_hidden.unsqueeze(2)).squeeze(2)
        
        elif self.method == 'general':
            # W * encoder_output: (batch, src_len, hidden)
            transformed = self.W(encoder_output)
            return torch.bmm(transformed, 
                            decoder_hidden.unsqueeze(2)).squeeze(2)
        
        elif self.method == 'concat':
            # Expand decoder to match sequence length
            dec_expanded = decoder_hidden.unsqueeze(1).expand_as(encoder_output)
            combined = torch.cat([dec_expanded, encoder_output], dim=2)
            return self.v(torch.tanh(self.W(combined))).squeeze(2)
    
    def forward(self, decoder_hidden: torch.Tensor,
                encoder_outputs: torch.Tensor,
                mask: Optional[torch.Tensor] = None) -> Tuple:
        scores = self.score(decoder_hidden, encoder_outputs)
        
        if mask is not None:
            scores = scores.masked_fill(mask, float('-inf'))
        
        weights = F.softmax(scores, dim=-1)
        context = torch.bmm(weights.unsqueeze(1), encoder_outputs).squeeze(1)
        
        return context, weights
```

---

## 3. Self-Attention

### Conceptual Understanding

In encoder-decoder attention, queries come from the decoder and keys/values come from the encoder. **Self-attention** allows each position in a sequence to attend to **all other positions in the same sequence** — a token attending to itself and its context.

This is the key building block of **Transformers**.

```
Input: "The animal didn't cross the street because it was too tired"

Self-attention for "it":
  - Attends strongly to "animal" (resolves the coreference!)
  - Attends weakly to "street", "cross", etc.

No LSTM needed — captured in one parallel operation!
```

### Mathematical Foundation

Self-attention uses three learned projections of each input:
- **Query (Q):** What am I looking for?
- **Key (K):** What information do I provide?
- **Value (V):** What information do I deliver?

```
Q = X · Wq   (batch × seq_len × d_k)
K = X · Wk   (batch × seq_len × d_k)
V = X · Wv   (batch × seq_len × d_v)

Attention(Q, K, V) = softmax(QKᵀ / √d_k) · V

Why √d_k scaling?
- QKᵀ dot products grow in magnitude with d_k
- Large values → softmax saturates → gradients vanish
- Dividing by √d_k keeps the variance stable
```

**Attention as database lookup:**
```
Database lookup (hard):
  query: "What is the capital of France?"
  keys:  ["France capital", "German food", "Math theorem"]
  → returns exact match value

Attention (soft):
  → returns a WEIGHTED COMBINATION of all values
  → higher weight for more relevant keys
```

### Implementation

```python
class ScaledDotProductAttention(nn.Module):
    """
    Core attention operation used in all Transformers.
    
    Attention(Q, K, V) = softmax(QKᵀ / √d_k) V
    """
    
    def __init__(self, dropout: float = 0.1):
        super().__init__()
        self.dropout = nn.Dropout(dropout)
    
    def forward(self, Q: torch.Tensor, 
                K: torch.Tensor,
                V: torch.Tensor,
                mask: Optional[torch.Tensor] = None) -> Tuple:
        """
        Args:
            Q: (batch, heads, seq_q, d_k)
            K: (batch, heads, seq_k, d_k)
            V: (batch, heads, seq_k, d_v)
            mask: (batch, 1, seq_q, seq_k) or (batch, 1, 1, seq_k)
                  True = position to mask (set to -inf)
        
        Returns:
            output: (batch, heads, seq_q, d_v)
            weights: (batch, heads, seq_q, seq_k)
        """
        d_k = Q.size(-1)
        
        # (batch, heads, seq_q, seq_k)
        # Large matrix multiply — this is the O(n²) operation
        scores = torch.matmul(Q, K.transpose(-2, -1)) / (d_k ** 0.5)
        
        # Apply mask (for padding or causal masking)
        if mask is not None:
            scores = scores.masked_fill(mask, float('-inf'))
        
        # Attention weights
        weights = F.softmax(scores, dim=-1)
        weights = self.dropout(weights)
        
        # Weighted sum of values
        output = torch.matmul(weights, V)
        
        return output, weights
```

---

## 4. Multi-Head Attention

### Conceptual Understanding

Using a single attention function computes one "perspective" of relationships. **Multi-head attention** runs `h` independent attention functions in parallel, each with different learned projections. The outputs are concatenated and projected back.

**Why multiple heads?**
```
Head 1 might learn: syntactic dependencies (subject-verb agreement)
Head 2 might learn: semantic relationships (word meaning)
Head 3 might learn: positional relationships (adjacent words)
Head 4 might learn: coreference (pronoun → antecedent)

Each head captures a DIFFERENT TYPE of relationship simultaneously.
```

### Mathematical Foundation

```
For head h with index i:
  headᵢ = Attention(Q·Wqᵢ, K·Wkᵢ, V·Wvᵢ)
  
  Where: Wqᵢ ∈ ℝᵈᵐᵒᵈᵉˡˣᵈᵏ, Wkᵢ ∈ ℝᵈᵐᵒᵈᵉˡˣᵈᵏ, Wvᵢ ∈ ℝᵈᵐᵒᵈᵉˡˣᵈᵛ

Concatenate all heads:
  MultiHead(Q,K,V) = Concat(head₁, ..., headₕ) · Wᴼ

Typical configuration (BERT-base):
  d_model = 768, h = 12, d_k = d_v = d_model/h = 64
  
  So each head operates in 64-dimensional space
  (vs 768 for single head) — more focused representations!
```

### Implementation

```python
class MultiHeadAttention(nn.Module):
    """
    Multi-Head Attention — the core building block of Transformers.
    
    Parameters:
      d_model: Total embedding dimension
      num_heads: Number of parallel attention heads
      d_k = d_v = d_model // num_heads (typical)
    """
    
    def __init__(self, d_model: int = 512, 
                 num_heads: int = 8,
                 dropout: float = 0.1):
        super().__init__()
        
        assert d_model % num_heads == 0, \
            f"d_model ({d_model}) must be divisible by num_heads ({num_heads})"
        
        self.d_model = d_model
        self.num_heads = num_heads
        self.d_k = d_model // num_heads  # dimension per head
        
        # Single linear projection for Q, K, V (more efficient than separate)
        self.W_q = nn.Linear(d_model, d_model, bias=False)
        self.W_k = nn.Linear(d_model, d_model, bias=False)
        self.W_v = nn.Linear(d_model, d_model, bias=False)
        self.W_o = nn.Linear(d_model, d_model, bias=False)
        
        self.attention = ScaledDotProductAttention(dropout)
        self.dropout = nn.Dropout(dropout)
    
    def split_heads(self, x: torch.Tensor) -> torch.Tensor:
        """
        Reshape from (batch, seq, d_model)
                  to (batch, num_heads, seq, d_k)
        
        This allows all heads to be processed in parallel.
        """
        batch, seq, _ = x.shape
        x = x.view(batch, seq, self.num_heads, self.d_k)
        return x.transpose(1, 2)  # (batch, heads, seq, d_k)
    
    def merge_heads(self, x: torch.Tensor) -> torch.Tensor:
        """
        Reverse split_heads: (batch, heads, seq, d_k) → (batch, seq, d_model)
        """
        batch, heads, seq, d_k = x.shape
        x = x.transpose(1, 2).contiguous()  # (batch, seq, heads, d_k)
        return x.view(batch, seq, self.d_model)
    
    def forward(self, query: torch.Tensor,
                key: torch.Tensor,
                value: torch.Tensor,
                mask: Optional[torch.Tensor] = None) -> Tuple:
        """
        Args:
            query: (batch, seq_q, d_model)
            key:   (batch, seq_k, d_model)
            value: (batch, seq_k, d_model)
            mask:  (batch, 1, seq_q, seq_k) or (batch, 1, 1, seq_k)
        
        For self-attention: query = key = value = X
        For cross-attention: query from decoder, key/value from encoder
        
        Returns:
            output:  (batch, seq_q, d_model)
            weights: (batch, num_heads, seq_q, seq_k) — for visualization
        """
        # Linear projections
        Q = self.split_heads(self.W_q(query))  # (batch, heads, seq_q, d_k)
        K = self.split_heads(self.W_k(key))    # (batch, heads, seq_k, d_k)
        V = self.split_heads(self.W_v(value))  # (batch, heads, seq_k, d_k)
        
        # Attention (all heads in parallel)
        attn_output, weights = self.attention(Q, K, V, mask)
        # attn_output: (batch, heads, seq_q, d_k)
        
        # Merge heads and project
        merged = self.merge_heads(attn_output)      # (batch, seq_q, d_model)
        output = self.W_o(merged)                   # (batch, seq_q, d_model)
        
        return output, weights
```

---

## 5. Causal (Masked) Self-Attention

### Conceptual Understanding

For **autoregressive generation** (like GPT), each token can only attend to **previous tokens**, not future ones. This is enforced by a **causal mask** that sets future positions to `-inf` before softmax.

```
Attention matrix for "I love NLP" (4 tokens):

         I    love   NLP    !
I      [1     0      0      0]    ← "I" can only see itself
love   [1     1      0      0]    ← "love" sees "I" and itself
NLP    [1     1      1      0]    ← "NLP" sees all before + itself
!      [1     1      1      1]    ← "!" sees everything

0 positions are set to -inf before softmax → probability 0
```

### Implementation

```python
def create_causal_mask(seq_len: int, device: torch.device) -> torch.Tensor:
    """
    Creates upper-triangular mask for autoregressive attention.
    True positions will be masked (set to -inf).
    
    Returns: (1, 1, seq_len, seq_len) for broadcasting
    """
    # Upper triangular (excluding diagonal) = future positions
    mask = torch.triu(
        torch.ones(seq_len, seq_len, device=device), 
        diagonal=1
    ).bool()
    return mask.unsqueeze(0).unsqueeze(0)


def create_padding_mask(token_ids: torch.Tensor, 
                         pad_idx: int = 0) -> torch.Tensor:
    """
    Creates mask for padding tokens.
    
    Returns: (batch, 1, 1, seq_len) — True where padded
    """
    return (token_ids == pad_idx).unsqueeze(1).unsqueeze(2)


# ── Attention Visualization ─────────────────────────────────
def visualize_attention(weights: torch.Tensor,
                         tokens: list,
                         head_idx: int = 0,
                         layer_idx: int = 0):
    """
    Visualize attention weights as a heatmap.
    
    weights: (batch, num_heads, seq_q, seq_k)
    """
    import matplotlib.pyplot as plt
    import numpy as np
    
    # Extract one head's attention weights (remove batch dim)
    attn = weights[0, head_idx].detach().cpu().numpy()
    
    fig, ax = plt.subplots(figsize=(8, 6))
    im = ax.imshow(attn, cmap='viridis', aspect='auto')
    
    ax.set_xticks(range(len(tokens)))
    ax.set_yticks(range(len(tokens)))
    ax.set_xticklabels(tokens, rotation=45, ha='right')
    ax.set_yticklabels(tokens)
    
    ax.set_xlabel("Key Positions")
    ax.set_ylabel("Query Positions")
    ax.set_title(f"Attention Weights — Layer {layer_idx}, Head {head_idx}")
    
    plt.colorbar(im)
    plt.tight_layout()
    plt.savefig(f"attention_layer{layer_idx}_head{head_idx}.png", dpi=150)
    plt.show()
```

---

## 6. Attention in Practice — Key Configurations

### Three Types of Attention in Transformers

```
┌─────────────────────────────────────────────────────────────┐
│                    TRANSFORMER ARCHITECTURE                   │
│                                                              │
│  ┌────────────────────┐    ┌────────────────────────────┐   │
│  │      ENCODER       │    │         DECODER             │   │
│  │                    │    │                             │   │
│  │  ┌──────────────┐  │    │  ┌───────────────────────┐ │   │
│  │  │  Self-Attn   │  │    │  │  Masked Self-Attn     │ │   │
│  │  │ (Type 1)     │  │    │  │  (Type 2 — Causal)   │ │   │
│  │  │ Q=K=V=input  │  │    │  │  Q=K=V=decoder input  │ │   │
│  │  └──────────────┘  │    │  └───────────────────────┘ │   │
│  │                    │    │             │               │   │
│  │  All positions     │    │  ┌───────────────────────┐ │   │
│  │  attend to all     │    │  │  Cross-Attention       │ │   │
│  │                    │    │  │  (Type 3)              │ │   │
│  └────────────────────┘    │  │  Q=decoder, K=V=encoder│ │   │
│                            │  └───────────────────────┘ │   │
│                            └────────────────────────────┘   │
└─────────────────────────────────────────────────────────────┘
```

| Attention Type | Q source | K,V source | Mask? | Used in |
|----------------|----------|------------|-------|---------|
| Encoder Self-Attn | Encoder input | Encoder input | Padding only | BERT encoder |
| Decoder Self-Attn | Decoder input | Decoder input | Causal + Padding | GPT, Decoder |
| Cross-Attention | Decoder hidden | Encoder output | Padding only | T5, MT systems |

---

## 7. Computational Complexity

### The O(n²) Problem

```
Attention: QKᵀ requires O(n²·d) operations
           For n=512, d=64: 512² × 64 = 16M operations per head

For n=4096 (long document): 4096² × 64 ≈ 1B operations!
```

### Efficient Attention Variants

| Method | Complexity | Key Idea |
|--------|-----------|----------|
| Standard Attention | O(n²d) | Full attention matrix |
| Sparse Attention | O(n√n) | Attend to subset of positions |
| Longformer | O(n) | Local window + global tokens |
| Linformer | O(n) | Low-rank approximation of attention |
| Flash Attention | O(n²) | Same complexity but GPU memory efficient |
| Flash Attention 2 | O(n²) | Better GPU parallelism |

```python
# Flash Attention (via PyTorch 2.0+)
# Exact same math, but IO-aware — uses HBM efficiently
# Automatically used with F.scaled_dot_product_attention

def efficient_attention_pytorch2(Q, K, V, mask=None):
    """
    PyTorch 2.0+ automatically selects Flash Attention when available.
    Drop-in replacement for standard attention.
    """
    # This dispatches to Flash Attention on compatible GPUs
    return F.scaled_dot_product_attention(
        Q, K, V,
        attn_mask=mask,
        dropout_p=0.1 if model.training else 0.0,
        is_causal=False  # Set True for GPT-style causal attention
    )
```

---

## Quick Revision Summary

| Concept | Formula | Key Point |
|---------|---------|-----------|
| **Bahdanau Attn** | eᵢⱼ = vᵀ tanh(Wh + Us) | Additive, before LSTM step |
| **Luong Attn** | eᵢⱼ = hᵀWs | Multiplicative, after LSTM step |
| **Self-Attention** | Attention(X,X,X) | Q=K=V=same sequence |
| **Scaled Dot-Product** | softmax(QKᵀ/√dₖ)V | Scale prevents gradient vanishing |
| **Multi-Head** | Concat(head₁..headₕ)Wᴼ | h parallel attention functions |
| **Causal Mask** | Upper triangular = -inf | Prevents future token access |
| **Cross-Attention** | Q=decoder, K=V=encoder | Seq2Seq context lookup |

### Interview Flashpoints
1. **Why scale by √d_k?** — Dot products grow with d_k (variance ≈ d_k for random vectors); large values cause softmax to saturate → vanishing gradients
2. **Why multi-head attention?** — Different heads learn different relationship types; captures more information simultaneously than a single perspective
3. **Self-attention vs cross-attention?** — Self: Q, K, V all from same sequence; Cross: Q from decoder, K/V from encoder
4. **Attention complexity?** — O(n²d) — quadratic in sequence length; problematic for long documents
5. **Why can't GPT attend to future tokens?** — Autoregressive generation: token at position t should only depend on tokens at positions <t (training must match inference)
6. **What does the attention weight matrix tell us?** — How much each query position "looks at" each key position; interpretable when visualized as heatmaps

---

*Next: [Module 06 — Transformers](./06_transformers.md)*
