# Module 12 — Advanced LLM Internals: KV Cache, Flash Attention, Speculative Decoding & MoE

> **Level:** Senior / Staff / Architect  
> **Interview Weight:** ⭐⭐⭐⭐⭐ (Architect-level discriminator — most candidates cannot answer these)

---

## Why This Module Matters for Architects

These topics are asked at the systems-design boundary of LLM engineering. You're expected to know **not just what these techniques are, but how to choose, combine, and tune them** for real production workloads.

```
Common architect-level questions:
• "Your LLM endpoint has 5× higher latency at long contexts. Debug this."
• "Design an inference system serving 1M tokens/sec. Walk me through it."
• "Why does our 70B model OOM even with quantization? Solve it."
• "Compare vLLM vs TensorRT-LLM for our use case."
```

---

## 1. The KV Cache — Foundation of Efficient LLM Inference

### Why It Exists

During autoregressive decoding, at every step the model computes attention over ALL previous tokens. Without caching, generating a 1000-token response requires:

```
Step 1:   1 forward pass over [prompt + token₁]
Step 2:   1 forward pass over [prompt + token₁ + token₂]  ← redundant!
Step 3:   1 forward pass over [prompt + token₁ + ... + token₃]
...
Step 1000: 1 forward pass over all 1000 tokens

Total compute: O(n²) per layer — catastrophic for long sequences
```

The KV cache stores previously computed Key and Value matrices, so each new token only needs to compute attention over **itself** as query and attend to all cached K,V pairs.

### Mathematical Foundation

In self-attention at step t:
```
Q_t = x_t · W_Q               ← Only current token
K_t = x_t · W_K               ← Only current token (appended to cache)
V_t = x_t · W_V               ← Only current token (appended to cache)

KV_cache = {K_1..K_{t-1}, V_1..V_{t-1}}  ← Stored from previous steps

Attention_t = softmax(Q_t · [K_cache; K_t]ᵀ / √d_k) · [V_cache; V_t]

Cost: O(n·d) per step instead of O(n²·d) ← Linear not quadratic!
```

### KV Cache Memory Analysis (Critical for Architect Interviews)

```
KV Cache Memory = 2 × num_layers × num_heads × head_dim × seq_len × bytes_per_element

For LLaMA-2-70B (FP16):
  num_layers = 80
  num_heads = 64 (but GQA: 8 KV heads!)
  head_dim = 128
  seq_len = 4096
  dtype = FP16 (2 bytes)

Without GQA:
  2 × 80 × 64 × 128 × 4096 × 2 = 10.7 GB per request ← Infeasible!

With GQA (8 KV heads):
  2 × 80 × 8 × 128 × 4096 × 2 = 1.34 GB per request ← Still large!

For batch_size=8: 1.34 × 8 = 10.7 GB just for KV cache!
```

This is why **Grouped Query Attention (GQA)** and **paged KV caches** (vLLM's key innovation) are essential.

### Implementation

```python
import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional, Tuple, List
from dataclasses import dataclass


@dataclass
class KVCacheConfig:
    max_batch_size: int = 32
    max_seq_len: int = 4096
    num_heads: int = 32
    num_kv_heads: int = 8       # GQA: fewer KV heads
    head_dim: int = 128
    num_layers: int = 32
    dtype: torch.dtype = torch.float16
    device: str = "cuda"
    
    @property
    def memory_bytes(self) -> int:
        """Total KV cache memory in bytes."""
        return (2 * self.num_layers * self.num_kv_heads * 
                self.head_dim * self.max_seq_len * 
                self.max_batch_size * 
                (2 if self.dtype == torch.float16 else 4))
    
    @property
    def memory_gb(self) -> float:
        return self.memory_bytes / (1024 ** 3)


class KVCache:
    """
    Static KV cache for transformer inference.
    Pre-allocates full memory at startup to avoid fragmentation.
    """
    
    def __init__(self, config: KVCacheConfig):
        self.config = config
        
        # Pre-allocate: (num_layers, 2, batch, num_kv_heads, seq_len, head_dim)
        # 2 = key and value
        self.cache = torch.zeros(
            config.num_layers, 2,
            config.max_batch_size, config.num_kv_heads,
            config.max_seq_len, config.head_dim,
            dtype=config.dtype,
            device=config.device
        )
        
        # Track current fill position per sequence
        self.fill_positions = torch.zeros(
            config.max_batch_size, dtype=torch.long, device=config.device
        )
        
        print(f"KV Cache allocated: {config.memory_gb:.2f} GB")
    
    def update(self, layer_idx: int,
               key: torch.Tensor,
               value: torch.Tensor,
               batch_indices: torch.Tensor,
               position: int) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Insert new K,V at current position and return full K,V cache.
        
        Args:
            layer_idx:     Which transformer layer
            key:           (batch, num_kv_heads, 1, head_dim) — current token K
            value:         (batch, num_kv_heads, 1, head_dim) — current token V
            batch_indices: Which batch slots to update
            position:      Current sequence position
        
        Returns:
            full_key:   (batch, num_kv_heads, position+1, head_dim)
            full_value: (batch, num_kv_heads, position+1, head_dim)
        """
        # Write current K,V into cache
        self.cache[layer_idx, 0, batch_indices, :, position, :] = key.squeeze(2)
        self.cache[layer_idx, 1, batch_indices, :, position, :] = value.squeeze(2)
        
        # Return full cached K,V up to current position
        full_key   = self.cache[layer_idx, 0, batch_indices, :, :position+1, :]
        full_value = self.cache[layer_idx, 1, batch_indices, :, :position+1, :]
        
        return full_key, full_value
    
    def clear(self, batch_indices: Optional[torch.Tensor] = None):
        """Clear cache for completed sequences (reuse slots)."""
        if batch_indices is None:
            self.cache.zero_()
            self.fill_positions.zero_()
        else:
            self.cache[:, :, batch_indices] = 0
            self.fill_positions[batch_indices] = 0


class GroupedQueryAttention(nn.Module):
    """
    Grouped Query Attention (GQA) — used in LLaMA-2, Mistral, Falcon.
    
    MHA: num_heads Q-K-V heads (standard, most memory)
    MQA: 1 K-V head for all Q heads (minimal memory, slight quality loss)
    GQA: g K-V heads shared among (num_heads/g) Q heads (balanced!)
    
    Memory savings: num_heads / num_kv_heads × (for K and V)
    LLaMA-2 70B: 64Q heads, 8KV heads → 8× memory reduction for KV cache
    """
    
    def __init__(self, d_model: int, 
                 num_q_heads: int = 32,
                 num_kv_heads: int = 8,
                 dropout: float = 0.0):
        super().__init__()
        
        assert num_q_heads % num_kv_heads == 0, \
            "num_q_heads must be divisible by num_kv_heads"
        
        self.num_q_heads = num_q_heads
        self.num_kv_heads = num_kv_heads
        self.num_groups = num_q_heads // num_kv_heads  # Q heads per KV head
        self.head_dim = d_model // num_q_heads
        self.scale = self.head_dim ** -0.5
        
        self.W_q = nn.Linear(d_model, d_model, bias=False)
        # KV projections are SMALLER (num_kv_heads instead of num_q_heads)
        self.W_k = nn.Linear(d_model, num_kv_heads * self.head_dim, bias=False)
        self.W_v = nn.Linear(d_model, num_kv_heads * self.head_dim, bias=False)
        self.W_o = nn.Linear(d_model, d_model, bias=False)
        self.dropout = nn.Dropout(dropout)
    
    def forward(self, x: torch.Tensor,
                kv_cache: Optional[Tuple] = None,
                mask: Optional[torch.Tensor] = None) -> Tuple:
        """
        x: (batch, seq_len, d_model)
        kv_cache: (cached_keys, cached_values) from previous steps
        """
        B, T, _ = x.shape
        
        # Project Q, K, V
        Q = self.W_q(x).view(B, T, self.num_q_heads, self.head_dim).transpose(1, 2)
        K = self.W_k(x).view(B, T, self.num_kv_heads, self.head_dim).transpose(1, 2)
        V = self.W_v(x).view(B, T, self.num_kv_heads, self.head_dim).transpose(1, 2)
        
        # Append to KV cache if provided
        if kv_cache is not None:
            K = torch.cat([kv_cache[0], K], dim=2)  # Prepend cached keys
            V = torch.cat([kv_cache[1], V], dim=2)  # Prepend cached values
        
        new_kv_cache = (K, V)
        
        # EXPAND K and V to match Q heads
        # K: (B, num_kv_heads, seq, head_dim) → (B, num_q_heads, seq, head_dim)
        K = K.repeat_interleave(self.num_groups, dim=1)
        V = V.repeat_interleave(self.num_groups, dim=1)
        
        # Standard scaled dot-product attention
        scores = torch.matmul(Q, K.transpose(-2, -1)) * self.scale
        
        if mask is not None:
            scores = scores.masked_fill(mask, float('-inf'))
        
        weights = F.softmax(scores, dim=-1)
        weights = self.dropout(weights)
        
        output = torch.matmul(weights, V)
        output = output.transpose(1, 2).contiguous().view(B, T, -1)
        
        return self.W_o(output), new_kv_cache


# ── vLLM-style Paged KV Cache Concept ───────────────────────
class PagedKVCacheManager:
    """
    Concept implementation of vLLM's paged attention.
    
    Problem with static KV cache:
    - Allocate max_seq_len upfront → 99% wasted for short sequences
    - Cannot serve variable-length sequences efficiently
    - Internal fragmentation is catastrophic
    
    vLLM Solution: PagedAttention
    - Divide KV cache into fixed-size BLOCKS (pages)
    - Allocate blocks on demand (like OS virtual memory)
    - Non-contiguous blocks linked by block table
    - Near-zero memory waste
    - Enables high-throughput continuous batching
    """
    
    BLOCK_SIZE = 16  # tokens per block (typical: 16-32)
    
    def __init__(self, num_blocks: int, num_kv_heads: int, 
                 head_dim: int, num_layers: int,
                 dtype: torch.dtype = torch.float16):
        self.num_blocks = num_blocks
        self.block_size = self.BLOCK_SIZE
        
        # Physical KV cache: (num_layers, 2, num_blocks, block_size, num_kv_heads, head_dim)
        self.kv_cache = torch.zeros(
            num_layers, 2, num_blocks, self.BLOCK_SIZE, num_kv_heads, head_dim,
            dtype=dtype
        )
        
        # Free block pool
        self.free_blocks = list(range(num_blocks))
        
        # Block table: sequence_id → [block_id_1, block_id_2, ...]
        self.block_tables: dict = {}
        
        total_tokens = num_blocks * self.BLOCK_SIZE
        print(f"Paged KV Cache: {num_blocks} blocks × {self.BLOCK_SIZE} tokens = "
              f"{total_tokens:,} total token capacity")
    
    def allocate_block(self) -> int:
        """Allocate a free block. Returns block_id."""
        if not self.free_blocks:
            raise RuntimeError("KV cache OOM — no free blocks!")
        return self.free_blocks.pop(0)
    
    def free_sequence(self, seq_id: int):
        """Return all blocks of a sequence to the free pool."""
        if seq_id in self.block_tables:
            self.free_blocks.extend(self.block_tables.pop(seq_id))
    
    def append_token(self, seq_id: int, layer_idx: int,
                     key: torch.Tensor, value: torch.Tensor,
                     position: int):
        """Append K,V for a new token, allocating blocks as needed."""
        # Initialize block table for new sequence
        if seq_id not in self.block_tables:
            self.block_tables[seq_id] = []
        
        # Check if we need a new block
        block_idx = position // self.block_size
        slot_idx = position % self.block_size
        
        if block_idx >= len(self.block_tables[seq_id]):
            # Allocate new block
            new_block = self.allocate_block()
            self.block_tables[seq_id].append(new_block)
        
        # Write K,V into physical block
        physical_block = self.block_tables[seq_id][block_idx]
        self.kv_cache[layer_idx, 0, physical_block, slot_idx] = key
        self.kv_cache[layer_idx, 1, physical_block, slot_idx] = value
    
    def utilization(self) -> float:
        """Fraction of blocks in use."""
        used = self.num_blocks - len(self.free_blocks)
        return used / self.num_blocks
```

---

## 2. Flash Attention — IO-Aware Exact Attention

### The Real Bottleneck: Memory Bandwidth, Not FLOPs

Standard attention is **memory-bandwidth-bound**, not compute-bound. The culprit:

```
Standard Attention:
  1. Compute S = QKᵀ           → Write S to HBM (high-bandwidth memory)
  2. Read S from HBM
  3. Compute P = softmax(S)     → Write P to HBM
  4. Read P from HBM
  5. Compute O = PV             → Write O to HBM

HBM bandwidth (A100): 2TB/s
FLOP throughput (A100): 312 TFLOPS

For n=1024, d=64:
  S matrix size: 1024 × 1024 × 2 bytes = 2MB per head
  8 HBM round trips = 16MB of memory traffic per head
  vs just 2×1024×64×2 = 256KB of Q,K,V

Flash Attention Solution:
  Compute attention in TILES that fit in SRAM (fast on-chip memory)
  Never write the full attention matrix to HBM!
  2-4× faster wall-clock time despite same FLOPs!
```

### Flash Attention Algorithm

```
Algorithm (Flash Attention v1 — Dao et al., 2022):

Tile Q into blocks Q₁, Q₂, ...
Tile K, V into blocks K₁,K₂,..., V₁,V₂,...

For each query block Qᵢ:
    Initialize: Oᵢ = 0, ℓᵢ = 0, mᵢ = -∞
    
    For each key-value block (Kⱼ, Vⱼ):
        1. Load Qᵢ, Kⱼ, Vⱼ from HBM → SRAM
        2. Sᵢⱼ = QᵢKⱼᵀ                     (in SRAM)
        3. m̃ᵢⱼ = rowmax(Sᵢⱼ)
        4. P̃ᵢⱼ = exp(Sᵢⱼ - m̃ᵢⱼ)            (numerically stable)
        5. Update online softmax statistics:
           mᵢ_new = max(mᵢ, m̃ᵢⱼ)
           ℓᵢ_new = exp(mᵢ - mᵢ_new) × ℓᵢ + exp(m̃ᵢⱼ - mᵢ_new) × rowsum(P̃ᵢⱼ)
        6. Oᵢ = diag(exp(mᵢ - mᵢ_new))⁻¹ × (diag(exp(mᵢ - mᵢ_new)) × Oᵢ + P̃ᵢⱼVⱼ)
        7. Update: mᵢ = mᵢ_new, ℓᵢ = ℓᵢ_new
    
    8. Oᵢ = diag(ℓᵢ)⁻¹ × Oᵢ               (final normalization)
    9. Write Oᵢ to HBM

Key: The full n×n attention matrix NEVER exists in HBM!
HBM reads: O(n·d) instead of O(n²)
```

```python
import torch
import torch.nn.functional as F
import math


def flash_attention_reference(Q: torch.Tensor, K: torch.Tensor, 
                               V: torch.Tensor,
                               block_size: int = 64,
                               causal: bool = False) -> torch.Tensor:
    """
    Reference tiled attention simulating Flash Attention behavior.
    (Actual Flash Attention is implemented in CUDA kernels)
    
    Q, K, V: (batch, heads, seq_len, head_dim)
    Returns: (batch, heads, seq_len, head_dim)
    """
    B, H, N, D = Q.shape
    scale = D ** -0.5
    
    output = torch.zeros_like(Q)
    
    for q_start in range(0, N, block_size):
        q_end = min(q_start + block_size, N)
        Qi = Q[:, :, q_start:q_end, :]   # (B, H, block, D)
        
        # Online softmax state
        m_i = torch.full((B, H, q_end - q_start, 1), float('-inf'), 
                         device=Q.device, dtype=Q.dtype)
        l_i = torch.zeros(B, H, q_end - q_start, 1, 
                          device=Q.device, dtype=Q.dtype)
        O_i = torch.zeros(B, H, q_end - q_start, D, 
                          device=Q.device, dtype=Q.dtype)
        
        for k_start in range(0, N, block_size):
            k_end = min(k_start + block_size, N)
            Kj = K[:, :, k_start:k_end, :]
            Vj = V[:, :, k_start:k_end, :]
            
            # Causal mask: Q positions < K positions → -inf
            Sij = torch.matmul(Qi, Kj.transpose(-2, -1)) * scale
            
            if causal:
                q_pos = torch.arange(q_start, q_end, device=Q.device)
                k_pos = torch.arange(k_start, k_end, device=Q.device)
                causal_mask = k_pos[None, :] > q_pos[:, None]
                Sij = Sij.masked_fill(causal_mask.unsqueeze(0).unsqueeze(0), 
                                       float('-inf'))
            
            # Online softmax update
            m_ij = Sij.max(dim=-1, keepdim=True).values  # rowmax
            P_ij = torch.exp(Sij - m_ij)
            l_ij = P_ij.sum(dim=-1, keepdim=True)        # rowsum
            
            m_new = torch.maximum(m_i, m_ij)
            l_new = (torch.exp(m_i - m_new) * l_i + 
                     torch.exp(m_ij - m_new) * l_ij)
            
            O_i = (torch.exp(m_i - m_new) * O_i + 
                   torch.exp(m_ij - m_new) * torch.matmul(P_ij, Vj))
            
            m_i, l_i = m_new, l_new
        
        output[:, :, q_start:q_end, :] = O_i / l_i
    
    return output


def compare_attention_methods(seq_len: int = 256, 
                               batch: int = 2, 
                               heads: int = 8,
                               head_dim: int = 64):
    """Compare standard vs Flash Attention outputs and timing."""
    import time
    
    Q = torch.randn(batch, heads, seq_len, head_dim, dtype=torch.float32)
    K = torch.randn(batch, heads, seq_len, head_dim, dtype=torch.float32)
    V = torch.randn(batch, heads, seq_len, head_dim, dtype=torch.float32)
    
    # Standard attention
    t0 = time.perf_counter()
    scores = torch.matmul(Q, K.transpose(-2, -1)) / math.sqrt(head_dim)
    weights = F.softmax(scores, dim=-1)
    std_out = torch.matmul(weights, V)
    std_time = time.perf_counter() - t0
    
    # Tiled (Flash-style) attention
    t0 = time.perf_counter()
    flash_out = flash_attention_reference(Q, K, V, block_size=64)
    flash_time = time.perf_counter() - t0
    
    # Using PyTorch 2.0+ built-in (dispatches to CUDA Flash Attention)
    t0 = time.perf_counter()
    pt_out = F.scaled_dot_product_attention(Q, K, V, is_causal=False)
    pt_time = time.perf_counter() - t0
    
    max_diff = (std_out - flash_out).abs().max().item()
    
    print(f"Sequence length: {seq_len}")
    print(f"Standard attention: {std_time*1000:.2f}ms")
    print(f"Tiled (Flash-ref):  {flash_time*1000:.2f}ms")
    print(f"PyTorch 2.0 (SDPA): {pt_time*1000:.2f}ms")
    print(f"Max numerical diff: {max_diff:.2e}")
    
    # Memory comparison
    n2_attn_matrix_gb = batch * heads * seq_len * seq_len * 4 / (1024**3)
    print(f"\nStandard: {n2_attn_matrix_gb*1000:.1f}MB for attention matrix")
    print(f"Flash Attention: O(1) extra memory (blocks fit in SRAM)")
```

### Flash Attention 2 Key Improvements

```
FA1 → FA2 improvements:
1. Fewer non-matmul FLOPs (rescaling operations reduced)
2. Better parallelism: parallelize over seq_len (not just batch×heads)
3. Work partition optimized for forward AND backward pass
4. 2× speedup over FA1 on A100

FA2 → FA3 (2024) improvements:
- Native FP8 support
- Async execution (overlap compute with memory ops)
- 1.5-2× over FA2 on H100
```

---

## 3. Speculative Decoding — 2-4× Free Speedup

### The Problem: Autoregressive Decoding is Sequential

```
Standard decoding (no parallelism):
  Token 1: [forward pass] → token₁
  Token 2: [forward pass] → token₂         ← Cannot be parallelized!
  Token 3: [forward pass] → token₃
  ...

GPUs are embarrassingly parallel but autoregressive generation 
uses them sequentially — massive GPU underutilization!
```

### The Speculative Decoding Insight

Use a **small, fast draft model** to speculatively generate k tokens, then verify all k tokens with the **large target model in one parallel forward pass**.

```
Draft model (e.g., 7B):    Generates k=5 tokens: [t₁, t₂, t₃, t₄, t₅]
                                                    (fast, cheap)
Target model (e.g., 70B): ONE forward pass verifies all 5 tokens:
                            - Compute P_target(t₁|context)
                            - Compute P_target(t₂|context, t₁)
                            - ...
                            - Accept/reject based on token ratios
                                                    (expensive but parallel!)

If all 5 accepted: 5 tokens generated at cost of ~1 target pass!
If t₃ rejected:    Accept t₁, t₂, reject t₃ → resample from target
```

### Acceptance Probability

```
For draft token x at position i:
P_draft(x) = draft model's probability
P_target(x) = target model's probability

Accept x with probability: min(1, P_target(x) / P_draft(x))

If accepted: use draft token
If rejected: resample from adjusted distribution:
  P_adjusted(x) ∝ max(0, P_target(x) - P_draft(x))

Key property: The output distribution EXACTLY matches target model!
(Speculative decoding is lossless — mathematically equivalent)
```

### Implementation

```python
import torch
import torch.nn.functional as F
from typing import Optional, Callable


class SpeculativeDecoder:
    """
    Speculative Decoding implementation.
    
    Speed gain: (1 + alpha × k) / (1 + k × cost_ratio)
    Where:
      alpha = average acceptance rate (typically 0.7-0.9 for good draft models)
      k = speculation length (typically 4-8)
      cost_ratio = draft_cost / target_cost (typically 0.1-0.2)
    
    With k=5, alpha=0.8, cost_ratio=0.1:
      speedup = (1 + 0.8×5) / (1 + 5×0.1) = 5 / 1.5 ≈ 3.3×
    """
    
    def __init__(self, 
                 target_model,
                 draft_model,
                 target_tokenizer,
                 speculation_length: int = 5,
                 temperature: float = 1.0):
        self.target = target_model
        self.draft = draft_model
        self.tokenizer = target_tokenizer
        self.k = speculation_length
        self.temperature = temperature
        
        self.acceptance_history = []
    
    def _sample(self, logits: torch.Tensor, 
                temperature: float = 1.0) -> Tuple[int, torch.Tensor]:
        """Sample token and return (token_id, probabilities)."""
        if temperature == 0:
            token_id = logits.argmax(-1)
            probs = torch.zeros_like(logits)
            probs[token_id] = 1.0
        else:
            probs = F.softmax(logits / temperature, dim=-1)
            token_id = torch.multinomial(probs, num_samples=1).squeeze()
        return int(token_id), probs
    
    def speculative_step(self, 
                          input_ids: torch.Tensor) -> Tuple[torch.Tensor, dict]:
        """
        One speculative decoding step.
        
        1. Draft model generates k tokens
        2. Target model verifies all k tokens in parallel
        3. Accept/reject based on probability ratios
        
        Returns (generated_tokens, stats)
        """
        device = input_ids.device
        original_len = input_ids.shape[1]
        
        # ── Phase 1: Draft Generation ──────────────────────
        draft_tokens = []
        draft_probs_list = []
        
        draft_input = input_ids.clone()
        
        for _ in range(self.k):
            with torch.no_grad():
                draft_logits = self.draft(draft_input).logits[:, -1, :]
            
            token_id, draft_probs = self._sample(
                draft_logits.squeeze(0), self.temperature
            )
            draft_tokens.append(token_id)
            draft_probs_list.append(draft_probs)
            
            # Append to draft sequence
            draft_input = torch.cat([
                draft_input, 
                torch.tensor([[token_id]], device=device)
            ], dim=1)
        
        # ── Phase 2: Target Verification (ONE forward pass!) ──
        # Concatenate input with ALL draft tokens
        full_input = draft_input  # shape: (1, original_len + k)
        
        with torch.no_grad():
            target_logits = self.target(full_input).logits  # (1, seq_len+k, vocab)
        
        # Extract logits for each draft position
        # Position i predicts token at position i+1
        target_probs_list = []
        for i in range(self.k):
            pos_logits = target_logits[:, original_len - 1 + i, :]
            _, target_probs = self._sample(
                pos_logits.squeeze(0), self.temperature
            )
            target_probs_list.append(target_probs)
        
        # ── Phase 3: Accept/Reject ────────────────────────────
        accepted_tokens = []
        n_accepted = 0
        
        for i, (token_id, q_probs, p_probs) in enumerate(zip(
            draft_tokens, draft_probs_list, target_probs_list
        )):
            # Acceptance probability: min(1, P_target / P_draft)
            p_token = p_probs[token_id].item()
            q_token = q_probs[token_id].item()
            accept_prob = min(1.0, p_token / (q_token + 1e-10))
            
            if torch.rand(1).item() < accept_prob:
                accepted_tokens.append(token_id)
                n_accepted += 1
            else:
                # Reject: resample from adjusted distribution
                adjusted = torch.clamp(p_probs - q_probs, min=0)
                adjusted = adjusted / (adjusted.sum() + 1e-10)
                
                if adjusted.sum() > 0:
                    resampled = torch.multinomial(adjusted, 1).item()
                    accepted_tokens.append(resampled)
                break
        
        # Always add one token from target for last accepted position
        if n_accepted == self.k:
            final_logits = target_logits[:, original_len - 1 + self.k, :]
            final_token, _ = self._sample(
                final_logits.squeeze(0), self.temperature
            )
            accepted_tokens.append(final_token)
        
        self.acceptance_history.append(n_accepted / self.k)
        
        return accepted_tokens, {
            "n_accepted": n_accepted,
            "total_draft": self.k,
            "acceptance_rate": n_accepted / self.k
        }
    
    def generate(self, prompt: str, max_new_tokens: int = 100) -> str:
        """Full generation loop with speculative decoding."""
        input_ids = self.tokenizer(prompt, return_tensors="pt").input_ids
        
        all_tokens = input_ids[0].tolist()
        total_accepted = 0
        total_generated = 0
        
        while total_generated < max_new_tokens:
            ids_tensor = torch.tensor([all_tokens])
            new_tokens, stats = self.speculative_step(ids_tensor)
            
            all_tokens.extend(new_tokens[:max_new_tokens - total_generated])
            total_generated += len(new_tokens)
            total_accepted += stats["n_accepted"]
            
            if self.tokenizer.eos_token_id in new_tokens:
                break
        
        avg_acceptance = total_accepted / max(total_generated, 1)
        print(f"Average acceptance rate: {avg_acceptance:.2%}")
        print(f"Effective speedup: ~{1 + avg_acceptance * self.k:.1f}×")
        
        return self.tokenizer.decode(all_tokens, skip_special_tokens=True)
    
    @property
    def avg_acceptance_rate(self) -> float:
        if not self.acceptance_history:
            return 0.0
        return sum(self.acceptance_history) / len(self.acceptance_history)
```

---

## 4. Mixture of Experts (MoE)

### The Core Idea

Instead of activating ALL model parameters for every token, MoE uses a **routing network** to select only a subset of "expert" sub-networks. This gives:

```
Dense model: ALL parameters activated per token
  - 70B model: 70B params used per token

MoE model (e.g., Mixtral 8×7B):
  - 8 experts × 7B params = 56B total params
  - BUT only 2 experts active per token ≈ 14B effective compute!
  - Effectively: 14B compute cost, 56B model quality!
```

### Architecture

```
Input token representation x
         │
    ┌────▼────┐
    │  Router │  → Softmax over E experts → Top-K routing weights
    └────┬────┘
         │
    ┌────┴────────────────────────────────────┐
    │                                          │
  Expert₁    Expert₂   ...   Expert_E         │ (only K activated)
  (FFN₁)     (FFN₂)          (FFN_E)          │
    │           │                │             │
    └───────────┴────────────────┘             │
              │   Weighted sum by routing weights
              ▼
           Output
```

### Mathematical Foundation

```
Router: G(x) = Softmax(TopK(x · W_g))
  W_g ∈ ℝ^(d_model × E) — gate projection

For top-K routing (K=2):
  Select 2 highest gate scores → {g₁, g₂}
  Normalize: w₁ = g₁/(g₁+g₂), w₂ = g₂/(g₁+g₂)
  Output = w₁ × FFN₁(x) + w₂ × FFN₂(x)

Load Balancing Loss (critical!):
  Without it: routing collapses → all tokens go to 1-2 experts
  
  L_balance = α × E × Σᵢ (fᵢ × pᵢ)
  
  fᵢ = fraction of tokens routed to expert i
  pᵢ = average routing probability for expert i
  α = load balancing coefficient (typical: 0.01)
```

### Implementation

```python
import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Tuple


class MoERouter(nn.Module):
    """
    Top-K routing network for Mixture of Experts.
    """
    
    def __init__(self, d_model: int, num_experts: int, 
                 top_k: int = 2, noise_std: float = 0.1):
        super().__init__()
        self.num_experts = num_experts
        self.top_k = top_k
        self.noise_std = noise_std
        
        # Gate projection: d_model → num_experts scores
        self.gate = nn.Linear(d_model, num_experts, bias=False)
    
    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Args:
            x: (batch × seq_len, d_model) — flattened token representations
        
        Returns:
            routing_weights: (batch × seq_len, top_k) — normalized weights
            expert_indices:  (batch × seq_len, top_k) — which experts
            load_balance_loss: scalar — auxiliary balancing loss
        """
        # Compute gate logits
        gate_logits = self.gate(x)  # (N, E)
        
        # Add noise during training (improves load balancing)
        if self.training and self.noise_std > 0:
            gate_logits += torch.randn_like(gate_logits) * self.noise_std
        
        # Top-K selection
        top_k_vals, top_k_idx = torch.topk(gate_logits, self.top_k, dim=-1)
        
        # Normalize top-K weights to sum to 1
        routing_weights = F.softmax(top_k_vals, dim=-1)
        
        # Load balancing loss (Fedus et al., Switch Transformer)
        # Encourages uniform distribution across experts
        probs = F.softmax(gate_logits, dim=-1)  # (N, E)
        
        # f_i = fraction of tokens assigned to expert i
        ones_hot = torch.zeros_like(probs)
        ones_hot.scatter_(-1, top_k_idx[:, 0:1], 1.0)  # primary expert
        f_i = ones_hot.mean(0)  # (E,)
        
        # p_i = average routing probability for expert i
        p_i = probs.mean(0)  # (E,)
        
        load_balance_loss = self.num_experts * (f_i * p_i).sum()
        
        return routing_weights, top_k_idx, load_balance_loss


class Expert(nn.Module):
    """Single FFN expert."""
    
    def __init__(self, d_model: int, d_ff: int, dropout: float = 0.0):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(d_model, d_ff, bias=False),
            nn.SiLU(),  # Swish activation (used in LLaMA/Mixtral)
            nn.Dropout(dropout),
            nn.Linear(d_ff, d_model, bias=False)
        )
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class SparseMoELayer(nn.Module):
    """
    Sparse Mixture of Experts layer (Mixtral-style).
    
    Replaces the FFN in each Transformer block with E experts.
    Only top-K experts activated per token.
    
    Key implementation challenge:
    Tokens need to be DISPATCHED to their assigned experts,
    then COMBINED back after expert computation.
    """
    
    def __init__(self, d_model: int, d_ff: int,
                 num_experts: int = 8, top_k: int = 2,
                 dropout: float = 0.0, 
                 load_balance_coeff: float = 0.01):
        super().__init__()
        
        self.num_experts = num_experts
        self.top_k = top_k
        self.load_balance_coeff = load_balance_coeff
        
        self.router = MoERouter(d_model, num_experts, top_k)
        self.experts = nn.ModuleList([
            Expert(d_model, d_ff, dropout) for _ in range(num_experts)
        ])
    
    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        x: (batch, seq_len, d_model)
        Returns: (output, load_balance_loss)
        """
        B, T, D = x.shape
        
        # Flatten batch and sequence dimensions
        x_flat = x.view(-1, D)  # (B*T, D)
        N = x_flat.shape[0]
        
        # Get routing decisions
        routing_weights, expert_indices, lb_loss = self.router(x_flat)
        # routing_weights: (N, top_k)
        # expert_indices:  (N, top_k)
        
        # Initialize output
        output = torch.zeros_like(x_flat)
        
        # Dispatch tokens to experts and combine results
        # Group by expert for efficiency
        for expert_idx in range(self.num_experts):
            # Find tokens assigned to this expert
            # expert_indices[:, 0] = primary expert, [:, 1] = secondary
            for k in range(self.top_k):
                mask = (expert_indices[:, k] == expert_idx)  # (N,) bool
                if not mask.any():
                    continue
                
                # Tokens for this expert at this k position
                token_subset = x_flat[mask]                # (n_tokens, D)
                weights = routing_weights[mask, k:k+1]     # (n_tokens, 1)
                
                # Expert computation
                expert_out = self.experts[expert_idx](token_subset)  # (n_tokens, D)
                
                # Weighted add to output
                output[mask] += weights * expert_out
        
        output = output.view(B, T, D)
        return output, lb_loss * self.load_balance_coeff


class MoETransformerBlock(nn.Module):
    """
    Transformer block with MoE replacing the FFN layer.
    Every other block = dense FFN; alternating blocks = MoE (Mixtral style).
    """
    
    def __init__(self, d_model: int, num_heads: int,
                 num_experts: int = 8, top_k: int = 2,
                 d_ff_per_expert: int = None, dropout: float = 0.1):
        super().__init__()
        
        d_ff = d_ff_per_expert or (d_model * 4 // num_experts)
        
        self.norm1 = nn.RMSNorm(d_model) if hasattr(nn, 'RMSNorm') else nn.LayerNorm(d_model)
        self.norm2 = nn.RMSNorm(d_model) if hasattr(nn, 'RMSNorm') else nn.LayerNorm(d_model)
        
        self.self_attn = GroupedQueryAttention(d_model, num_heads, 
                                               max(1, num_heads // 8))
        self.moe = SparseMoELayer(d_model, d_ff, num_experts, top_k, dropout)
    
    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        # Self-attention
        attn_out, _ = self.self_attn(self.norm1(x))
        x = x + attn_out
        
        # MoE FFN
        moe_out, lb_loss = self.moe(self.norm2(x))
        x = x + moe_out
        
        return x, lb_loss


def moe_stats_comparison():
    """Compare dense vs MoE parameter counts and compute."""
    print("=" * 60)
    print("DENSE vs MoE COMPARISON")
    print("=" * 60)
    
    configs = [
        {"name": "Dense 7B", "params": 7e9, "active": 7e9},
        {"name": "Dense 70B", "params": 70e9, "active": 70e9},
        {"name": "Mixtral 8×7B", "params": 47e9, "active": 13e9},
        {"name": "GPT-4 est. 8×220B", "params": 1.8e12, "active": 440e9},
    ]
    
    print(f"\n{'Model':<20} {'Total Params':>15} {'Active Params':>15} {'Efficiency':>12}")
    print("-" * 65)
    for cfg in configs:
        eff = cfg['params'] / cfg['active']
        print(f"{cfg['name']:<20} "
              f"{cfg['params']/1e9:>14.0f}B "
              f"{cfg['active']/1e9:>14.0f}B "
              f"{eff:>11.1f}×")
```

---

## 5. Continuous Batching

### Why Static Batching Is Inefficient

```
Static batching (naive):
  Batch = [request_A (1000 tokens), request_B (50 tokens)]
  
  Processing: Run both until BOTH complete
  Timeline:   ████████████████████████████████████  request_A
              ████░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░  request_B (950 tokens WASTED)
  
  GPU is 95% wasted waiting for request_A!

Continuous batching (vLLM, TGI):
  As each request finishes, immediately insert new request
  
  Timeline:   ████████████████████████████████████  request_A
              ████|request_C|request_D|request_E...  request_B finishes → new requests
  
  GPU always saturated at ~95% utilization!
```

```python
from dataclasses import dataclass, field
from enum import Enum
import queue
import threading
import time
from typing import Dict


class RequestState(Enum):
    WAITING = "waiting"
    PREFILL = "prefill"      # Processing prompt
    DECODING = "decoding"    # Generating tokens
    FINISHED = "finished"


@dataclass
class InferenceRequest:
    request_id: str
    prompt: str
    max_new_tokens: int = 512
    temperature: float = 1.0
    state: RequestState = RequestState.WAITING
    generated_tokens: list = field(default_factory=list)
    arrival_time: float = field(default_factory=time.time)
    start_time: float = 0.0
    finish_time: float = 0.0


class ContinuousBatchingScheduler:
    """
    Continuous batching scheduler for LLM inference.
    
    Key insight: At each forward pass, different requests may be at
    different stages (prefill vs decoding). The scheduler packs them
    optimally into a single batch.
    
    This is the core of vLLM, TGI (Text Generation Inference),
    and other production LLM serving systems.
    """
    
    def __init__(self, max_batch_tokens: int = 8192,
                 max_batch_size: int = 64):
        self.max_batch_tokens = max_batch_tokens
        self.max_batch_size = max_batch_size
        
        self.waiting_queue: queue.Queue = queue.Queue()
        self.active_requests: Dict[str, InferenceRequest] = {}
        self.finished_requests: list = []
        
        self.total_requests = 0
        self.total_tokens_generated = 0
    
    def submit(self, request: InferenceRequest):
        """Submit a new inference request."""
        self.waiting_queue.put(request)
        self.total_requests += 1
    
    def schedule_batch(self) -> list:
        """
        Schedule the next batch of requests.
        Mix of prefill (new requests) and decoding (ongoing requests).
        """
        batch = []
        batch_tokens = 0
        
        # Add ongoing decoding requests first (they're cheap — 1 token each)
        for req in list(self.active_requests.values()):
            if req.state == RequestState.DECODING:
                batch.append(req)
                batch_tokens += 1  # 1 new token per decoding step
        
        # Fill remaining capacity with new requests (prefill)
        while (not self.waiting_queue.empty() and 
               len(batch) < self.max_batch_size):
            
            req = self.waiting_queue.get_nowait()
            prompt_tokens = len(req.prompt.split())  # Approximate
            
            if batch_tokens + prompt_tokens > self.max_batch_tokens:
                self.waiting_queue.put(req)  # Put back, batch full
                break
            
            req.state = RequestState.PREFILL
            req.start_time = time.time()
            self.active_requests[req.request_id] = req
            batch.append(req)
            batch_tokens += prompt_tokens
        
        return batch
    
    def process_batch(self, batch: list, model_fn) -> None:
        """
        Execute one forward pass for the entire batch.
        Handles mixed prefill + decoding.
        """
        for req in batch:
            if req.state == RequestState.PREFILL:
                # Full prompt forward pass
                new_token = model_fn(req.prompt + "".join(req.generated_tokens))
                req.generated_tokens.append(new_token)
                req.state = RequestState.DECODING
            
            elif req.state == RequestState.DECODING:
                # Single-token forward pass (uses KV cache)
                new_token = model_fn(req.generated_tokens[-1])
                req.generated_tokens.append(new_token)
            
            # Check completion conditions
            if (len(req.generated_tokens) >= req.max_new_tokens or
                    new_token == "<EOS>"):
                req.state = RequestState.FINISHED
                req.finish_time = time.time()
                self.finished_requests.append(req)
                del self.active_requests[req.request_id]
                
                tokens_generated = len(req.generated_tokens)
                self.total_tokens_generated += tokens_generated
                latency = req.finish_time - req.start_time
                print(f"  Request {req.request_id}: {tokens_generated} tokens "
                      f"in {latency:.2f}s ({tokens_generated/latency:.0f} tok/s)")
    
    def throughput_stats(self) -> dict:
        """Compute throughput statistics."""
        if not self.finished_requests:
            return {}
        
        total_time = max(r.finish_time for r in self.finished_requests) - \
                     min(r.arrival_time for r in self.finished_requests)
        
        return {
            "total_requests": len(self.finished_requests),
            "total_tokens": self.total_tokens_generated,
            "tokens_per_second": self.total_tokens_generated / total_time,
            "avg_latency": sum(r.finish_time - r.start_time 
                              for r in self.finished_requests) / len(self.finished_requests),
        }
```

---

## 6. Architect-Level Performance Analysis

### LLM Inference Roofline Model

```python
class LLMPerformanceAnalyzer:
    """
    Roofline model for LLM inference bottleneck analysis.
    Determines whether you're compute-bound or memory-bandwidth-bound.
    """
    
    # A100 80GB SXM specs
    A100_SPECS = {
        "memory_bandwidth_tbs": 2.0,    # 2 TB/s HBM bandwidth
        "compute_tflops_bf16": 312,     # 312 TFLOPS BF16
        "compute_tflops_fp8": 624,      # 624 TFLOPS FP8
        "vram_gb": 80,
    }
    
    H100_SPECS = {
        "memory_bandwidth_tbs": 3.35,
        "compute_tflops_bf16": 989,
        "compute_tflops_fp8": 1979,
        "vram_gb": 80,
    }
    
    def analyze(self, 
                model_params_b: float,     # Model params in billions
                batch_size: int,
                seq_len: int,
                dtype_bytes: int = 2,      # 2=FP16/BF16, 1=INT8, 0.5=INT4
                gpu: str = "A100",
                operation: str = "decode") -> dict:
        """
        Determine compute vs memory bottleneck.
        
        Key insight: 
          Arithmetic Intensity (AI) = FLOPs / Bytes
          If AI > hardware ratio → compute-bound
          If AI < hardware ratio → memory-bandwidth-bound
        
        For LLM decode: Almost always memory-bandwidth-bound!
        (Each token requires loading ALL weights, but only does 1 forward pass)
        """
        specs = self.A100_SPECS if gpu == "A100" else self.H100_SPECS
        
        params = model_params_b * 1e9
        
        if operation == "decode":
            # Single token decode: 2 × params FLOPs (matmul)
            flops = 2 * params * batch_size  # FLOPS per step
            bytes_loaded = params * dtype_bytes  # Load all weights
            
            arithmetic_intensity = flops / bytes_loaded  # FLOPs/byte
            hardware_ratio = specs["compute_tflops_bf16"] * 1e12 / \
                            (specs["memory_bandwidth_tbs"] * 1e12)
            
            is_compute_bound = arithmetic_intensity > hardware_ratio
            
        elif operation == "prefill":
            # Prefill: O(seq_len × params) FLOPs
            flops = 2 * params * batch_size * seq_len
            bytes_loaded = params * dtype_bytes + \
                          batch_size * seq_len ** 2 * dtype_bytes  # Attention matrix
            
            arithmetic_intensity = flops / bytes_loaded
            hardware_ratio = specs["compute_tflops_bf16"] * 1e12 / \
                            (specs["memory_bandwidth_tbs"] * 1e12)
            
            is_compute_bound = arithmetic_intensity > hardware_ratio
        
        # Theoretical throughput
        if is_compute_bound:
            tokens_per_sec = (specs["compute_tflops_bf16"] * 1e12) / (2 * params)
            bottleneck = "COMPUTE (increase batch size or use faster GPU)"
        else:
            tokens_per_sec = (specs["memory_bandwidth_tbs"] * 1e12) / \
                           (params * dtype_bytes)
            bottleneck = "MEMORY BANDWIDTH (quantize weights or use HBM3 GPU)"
        
        print(f"\n=== LLM Performance Analysis ===")
        print(f"Model: {model_params_b}B params, {dtype_bytes*8}-bit")
        print(f"Operation: {operation}, batch={batch_size}, seq={seq_len}")
        print(f"GPU: {gpu}")
        print(f"\nArithmetic Intensity: {arithmetic_intensity:.1f} FLOPs/byte")
        print(f"Hardware Ratio:       {hardware_ratio:.1f} FLOPs/byte")
        print(f"Bottleneck: {bottleneck}")
        print(f"Theoretical throughput: {tokens_per_sec:.0f} tokens/sec/GPU")
        
        return {
            "is_compute_bound": is_compute_bound,
            "arithmetic_intensity": arithmetic_intensity,
            "hardware_ratio": hardware_ratio,
            "theoretical_tokens_per_sec": tokens_per_sec,
            "bottleneck": bottleneck
        }


if __name__ == "__main__":
    analyzer = LLMPerformanceAnalyzer()
    
    print("=== Decode phase analysis ===")
    # LLaMA-2-70B decode, batch=1
    analyzer.analyze(70, batch_size=1, seq_len=2048, 
                     dtype_bytes=2, gpu="A100", operation="decode")
    
    # LLaMA-2-70B decode, batch=32 (larger batch → might become compute-bound)
    print("\n=== Same model, larger batch ===")
    analyzer.analyze(70, batch_size=32, seq_len=2048,
                     dtype_bytes=2, gpu="A100", operation="decode")
    
    print("\n=== Prefill phase analysis ===")
    analyzer.analyze(70, batch_size=1, seq_len=4096,
                     dtype_bytes=2, gpu="A100", operation="prefill")
```

---

## Quick Revision Summary

| Technique | Problem Solved | Key Insight | Memory/Speed |
|-----------|---------------|-------------|-------------|
| **KV Cache** | Redundant O(n²) compute | Store K,V; reuse per step | Memory: O(n·L·H·D) |
| **GQA** | KV cache too large | Share K,V across Q head groups | 8× KV memory reduction |
| **Flash Attention** | HBM bandwidth bottleneck | Tiled SRAM computation; never write n² matrix | 2-4× wall-clock speedup |
| **Speculative Decoding** | Sequential decode underutilizes GPU | Draft fast → verify parallel | 2-4× latency reduction |
| **MoE** | Scale params without scaling compute | Route to top-K of E experts | Cost = dense/E, quality ≈ dense |
| **Continuous Batching** | GPU idle on short sequences | Insert new requests mid-generation | 5-10× throughput increase |
| **PagedAttention** | KV cache memory fragmentation | Block-based virtual memory for KV | Near-zero waste, 2-4× throughput |

### Architect Interview Flashpoints

1. **Why does batch_size=1 decode saturate memory bandwidth?** — Each token loads 100% of weights (140GB for 70B FP16) from HBM but only performs 2×70B FLOPs → arithmetic intensity far below hardware roofline
2. **What breaks at long context (e.g., 128K tokens)?** — KV cache size grows linearly; at 128K, LLaMA-3-70B KV cache = 128K × 80layers × 8kv_heads × 128dim × 2 × 2bytes = 26GB per request
3. **MoE load collapse and how to fix it?** — All tokens route to same 1-2 experts; fix with auxiliary load balancing loss, token dropping, expert choice routing
4. **Speculative decoding acceptance rate determinants?** — Draft/target model KL divergence; higher temperature = more randomness = lower acceptance; best for near-greedy decoding
5. **Flash Attention vs standard: same FLOPs?** — Yes, same FLOPs! FA is faster because it's IO-bound not compute-bound; eliminates HBM round-trips for the O(n²) attention matrix
6. **Why paged attention enables more concurrent requests?** — Without paging: allocate max_seq_len for every request upfront → 95% waste; paged: allocate 16-token blocks on demand → 99%+ utilization

---

*Next: [Module 13 — RAG & Agentic Systems](./13_rag_and_agentic_systems.md)*
