# Module 14 — Distributed Training & Production Inference Infrastructure

> **Level:** Staff / Principal / Architect  
> **Interview Weight:** ⭐⭐⭐⭐⭐ (Architect-defining topic — almost never covered by junior candidates)

---

## The Scale Problem

```
GPT-3 (175B parameters) in FP16:
  175B × 2 bytes = 350 GB  ← Does not fit on any single GPU (max 80GB A100)

Training memory (model + gradients + optimizer):
  Params:     350 GB  (FP16)
  Gradients:  350 GB  (FP16)
  Optimizer:  1400 GB (Adam: 2× FP32 copies)
  Total:     ~2100 GB  ← Need 26× 80GB GPUs just for the model!

Solution: Distribute across many GPUs using parallelism strategies.
```

---

## 1. Parallelism Strategies

### 1.1 Data Parallelism (DP)

**Concept:** Replicate full model on each GPU. Each GPU processes a different mini-batch. Gradients are aggregated (all-reduce) after each backward pass.

```
GPU 0: model copy | batch_0 → loss_0 → grads_0 ─────┐
GPU 1: model copy | batch_1 → loss_1 → grads_1 ─────┤ AllReduce → avg grads → update
GPU 2: model copy | batch_2 → loss_2 → grads_2 ─────┤
GPU 3: model copy | batch_3 → loss_3 → grads_3 ─────┘

Effective batch size = batch_per_gpu × num_gpus
```

**Limitation:** Each GPU needs full model copy → doesn't solve memory problem.

### 1.2 Tensor Parallelism (TP) — Megatron-LM style

**Concept:** Split individual weight matrices across GPUs. Each GPU holds a shard of every layer.

```
Linear layer: Y = XW   (X: d_model, W: d_model × d_ff)

Without TP: One GPU holds full W (d_model × d_ff)

With TP (column parallel):
  GPU 0 holds W[:, :d_ff/2]   → partial output Y_0 = X × W_0
  GPU 1 holds W[:, d_ff/2:]   → partial output Y_1 = X × W_1
  → AllGather: Y = concat(Y_0, Y_1)

For attention:
  Split attention heads across GPUs
  GPU 0: heads 0-7
  GPU 1: heads 8-15
  ...each GPU independently computes its head outputs
  → AllReduce at end
```

**Communication:** Requires AllReduce after every layer (high bandwidth needed).

### 1.3 Pipeline Parallelism (PP) — GPipe style

**Concept:** Split model layers across GPUs. GPU 0 runs layers 0-N/4, GPU 1 runs layers N/4-N/2, etc.

```
GPU 0: Layer 0-9   (micro-batch 1 → micro-batch 2 → ...)
GPU 1: Layer 10-19
GPU 2: Layer 20-29
GPU 3: Layer 30-39

Micro-batching reduces pipeline bubble:
Timeline:
 GPU0: [MB1_fwd] [MB2_fwd] [MB3_fwd] [MB4_fwd] [MB4_bwd] [MB3_bwd] [MB2_bwd] [MB1_bwd]
 GPU1:           [MB1_fwd] [MB2_fwd] [MB3_fwd] [MB4_fwd] [MB4_bwd] [MB3_bwd] [MB2_bwd] [MB1_bwd]
 ...

Bubble fraction = (p-1)/(m+p-1)  where p=stages, m=micro-batches
With p=4, m=8: bubble = 3/11 = 27%
```

### 1.4 FSDP — Fully Sharded Data Parallel

**Concept:** ZeRO-3 style — shard parameters, gradients, AND optimizer states across all GPUs.

```
ZeRO-1: Shard optimizer states (4× memory reduction)
ZeRO-2: Shard optimizer states + gradients (8× reduction)
ZeRO-3 (FSDP): Shard everything including params (N× reduction, N=num_GPUs)

For each forward/backward pass:
  1. AllGather params for current layer → compute → free params
  2. Compute gradients
  3. ReduceScatter gradients → each GPU holds gradient shard
  4. Update optimizer → each GPU holds optimizer state shard

Memory per GPU: Total_memory / num_GPUs  ← Linear scaling!
```

```python
import torch
import torch.distributed as dist
from torch.distributed.fsdp import (
    FullyShardedDataParallel as FSDP,
    ShardingStrategy,
    MixedPrecision,
    BackwardPrefetch,
    CPUOffload
)
from torch.distributed.fsdp.wrap import (
    size_based_auto_wrap_policy,
    transformer_auto_wrap_policy
)
from torch.distributed.fsdp.fully_sharded_data_parallel import StateDictType
import functools
import os


def setup_distributed():
    """Initialize distributed training."""
    dist.init_process_group(backend="nccl")  # NCCL for GPU-GPU
    torch.cuda.set_device(int(os.environ.get("LOCAL_RANK", 0)))


def get_fsdp_model(model: torch.nn.Module,
                   transformer_layer_cls,
                   sharding_strategy: str = "FULL_SHARD",
                   mixed_precision: bool = True,
                   cpu_offload: bool = False,
                   min_num_params: int = 1e6) -> FSDP:
    """
    Wrap model with FSDP for efficient distributed training.
    
    sharding_strategy choices:
      FULL_SHARD:     ZeRO-3 — maximum memory savings
      SHARD_GRAD_OP:  ZeRO-2 — shard grads+optimizer only
      NO_SHARD:       Standard DDP — replicate on each GPU
    
    cpu_offload: Offload optimizer states to CPU RAM
                 → More memory on GPU, but slower (CPU↔GPU transfer)
    """
    # Mixed precision policy: compute in BF16, store in FP32
    mp_policy = MixedPrecision(
        param_dtype=torch.bfloat16,
        reduce_dtype=torch.bfloat16,    # Gradient reduction
        buffer_dtype=torch.bfloat16,
    ) if mixed_precision else None
    
    # Auto-wrap policy: wrap each transformer block independently
    # This ensures each block's params are sharded as a unit
    auto_wrap_policy = functools.partial(
        transformer_auto_wrap_policy,
        transformer_layer_cls={transformer_layer_cls}
    )
    
    # Alternative: wrap layers with > min_num_params params
    # auto_wrap_policy = functools.partial(
    #     size_based_auto_wrap_policy,
    #     min_num_params=int(min_num_params)
    # )
    
    strategy_map = {
        "FULL_SHARD": ShardingStrategy.FULL_SHARD,
        "SHARD_GRAD_OP": ShardingStrategy.SHARD_GRAD_OP,
        "NO_SHARD": ShardingStrategy.NO_SHARD,
    }
    
    fsdp_model = FSDP(
        model,
        auto_wrap_policy=auto_wrap_policy,
        sharding_strategy=strategy_map[sharding_strategy],
        mixed_precision=mp_policy,
        cpu_offload=CPUOffload(offload_params=cpu_offload),
        backward_prefetch=BackwardPrefetch.BACKWARD_PRE,  # Overlap comms
        device_id=torch.cuda.current_device(),
        limit_all_gathers=True,     # Reduces peak memory
    )
    
    return fsdp_model


def fsdp_training_step(model: FSDP, batch: dict, optimizer, scaler=None):
    """
    FSDP training step with gradient accumulation.
    """
    optimizer.zero_grad()
    
    with torch.cuda.amp.autocast(dtype=torch.bfloat16):
        outputs = model(**batch)
        loss = outputs.loss
    
    if scaler:
        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        # Gradient clipping with FSDP requires special handling
        model.clip_grad_norm_(max_norm=1.0)
        scaler.step(optimizer)
        scaler.update()
    else:
        loss.backward()
        model.clip_grad_norm_(max_norm=1.0)
        optimizer.step()
    
    return loss.item()


def save_fsdp_checkpoint(model: FSDP, optimizer,
                          save_dir: str, rank: int):
    """
    Save FSDP model checkpoint.
    
    Two strategies:
    1. FULL_STATE_DICT: Gather all shards on rank 0, save single file
       → Simpler but requires enough RAM on rank 0
    
    2. LOCAL_STATE_DICT: Each rank saves its own shard
       → Distributed saving, can resume with same # GPUs
    """
    os.makedirs(save_dir, exist_ok=True)
    
    with FSDP.state_dict_type(model, StateDictType.FULL_STATE_DICT):
        state_dict = model.state_dict()
        
        if rank == 0:
            torch.save(state_dict, f"{save_dir}/model.pt")
            print(f"Saved checkpoint to {save_dir}/")
    
    dist.barrier()  # All ranks wait


class FSDPMemoryAnalyzer:
    """Analyze and predict FSDP memory requirements."""
    
    @staticmethod
    def analyze(model_params_b: float,
                num_gpus: int,
                batch_size: int,
                seq_len: int,
                dtype_bytes: int = 2,
                optimizer: str = "adamw") -> dict:
        """
        Estimate memory requirements per GPU with FSDP.
        
        Without FSDP (naive DDP):
          Each GPU: params + grads + optimizer + activations
        
        With FSDP (ZeRO-3):
          Each GPU: params/N + grads/N + optimizer/N + activations
        """
        params = model_params_b * 1e9
        
        # Bytes per parameter
        param_bytes = params * dtype_bytes
        grad_bytes = params * dtype_bytes
        
        if optimizer == "adamw":
            opt_bytes = params * 4 * 2  # FP32: m and v states
        elif optimizer == "adafactor":
            opt_bytes = params * 4      # Factor decomposition
        
        total_without_fsdp = param_bytes + grad_bytes + opt_bytes
        total_with_fsdp = total_without_fsdp / num_gpus
        
        # Activation memory (per GPU, based on batch & seq)
        # Approximately: 12 × num_layers × hidden_size × seq_len × batch_size × dtype
        # For a 7B model: ~12 × 32 × 4096 × 2048 × 1 × 2 ≈ 12GB
        activation_gb = (12 * 32 * 4096 * seq_len * batch_size * dtype_bytes) / 1e9
        
        result = {
            "model_params_b": model_params_b,
            "num_gpus": num_gpus,
            "without_fsdp_gb_per_gpu": total_without_fsdp / 1e9,
            "with_fsdp_gb_per_gpu": total_with_fsdp / 1e9,
            "activations_gb_per_gpu": activation_gb,
            "total_fsdp_gb_per_gpu": total_with_fsdp / 1e9 + activation_gb,
            "memory_reduction": num_gpus,
        }
        
        print(f"\n=== FSDP Memory Analysis: {model_params_b}B params, {num_gpus} GPUs ===")
        print(f"Without FSDP (per GPU): {result['without_fsdp_gb_per_gpu']:.1f} GB")
        print(f"With FSDP (sharded):    {result['with_fsdp_gb_per_gpu']:.1f} GB")
        print(f"Activations:            {activation_gb:.1f} GB")
        print(f"Total (FSDP + activ):   {result['total_fsdp_gb_per_gpu']:.1f} GB")
        print(f"{'✓ Fits on A100 80GB' if result['total_fsdp_gb_per_gpu'] < 75 else '✗ OOM — need more GPUs or reduce batch'}")
        
        return result


# 3D Parallelism (TP + PP + DP) — used for 100B+ models
class ParallelismPlanner:
    """
    Recommend parallelism strategy for a given model+hardware config.
    """
    
    @staticmethod
    def recommend(model_params_b: float, 
                  num_gpus: int,
                  gpu_vram_gb: int = 80,
                  interconnect: str = "nvlink") -> dict:
        """
        3D parallelism recommendation.
        
        Rule of thumb:
        - TP within a node (NVLink: high bandwidth, ~600GB/s)
        - PP across nodes (InfiniBand: lower bandwidth, ~200GB/s)
        - DP at outermost level (gradient sync)
        
        Communication requirements:
        - TP: Very high bandwidth (every layer has AllReduce)
        - PP: Low bandwidth (only layer boundary tensors sent)
        - DP: Moderate (only gradients synced)
        """
        gpus_per_node = 8  # Typical
        total_nodes = num_gpus // gpus_per_node
        
        model_gb = model_params_b * 1e9 * 2 / 1e9  # FP16
        
        # TP: Number of GPUs to split a single model across (within node)
        tp_degree = 1
        if model_gb > gpu_vram_gb:
            tp_degree = min(gpus_per_node, 2 ** int(
                torch.tensor(model_gb / gpu_vram_gb).log2().ceil().item()
            ))
        
        # PP: Pipeline stages (across nodes)
        pp_degree = max(1, total_nodes // max(1, tp_degree // gpus_per_node))
        
        # DP: Remaining GPUs for data parallelism
        dp_degree = num_gpus // (tp_degree * pp_degree)
        
        print(f"\n=== 3D Parallelism Recommendation ===")
        print(f"Model: {model_params_b}B params ({model_gb:.0f}GB in FP16)")
        print(f"Hardware: {num_gpus} GPUs ({total_nodes} nodes × {gpus_per_node} GPUs)")
        print(f"")
        print(f"Tensor Parallel (TP):   {tp_degree}   (within node)")
        print(f"Pipeline Parallel (PP): {pp_degree}  (across nodes)")
        print(f"Data Parallel (DP):     {dp_degree}")
        print(f"Total GPUs:             {tp_degree * pp_degree * dp_degree}")
        
        return {"tp": tp_degree, "pp": pp_degree, "dp": dp_degree}
```

---

## 2. Production Inference Serving — vLLM Deep Dive

### What Makes vLLM Fast

```
vLLM's three key innovations:
1. PagedAttention: Block-based KV cache → near-zero memory waste
2. Continuous Batching: Insert new requests mid-generation
3. Efficient CUDA kernels: Custom attention, sampling, scheduling

Throughput comparison on LLaMA-7B:
  Naive HuggingFace: ~200 tokens/sec
  DeepSpeed-Inference: ~500 tokens/sec
  vLLM:              ~2500 tokens/sec ← 12× faster!
```

```python
import subprocess
import json
import httpx
import asyncio
from typing import AsyncIterator


class VLLMClient:
    """
    Production client for vLLM inference server.
    
    Start vLLM server:
      python -m vllm.entrypoints.openai.api_server \
        --model meta-llama/Llama-2-7b-chat-hf \
        --tensor-parallel-size 2 \
        --gpu-memory-utilization 0.95 \
        --max-num-batched-tokens 8192 \
        --max-num-seqs 256 \
        --enforce-eager  # Disable CUDA graphs for debugging
    """
    
    def __init__(self, base_url: str = "http://localhost:8000",
                 model: str = "meta-llama/Llama-2-7b-chat-hf"):
        self.base_url = base_url
        self.model = model
        self.client = httpx.AsyncClient(timeout=120.0)
    
    async def generate(self, prompt: str,
                       max_tokens: int = 512,
                       temperature: float = 0.7,
                       top_p: float = 0.95,
                       stop: list = None,
                       stream: bool = False) -> str:
        """
        Generate text using vLLM OpenAI-compatible API.
        """
        payload = {
            "model": self.model,
            "prompt": prompt,
            "max_tokens": max_tokens,
            "temperature": temperature,
            "top_p": top_p,
            "stop": stop or [],
            "stream": stream
        }
        
        if not stream:
            response = await self.client.post(
                f"{self.base_url}/v1/completions",
                json=payload
            )
            data = response.json()
            return data["choices"][0]["text"]
        else:
            return self._stream_generate(payload)
    
    async def _stream_generate(self, payload: dict) -> AsyncIterator[str]:
        """Stream tokens as they are generated."""
        async with self.client.stream(
            "POST", 
            f"{self.base_url}/v1/completions",
            json=payload
        ) as response:
            async for line in response.aiter_lines():
                if line.startswith("data: "):
                    data_str = line[6:]
                    if data_str == "[DONE]":
                        break
                    data = json.loads(data_str)
                    token = data["choices"][0].get("text", "")
                    if token:
                        yield token
    
    async def batch_generate(self, prompts: list,
                              max_tokens: int = 512,
                              **kwargs) -> list:
        """
        Process multiple prompts concurrently.
        vLLM automatically batches these efficiently via continuous batching.
        """
        tasks = [
            self.generate(p, max_tokens=max_tokens, **kwargs)
            for p in prompts
        ]
        return await asyncio.gather(*tasks)
    
    async def get_server_stats(self) -> dict:
        """Get vLLM server performance metrics."""
        response = await self.client.get(f"{self.base_url}/metrics")
        # Returns Prometheus-format metrics
        return {"raw_metrics": response.text}


class VLLMServerConfig:
    """
    vLLM server configuration generator.
    Produces launch command with optimal settings.
    """
    
    @staticmethod
    def generate_launch_command(
        model: str,
        num_gpus: int = 1,
        max_model_len: int = 4096,
        gpu_memory_utilization: float = 0.90,
        max_num_seqs: int = 256,
        quantization: str = None,    # "awq", "gptq", "squeezellm"
        dtype: str = "auto",         # "auto", "float16", "bfloat16"
        enable_prefix_caching: bool = True,
        chat_template: str = None,
        port: int = 8000
    ) -> str:
        """
        Generate optimized vLLM server launch command.
        
        Key parameters explained:
        
        --tensor-parallel-size: How many GPUs to split model across
          Rule: Set to smallest power of 2 that fits model in memory
        
        --gpu-memory-utilization: Fraction of GPU VRAM for KV cache
          0.90 is safe; 0.95 for max throughput; lower if OOM errors
        
        --max-num-batched-tokens: Max tokens in one forward pass
          Increase for higher throughput; decrease if OOM
        
        --max-num-seqs: Max concurrent requests
          Higher = better throughput but more memory
        
        --enable-prefix-caching: Cache KV for common prefixes
          Essential if many requests share system prompts!
        """
        cmd_parts = [
            "python -m vllm.entrypoints.openai.api_server",
            f"--model {model}",
            f"--tensor-parallel-size {num_gpus}",
            f"--max-model-len {max_model_len}",
            f"--gpu-memory-utilization {gpu_memory_utilization}",
            f"--max-num-seqs {max_num_seqs}",
            f"--max-num-batched-tokens {max_num_seqs * max_model_len // 4}",
            f"--dtype {dtype}",
            f"--port {port}",
        ]
        
        if quantization:
            cmd_parts.append(f"--quantization {quantization}")
        
        if enable_prefix_caching:
            cmd_parts.append("--enable-prefix-caching")
        
        if chat_template:
            cmd_parts.append(f"--chat-template {chat_template}")
        
        return " \\\n  ".join(cmd_parts)
    
    @staticmethod
    def estimate_throughput(model_params_b: float, 
                             num_gpus: int,
                             avg_output_tokens: int = 256) -> dict:
        """Rough throughput estimation for capacity planning."""
        # Empirical estimates (vary significantly by model architecture)
        # Base: ~20 tokens/sec per A100 for 7B model
        base_tokens_per_sec = 20 * (7 / model_params_b) * num_gpus
        
        # Continuous batching multiplier (2-5×)
        batched_tokens_per_sec = base_tokens_per_sec * 3
        
        requests_per_sec = batched_tokens_per_sec / avg_output_tokens
        
        return {
            "single_request_tokens_per_sec": base_tokens_per_sec,
            "batch_throughput_tokens_per_sec": batched_tokens_per_sec,
            "requests_per_sec": requests_per_sec,
            "concurrent_users_at_5s_p99": int(requests_per_sec * 5)
        }
```

---

## 3. TensorRT-LLM — NVIDIA's Production Stack

```python
class TensorRTLLMConfig:
    """
    TensorRT-LLM configuration and deployment guide.
    
    TRT-LLM vs vLLM:
    ┌─────────────────┬──────────────────┬──────────────────┐
    │                 │ vLLM             │ TRT-LLM          │
    ├─────────────────┼──────────────────┼──────────────────┤
    │ Setup           │ Easy (pip)       │ Complex (build)  │
    │ Latency         │ Good             │ Best (~30% faster│
    │ Throughput      │ Excellent        │ Excellent        │
    │ Quantization    │ AWQ, GPTQ        │ INT8, INT4, FP8  │
    │ Flexibility     │ High             │ Lower            │
    │ GPU support     │ Any CUDA         │ NVIDIA only      │
    │ Custom models   │ Easy             │ Needs kernel work│
    └─────────────────┴──────────────────┴──────────────────┘
    
    When to choose TRT-LLM:
    - Latency is paramount (customer-facing, <100ms SLA)
    - NVIDIA infrastructure locked-in
    - High-volume production (amortizes engineering cost)
    - FP8 precision needed (H100 only)
    
    When to choose vLLM:
    - Rapid iteration / experimentation
    - Mixed model types
    - Cost-sensitive (CPU or AMD GPU)
    - Multi-cloud deployment
    """
    
    QUANTIZATION_COMPARISON = {
        "FP16":  {"size_reduction": "1×",  "quality": "100%", "speed": "1×"},
        "BF16":  {"size_reduction": "1×",  "quality": "~100%","speed": "1.1×"},
        "INT8":  {"size_reduction": "2×",  "quality": "~99%", "speed": "1.5-2×"},
        "FP8":   {"size_reduction": "2×",  "quality": "~99%", "speed": "2-3×"},  # H100
        "INT4":  {"size_reduction": "4×",  "quality": "~97%", "speed": "3-4×"},
        "INT4+": {"size_reduction": "4×",  "quality": "~98%", "speed": "3-4×"},  # AWQ/GPTQ
        "INT2":  {"size_reduction": "8×",  "quality": "~90%", "speed": "4-6×"},
    }
    
    @staticmethod
    def build_engine_command(model_dir: str,
                              engine_dir: str,
                              tp_size: int = 1,
                              pp_size: int = 1,
                              dtype: str = "float16",
                              quantization: str = None,
                              max_batch_size: int = 64,
                              max_input_len: int = 1024,
                              max_output_len: int = 512) -> str:
        """Generate TRT-LLM engine build command."""
        cmd = f"""python examples/llama/build.py \\
  --model_dir {model_dir} \\
  --output_dir {engine_dir} \\
  --dtype {dtype} \\
  --tp_size {tp_size} \\
  --pp_size {pp_size} \\
  --max_batch_size {max_batch_size} \\
  --max_input_len {max_input_len} \\
  --max_output_len {max_output_len} \\
  --use_gpt_attention_plugin {dtype} \\
  --use_gemm_plugin {dtype} \\
  --remove_input_padding \\
  --paged_kv_cache"""
        
        if quantization == "int8_sq":
            cmd += " \\\n  --use_smooth_quant"
        elif quantization == "int4_awq":
            cmd += " \\\n  --use_weight_only --weight_only_precision int4_awq"
        elif quantization == "fp8":
            cmd += " \\\n  --enable_fp8 --fp8_kv_cache"
        
        return cmd
```

---

## 4. Training Optimization Techniques

### Gradient Checkpointing

```python
import torch
import torch.nn as nn
from torch.utils.checkpoint import checkpoint


class GradientCheckpointedTransformer(nn.Module):
    """
    Gradient checkpointing trades compute for memory.
    
    Normal: Store ALL intermediate activations for backprop
    Checkpointing: Recompute activations during backward pass
    
    Memory: O(sqrt(N)) instead of O(N) layers
    Speed: ~30% slower (each layer computed twice)
    When to use: OOM errors during training; larger batch sizes needed
    """
    
    def __init__(self, layers: nn.ModuleList, 
                 checkpoint_every_n: int = 1):
        super().__init__()
        self.layers = layers
        self.checkpoint_every = checkpoint_every_n
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        for i, layer in enumerate(self.layers):
            if i % self.checkpoint_every == 0 and self.training:
                # Recompute this layer during backward
                x = checkpoint(layer, x, use_reentrant=False)
            else:
                x = layer(x)
        return x


def estimate_activation_memory(num_layers: int, 
                                seq_len: int,
                                batch_size: int,
                                hidden_size: int,
                                with_checkpointing: bool = False,
                                checkpoint_every: int = 1) -> float:
    """
    Estimate activation memory in GB.
    
    Per-layer activations (rough estimate):
    ~12 × hidden_size × seq_len × batch_size bytes
    """
    bytes_per_layer = 12 * hidden_size * seq_len * batch_size * 2  # BF16
    
    if with_checkpointing:
        # Only store activations at checkpoint boundaries
        stored_layers = num_layers // checkpoint_every
        total_bytes = stored_layers * bytes_per_layer
        # Plus recompute cost during backward
    else:
        total_bytes = num_layers * bytes_per_layer
    
    gb = total_bytes / 1e9
    return gb
```

### Flash Attention + Gradient Checkpointing Combined

```python
def create_optimized_training_config() -> dict:
    """
    Recommended training configuration for large models.
    Combines multiple techniques for maximum memory efficiency.
    """
    return {
        # Memory optimizations (in order of impact)
        "gradient_checkpointing": True,     # ~30% overhead, saves O(N) activations
        "flash_attention": True,             # IO-efficient, saves O(n²) attention matrix
        "fsdp_sharding": "FULL_SHARD",      # Shard all weights across GPUs
        "mixed_precision": "bf16",           # 2× memory reduction vs FP32
        "cpu_offload_optimizer": False,      # Offload optimizer to CPU if still OOM
        
        # Throughput optimizations
        "gradient_accumulation_steps": 4,   # Simulate larger batch without memory
        "dataloader_num_workers": 4,
        "pin_memory": True,
        "torch_compile": True,               # PyTorch 2.0 compilation (1.5-2× speedup)
        
        # Numerical stability
        "max_grad_norm": 1.0,
        "weight_decay": 0.1,
        "adam_epsilon": 1e-8,
        
        # Learning rate schedule
        "warmup_ratio": 0.03,
        "lr_scheduler": "cosine_with_restarts",
        
        # Batch size strategy
        "per_device_batch_size": 2,        # Start small, increase if memory allows
        "target_batch_size": 512,          # Target effective batch size
        # effective_batch = per_device × num_gpus × grad_accum
    }
```

---

## 5. Monitoring at Scale

```python
import time
from prometheus_client import Counter, Histogram, Gauge, start_http_server
from contextlib import contextmanager


class LLMMetricsCollector:
    """
    Production metrics for LLM serving.
    Exposes Prometheus metrics for Grafana dashboards.
    """
    
    def __init__(self, port: int = 9090):
        # Request metrics
        self.requests_total = Counter(
            'llm_requests_total', 
            'Total inference requests',
            ['model', 'status']
        )
        
        # Latency metrics (TTFT and TPOT are LLM-specific)
        self.ttft_seconds = Histogram(
            'llm_time_to_first_token_seconds',
            'Time to First Token (TTFT) — critical for UX',
            ['model'],
            buckets=[0.1, 0.25, 0.5, 1.0, 2.0, 5.0, 10.0]
        )
        self.tpot_seconds = Histogram(
            'llm_time_per_output_token_seconds',
            'Time Per Output Token (TPOT) — streaming speed',
            ['model'],
            buckets=[0.01, 0.025, 0.05, 0.1, 0.25, 0.5]
        )
        self.total_latency = Histogram(
            'llm_total_latency_seconds',
            'Total request latency',
            ['model'],
            buckets=[0.5, 1.0, 2.0, 5.0, 10.0, 30.0, 60.0]
        )
        
        # Throughput
        self.tokens_generated = Counter(
            'llm_tokens_generated_total',
            'Total output tokens generated',
            ['model']
        )
        self.tokens_per_second = Gauge(
            'llm_tokens_per_second',
            'Rolling throughput in tokens/second',
            ['model']
        )
        
        # Resource utilization
        self.gpu_utilization = Gauge(
            'llm_gpu_utilization_percent',
            'GPU compute utilization',
            ['gpu_id']
        )
        self.kv_cache_utilization = Gauge(
            'llm_kv_cache_utilization_percent',
            'KV cache block utilization',
            ['model']
        )
        self.queue_depth = Gauge(
            'llm_request_queue_depth',
            'Number of requests waiting for GPU',
            ['model']
        )
        
        start_http_server(port)
        print(f"Metrics server started on port {port}")
    
    @contextmanager
    def track_request(self, model: str):
        """Context manager to track a complete inference request."""
        start_time = time.perf_counter()
        first_token_time = None
        output_tokens = 0
        status = "success"
        
        class Tracker:
            def record_first_token(self_inner):
                nonlocal first_token_time
                first_token_time = time.perf_counter() - start_time
            
            def record_token(self_inner):
                nonlocal output_tokens
                output_tokens += 1
        
        tracker = Tracker()
        
        try:
            yield tracker
        except Exception:
            status = "error"
            raise
        finally:
            total_time = time.perf_counter() - start_time
            
            self.requests_total.labels(model=model, status=status).inc()
            self.total_latency.labels(model=model).observe(total_time)
            self.tokens_generated.labels(model=model).inc(output_tokens)
            
            if first_token_time:
                self.ttft_seconds.labels(model=model).observe(first_token_time)
            
            if output_tokens > 1 and first_token_time:
                # TPOT = time for tokens AFTER the first one
                remaining_time = total_time - first_token_time
                tpot = remaining_time / max(output_tokens - 1, 1)
                self.tpot_seconds.labels(model=model).observe(tpot)
    
    def update_system_metrics(self, gpu_utils: list,
                               kv_cache_util: float,
                               queue_depth: int,
                               model: str):
        """Update system-level metrics."""
        for gpu_id, util in enumerate(gpu_utils):
            self.gpu_utilization.labels(gpu_id=str(gpu_id)).set(util)
        
        self.kv_cache_utilization.labels(model=model).set(kv_cache_util * 100)
        self.queue_depth.labels(model=model).set(queue_depth)


class LLMSLAMonitor:
    """
    SLA (Service Level Agreement) monitoring.
    
    Typical LLM SLAs:
    - TTFT p99 < 2s      (user waits this long before seeing anything)
    - TPOT p50 < 50ms    (streaming feels smooth at ~20 tokens/sec)
    - Availability > 99.9%
    - Error rate < 0.1%
    """
    
    SLA_TARGETS = {
        "ttft_p99_seconds": 2.0,
        "tpot_p50_ms": 50.0,
        "availability_percent": 99.9,
        "error_rate_percent": 0.1,
        "max_queue_depth": 100,
    }
    
    def evaluate_sla(self, metrics: dict) -> dict:
        """Evaluate current metrics against SLA targets."""
        violations = []
        
        checks = [
            ("ttft_p99_seconds", metrics.get("ttft_p99", 0), 
             self.SLA_TARGETS["ttft_p99_seconds"], "<="),
            ("error_rate_percent", metrics.get("error_rate", 0),
             self.SLA_TARGETS["error_rate_percent"], "<="),
        ]
        
        for name, actual, target, op in checks:
            in_sla = actual <= target if op == "<=" else actual >= target
            if not in_sla:
                violations.append({
                    "metric": name,
                    "actual": actual,
                    "target": target,
                    "severity": "critical" if abs(actual - target) / target > 0.5 else "warning"
                })
        
        return {
            "sla_compliant": len(violations) == 0,
            "violations": violations,
            "timestamp": time.time()
        }
```

---

## Quick Revision Summary

| Topic | Key Concept | Memory Formula | Interview Answer |
|-------|------------|----------------|-----------------|
| **Data Parallelism** | Replicate model, split data | Full model × N GPUs | Doesn't help with model size |
| **Tensor Parallelism** | Split weight matrices | Model / N + comms | High NVLink BW needed |
| **Pipeline Parallelism** | Split layers across GPUs | Model + bubble overhead | Bubble fraction = (p-1)/(m+p-1) |
| **FSDP (ZeRO-3)** | Shard everything | Total / N GPUs | Best for training large models |
| **vLLM** | PagedAttn + continuous batching | Paged KV blocks | 5-10× throughput over naive HF |
| **TRT-LLM** | CUDA-optimized engines | FP8 on H100 | Lowest latency, complex setup |
| **Gradient Checkpointing** | Recompute activations | O(√N) instead O(N) | 30% slower, saves all activation memory |
| **TTFT** | Time to First Token | First forward pass | Critical UX metric (not total latency) |
| **TPOT** | Time Per Output Token | Decode step latency | Streaming smoothness |

### Architect Flashpoints
1. **When TP vs PP?** — TP for within-node (fast NVLink); PP for cross-node (slower InfiniBand); TP has lower batch latency, PP has lower per-token bandwidth requirement
2. **FSDP vs DeepSpeed ZeRO?** — FSDP is PyTorch-native (easier integration); DeepSpeed has more advanced features (ZeRO-Infinity with NVMe offload); both implement ZeRO-3
3. **Why continuous batching is critical?** — Static batching: short sequence finishes → GPU idle for full max_len; continuous: immediately insert new request → 5-10× throughput improvement
4. **PagedAttention memory waste claim?** — Without paging: allocate max_seq_len × layers × heads × dim upfront → 60-90% waste; paged allocates 16-token blocks on demand → <4% waste
5. **TTFT vs TPOT for product decisions?** — Chatbot: minimize TTFT (first impression matters); long generation: minimize TPOT (total generation time); both: balance based on use case
6. **What's the FP8 advantage on H100?** — H100 has dedicated FP8 tensor cores (1979 TFLOPS) vs BF16 (989 TFLOPS) — 2× compute throughput with same quality as INT8

---

*Next: [Module 15 — Architect Interview Playbook](./15_architect_interview_playbook.md)*
