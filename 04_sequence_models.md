# Module 04 — Sequence Models: RNN, LSTM, GRU

> **Prerequisites:** Module 03 (Word Embeddings)  
> **Leads to:** Attention Mechanisms (Module 05)  
> **Interview Weight:** ⭐⭐⭐⭐⭐ (Foundational — understand before transformers)

---

## Why Sequential Models?

Text is inherently sequential — word order matters. Feed-forward networks and BoW/TF-IDF ignore this. Sequence models process text **one token at a time**, maintaining a **hidden state** that acts as memory.

```
"I love NLP"  vs  "NLP loves I"   ← Same words, different meaning
"not good"    vs  "good"           ← Order changes semantics
"The cat sat on the mat"           ← Dependencies span positions
```

---

## 1. Recurrent Neural Network (RNN)

### Conceptual Understanding

An RNN processes a sequence by passing a **hidden state** from one step to the next. At each timestep, it takes the current input and previous hidden state, producing a new hidden state.

```
x₁ → [RNN] → h₁
       ↑          ↓
      h₀      output₁

x₂ → [RNN] → h₂
       ↑          ↓
      h₁      output₂

The same set of weights W is used at EVERY timestep (weight sharing)
```

### Mathematical Foundation

```
hₜ = tanh(Wₕₕ · hₜ₋₁ + Wₓₕ · xₜ + bₕ)
yₜ = Wₕᵧ · hₜ + bᵧ

Where:
- hₜ ∈ ℝᴴ     : hidden state at time t
- xₜ ∈ ℝᴰ     : input at time t (e.g., word embedding)
- Wₕₕ ∈ ℝᴴˣᴴ  : hidden-to-hidden weights (recurrent weights)
- Wₓₕ ∈ ℝᴴˣᴰ  : input-to-hidden weights
- Wₕᵧ ∈ ℝᵒˣᴴ  : hidden-to-output weights
- tanh          : non-linearity, squashes to [-1, 1]
```

**Backpropagation Through Time (BPTT):**
```
∂L/∂Wₕₕ = Σₜ ∂Lₜ/∂Wₕₕ = Σₜ (∂Lₜ/∂yₜ · ∂yₜ/∂hₜ · Πₖ₌₁ᵗ ∂hₖ/∂hₖ₋₁ · ∂h₁/∂Wₕₕ)
```

The product `Πₖ ∂hₖ/∂hₖ₋₁` = product of Jacobians, which leads to the **vanishing/exploding gradient problem**.

### Vanishing Gradient Problem — Visual Intuition

```
Gradient flow from t=10 back to t=1:

t=10 → t=9: gradient × W
t=9  → t=8: gradient × W × W  
t=8  → t=7: gradient × W × W × W
...
t=2  → t=1: gradient × W^(10-1) = gradient × W⁹

If max eigenvalue of W < 1: gradient → 0 (vanishing)
If max eigenvalue of W > 1: gradient → ∞ (exploding)
```

The signal from early tokens is effectively **lost** after 10-20 steps for vanilla RNNs.

### Implementation

```python
import torch
import torch.nn as nn
import numpy as np
from typing import Tuple, Optional


class VanillaRNN(nn.Module):
    """
    Vanilla RNN from scratch to illustrate the mechanics.
    In practice, use nn.RNN or nn.LSTM.
    """
    
    def __init__(self, input_size: int, hidden_size: int, 
                 output_size: int):
        super().__init__()
        self.hidden_size = hidden_size
        
        # Parameters
        self.W_xh = nn.Linear(input_size, hidden_size, bias=False)
        self.W_hh = nn.Linear(hidden_size, hidden_size, bias=True)
        self.W_hy = nn.Linear(hidden_size, output_size, bias=True)
    
    def forward(self, x: torch.Tensor, 
                h0: Optional[torch.Tensor] = None) -> Tuple:
        """
        Args:
            x:  (seq_len, batch_size, input_size)
            h0: (1, batch_size, hidden_size) — initial hidden state
        
        Returns:
            outputs: (seq_len, batch_size, output_size)
            h_n:     (1, batch_size, hidden_size) — last hidden state
        """
        seq_len, batch_size, _ = x.shape
        
        if h0 is None:
            h0 = torch.zeros(1, batch_size, self.hidden_size, 
                             device=x.device)
        
        h = h0.squeeze(0)  # (batch_size, hidden_size)
        outputs = []
        
        for t in range(seq_len):
            xₜ = x[t]  # (batch_size, input_size)
            h = torch.tanh(self.W_xh(xₜ) + self.W_hh(h))
            y = self.W_hy(h)
            outputs.append(y)
        
        outputs = torch.stack(outputs, dim=0)
        return outputs, h.unsqueeze(0)


# ── Practical: PyTorch nn.RNN ──────────────────────────────
class RNNTextClassifier(nn.Module):
    """
    RNN-based text classifier using PyTorch's optimized RNN.
    """
    
    def __init__(self, vocab_size: int, 
                 embedding_dim: int = 100,
                 hidden_size: int = 128,
                 num_layers: int = 2,
                 num_classes: int = 2,
                 dropout: float = 0.3,
                 bidirectional: bool = False):
        super().__init__()
        
        self.embedding = nn.Embedding(vocab_size, embedding_dim, 
                                       padding_idx=0)
        self.rnn = nn.RNN(
            input_size=embedding_dim,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,    # input shape: (batch, seq, features)
            dropout=dropout if num_layers > 1 else 0,
            bidirectional=bidirectional
        )
        
        # Bidirectional doubles the output size
        fc_input_size = hidden_size * (2 if bidirectional else 1)
        self.dropout = nn.Dropout(dropout)
        self.fc = nn.Linear(fc_input_size, num_classes)
    
    def forward(self, x: torch.Tensor, 
                lengths: Optional[torch.Tensor] = None) -> torch.Tensor:
        """
        Args:
            x:       (batch_size, seq_len) — token indices
            lengths: (batch_size,) — actual sequence lengths (for padding)
        """
        # (batch_size, seq_len, embedding_dim)
        embedded = self.dropout(self.embedding(x))
        
        if lengths is not None:
            # Pack padded sequences for efficiency
            packed = nn.utils.rnn.pack_padded_sequence(
                embedded, lengths.cpu(), batch_first=True, 
                enforce_sorted=False
            )
            output, hidden = self.rnn(packed)
            output, _ = nn.utils.rnn.pad_packed_sequence(
                output, batch_first=True
            )
        else:
            output, hidden = self.rnn(embedded)
        
        # Use last hidden state for classification
        # hidden: (num_layers * num_directions, batch, hidden_size)
        last_hidden = hidden[-1]  # Last layer's hidden state
        
        out = self.dropout(last_hidden)
        return self.fc(out)
```

---

## 2. LSTM (Long Short-Term Memory)

### Conceptual Understanding

LSTM (Hochreiter & Schmidhuber, 1997) solves the vanishing gradient problem by introducing a **cell state** — a "conveyor belt" of information that flows through the sequence with minimal modification. Three **gates** control what information is added, removed, or used:

```
┌─────────────────────────────────────────────────────────┐
│                      LSTM CELL                           │
│                                                          │
│  ┌─────┐    ┌─────┐    ┌─────┐    ┌─────┐             │
│  │Forget│    │Input│    │Cell │    │Output│             │
│  │ Gate │    │ Gate│    │Gate │    │ Gate │             │
│  │  fₜ  │    │  iₜ │    │  ĉₜ │    │  oₜ  │             │
│  └──┬──┘    └──┬──┘    └──┬──┘    └──┬──┘             │
│     │          │           │           │                 │
│  cₜ = fₜ ⊙ cₜ₋₁  +  iₜ ⊙ ĉₜ              ← Cell state │
│  hₜ = oₜ ⊙ tanh(cₜ)                        ← Hidden    │
└─────────────────────────────────────────────────────────┘
```

### Mathematical Foundation

```
fₜ = σ(Wf · [hₜ₋₁, xₜ] + bf)          ← Forget gate (what to erase)
iₜ = σ(Wi · [hₜ₋₁, xₜ] + bi)          ← Input gate (what to add)
ĉₜ = tanh(Wc · [hₜ₋₁, xₜ] + bc)      ← Candidate cell values
cₜ = fₜ ⊙ cₜ₋₁ + iₜ ⊙ ĉₜ             ← Cell state update
oₜ = σ(Wo · [hₜ₋₁, xₜ] + bo)          ← Output gate (what to output)
hₜ = oₜ ⊙ tanh(cₜ)                     ← Hidden state (output)

Where:
- σ = sigmoid (squashes to [0,1], acts as a soft "open/close" switch)
- tanh = squashes to [-1, 1]
- ⊙ = element-wise multiplication (Hadamard product)
```

**Why does LSTM solve vanishing gradients?**
```
Gradient flow through cell state:
∂cₜ/∂cₜ₋₁ = fₜ   (the forget gate!)

If fₜ ≈ 1: gradient flows through almost unchanged
If fₜ ≈ 0: gradient is blocked (intentional forgetting)

Compare to RNN: ∂hₜ/∂hₜ₋₁ = Wₕₕ · diag(1 - hₜ²)
This products of derivatives shrinks exponentially.
```

### Gate Intuition

| Gate | Function | Analogy |
|------|----------|---------|
| **Forget** (fₜ) | σ — soft erase old memory | "Should I remember my ex?" |
| **Input** (iₜ) | σ — how much to write | "How important is this new info?" |
| **Candidate** (ĉₜ) | tanh — what to write | "What is the new information?" |
| **Output** (oₜ) | σ — what to expose | "What do I want to say next?" |

### Implementation

```python
class LSTMCell(nn.Module):
    """
    LSTM cell from scratch — educational implementation.
    In production, use nn.LSTM which uses optimized CUDA kernels.
    """
    
    def __init__(self, input_size: int, hidden_size: int):
        super().__init__()
        self.hidden_size = hidden_size
        
        # All four gates computed in one matrix multiply (efficient)
        # Output has 4 * hidden_size units (one per gate)
        self.gates = nn.Linear(input_size + hidden_size, 
                               4 * hidden_size)
    
    def forward(self, x: torch.Tensor, 
                state: Tuple[torch.Tensor, torch.Tensor]) -> Tuple:
        """
        Args:
            x:     (batch_size, input_size)
            state: ((batch_size, hidden_size), (batch_size, hidden_size))
                    = (h_prev, c_prev)
        Returns:
            (h_new, c_new)
        """
        h_prev, c_prev = state
        
        # Concatenate input and previous hidden
        combined = torch.cat([x, h_prev], dim=1)  # (B, input+hidden)
        
        # Compute all gates at once
        all_gates = self.gates(combined)  # (B, 4*hidden)
        
        # Split into 4 gates
        f, i, g, o = all_gates.chunk(4, dim=1)
        
        # Apply activations
        f = torch.sigmoid(f)    # forget gate
        i = torch.sigmoid(i)    # input gate
        g = torch.tanh(g)       # candidate values
        o = torch.sigmoid(o)    # output gate
        
        # Update cell state and hidden state
        c_new = f * c_prev + i * g
        h_new = o * torch.tanh(c_new)
        
        return h_new, c_new


class BiLSTMClassifier(nn.Module):
    """
    Bidirectional LSTM for sequence classification.
    
    Why Bidirectional?
    In "The bank by the river is beautiful", to understand "bank"
    we need BOTH preceding ("The") AND following ("river") context.
    Bidirectional LSTM reads sequence forward AND backward.
    
    Forward:   The → bank → by → the → river
    Backward:  river → the → by → bank → The
    
    Each position gets context from BOTH directions!
    """
    
    def __init__(self, vocab_size: int,
                 embedding_dim: int = 128,
                 hidden_size: int = 256,
                 num_layers: int = 2,
                 num_classes: int = 2,
                 dropout: float = 0.4,
                 pretrained_embeddings: Optional[torch.Tensor] = None):
        super().__init__()
        
        # Embedding layer (optionally pre-initialized with GloVe/W2V)
        self.embedding = nn.Embedding(vocab_size, embedding_dim, 
                                       padding_idx=0)
        if pretrained_embeddings is not None:
            self.embedding.weight.data.copy_(pretrained_embeddings)
            self.embedding.weight.requires_grad = True  # Fine-tune embeddings
        
        self.lstm = nn.LSTM(
            input_size=embedding_dim,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0,
            bidirectional=True  # KEY: process forward and backward
        )
        
        self.layer_norm = nn.LayerNorm(hidden_size * 2)
        self.dropout = nn.Dropout(dropout)
        
        # 2 directions × hidden_size
        self.fc = nn.Sequential(
            nn.Linear(hidden_size * 2, hidden_size),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_size, num_classes)
        )
    
    def forward(self, x: torch.Tensor, 
                lengths: Optional[torch.Tensor] = None) -> torch.Tensor:
        """
        Args:
            x: (batch_size, seq_len) token indices
            lengths: actual sequence lengths
        """
        # (batch, seq, embedding_dim)
        embedded = self.dropout(self.embedding(x))
        
        if lengths is not None:
            packed = nn.utils.rnn.pack_padded_sequence(
                embedded, lengths.cpu(), batch_first=True, 
                enforce_sorted=False
            )
            lstm_out, (hidden, cell) = self.lstm(packed)
            lstm_out, _ = nn.utils.rnn.pad_packed_sequence(
                lstm_out, batch_first=True
            )
        else:
            lstm_out, (hidden, cell) = self.lstm(embedded)
        
        # Strategy 1: Concatenate forward + backward final states
        # hidden: (num_layers * 2, batch, hidden_size)
        fwd_hidden = hidden[-2]   # Last layer, forward direction
        bwd_hidden = hidden[-1]   # Last layer, backward direction
        combined = torch.cat([fwd_hidden, bwd_hidden], dim=1)
        
        # Strategy 2: Mean pooling over sequence (often better)
        # mean_pool = lstm_out.mean(dim=1)
        
        combined = self.layer_norm(combined)
        return self.fc(self.dropout(combined))


# ── LSTM for Sequence Labeling (NER/POS) ───────────────────
class BiLSTMSequenceLabeler(nn.Module):
    """
    BiLSTM for token-level classification (NER, POS tagging).
    Each token gets a label.
    """
    
    def __init__(self, vocab_size: int,
                 embedding_dim: int = 128,
                 hidden_size: int = 256,
                 num_labels: int = 9,  # e.g., BIO NER tags
                 dropout: float = 0.3):
        super().__init__()
        
        self.embedding = nn.Embedding(vocab_size, embedding_dim, 
                                       padding_idx=0)
        self.lstm = nn.LSTM(embedding_dim, hidden_size, 
                            num_layers=2,
                            batch_first=True, 
                            bidirectional=True,
                            dropout=dropout)
        self.dropout = nn.Dropout(dropout)
        self.fc = nn.Linear(hidden_size * 2, num_labels)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: (batch, seq_len)
        Returns:
            logits: (batch, seq_len, num_labels)  ← label for each token!
        """
        embedded = self.dropout(self.embedding(x))
        lstm_out, _ = self.lstm(embedded)
        # lstm_out: (batch, seq_len, 2*hidden_size)
        return self.fc(self.dropout(lstm_out))
```

---

## 3. GRU (Gated Recurrent Unit)

### Conceptual Understanding

GRU (Cho et al., 2014) is a **simplified LSTM** that merges the cell state and hidden state into one, reducing parameters by ~25% while maintaining similar performance.

```
LSTM: 4 gates × (input + hidden) matrix operations
GRU:  2 gates × (input + hidden) matrix operations
```

### Mathematical Foundation

```
zₜ = σ(Wz · [hₜ₋₁, xₜ])          ← Update gate (like input+forget combined)
rₜ = σ(Wr · [hₜ₋₁, xₜ])          ← Reset gate (how much past to forget)
h̃ₜ = tanh(W · [rₜ ⊙ hₜ₋₁, xₜ]) ← Candidate hidden state
hₜ = (1 - zₜ) ⊙ hₜ₋₁ + zₜ ⊙ h̃ₜ  ← New hidden state

Key insight: (1 - zₜ) controls how much old state to keep,
            zₜ controls how much new candidate to blend in.
            This is one gate doing the job of forget+input gates.
```

### Gate Intuition

```
Update gate (zₜ ≈ 1): Completely replace old memory with new
Update gate (zₜ ≈ 0): Keep old memory, ignore current input
Reset gate  (rₜ ≈ 1): Use full previous hidden state  
Reset gate  (rₜ ≈ 0): Mostly ignore previous hidden state
```

### Implementation

```python
class GRUTextClassifier(nn.Module):
    """Production GRU classifier."""
    
    def __init__(self, vocab_size: int,
                 embedding_dim: int = 128,
                 hidden_size: int = 256,
                 num_layers: int = 2,
                 num_classes: int = 2,
                 dropout: float = 0.3,
                 bidirectional: bool = True):
        super().__init__()
        
        self.embedding = nn.Embedding(vocab_size, embedding_dim, 
                                       padding_idx=0)
        self.gru = nn.GRU(
            input_size=embedding_dim,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0,
            bidirectional=bidirectional
        )
        
        fc_size = hidden_size * (2 if bidirectional else 1)
        self.dropout = nn.Dropout(dropout)
        self.fc = nn.Linear(fc_size, num_classes)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        embedded = self.dropout(self.embedding(x))
        # gru_out: (batch, seq, 2*hidden) if bidirectional
        gru_out, hidden = self.gru(embedded)
        
        # Mean pooling (robust to varying sequence lengths)
        pooled = gru_out.mean(dim=1)
        return self.fc(self.dropout(pooled))
```

---

## 4. Seq2Seq Architecture

### Conceptual Understanding

Seq2Seq (Sutskever et al., 2014) consists of two components:
- **Encoder**: Reads input sequence, produces a fixed-length **context vector** (the "thought vector")
- **Decoder**: Generates output sequence token-by-token, conditioned on the context vector

```
Input:  "How are you?"
         │
         ▼
    ┌─────────┐
    │ Encoder │  → context vector c = h_T (last hidden state)
    │ (LSTM)  │
    └─────────┘
         │
         ▼ context vector c
    ┌─────────┐
    │ Decoder │  → "Comment allez-vous?"  (one token at a time)
    │ (LSTM)  │
    └─────────┘
```

**Critical limitation:** All input information must be compressed into a single fixed-size vector. For long sequences, this bottleneck causes information loss → motivation for **attention**.

### Implementation

```python
class Encoder(nn.Module):
    def __init__(self, input_vocab_size: int, 
                 embedding_dim: int,
                 hidden_size: int, 
                 num_layers: int = 2,
                 dropout: float = 0.3):
        super().__init__()
        self.embedding = nn.Embedding(input_vocab_size, embedding_dim, 
                                       padding_idx=0)
        self.rnn = nn.LSTM(embedding_dim, hidden_size, 
                            num_layers=num_layers,
                            batch_first=True, 
                            dropout=dropout if num_layers > 1 else 0)
        self.dropout = nn.Dropout(dropout)
    
    def forward(self, src: torch.Tensor) -> Tuple:
        """
        Returns:
            outputs: (batch, src_len, hidden) — all hidden states
            hidden:  final hidden state (used to initialize decoder)
            cell:    final cell state
        """
        embedded = self.dropout(self.embedding(src))
        outputs, (hidden, cell) = self.rnn(embedded)
        return outputs, hidden, cell


class Decoder(nn.Module):
    def __init__(self, output_vocab_size: int, 
                 embedding_dim: int,
                 hidden_size: int, 
                 num_layers: int = 2,
                 dropout: float = 0.3):
        super().__init__()
        self.embedding = nn.Embedding(output_vocab_size, embedding_dim, 
                                       padding_idx=0)
        self.rnn = nn.LSTM(embedding_dim, hidden_size, 
                            num_layers=num_layers,
                            batch_first=True, 
                            dropout=dropout if num_layers > 1 else 0)
        self.fc = nn.Linear(hidden_size, output_vocab_size)
        self.dropout = nn.Dropout(dropout)
    
    def forward(self, tgt: torch.Tensor, 
                hidden: torch.Tensor, 
                cell: torch.Tensor) -> Tuple:
        """
        tgt: (batch, 1) — one token at a time
        """
        embedded = self.dropout(self.embedding(tgt))
        output, (hidden, cell) = self.rnn(embedded, (hidden, cell))
        prediction = self.fc(output.squeeze(1))
        return prediction, hidden, cell


class Seq2Seq(nn.Module):
    """
    Encoder-Decoder Seq2Seq model.
    Used for: Machine Translation, Text Summarization, 
              Dialogue Systems, Code Generation
    """
    
    def __init__(self, encoder: Encoder, decoder: Decoder,
                 device: torch.device):
        super().__init__()
        self.encoder = encoder
        self.decoder = decoder
        self.device = device
    
    def forward(self, src: torch.Tensor, 
                tgt: torch.Tensor,
                teacher_forcing_ratio: float = 0.5) -> torch.Tensor:
        """
        Args:
            src: (batch, src_len) — source sequence
            tgt: (batch, tgt_len) — target sequence (with <SOS> prepended)
            teacher_forcing_ratio: probability of using true target 
                                   vs model prediction as next input
        
        Teacher forcing: During training, sometimes feed true previous 
                         token (faster convergence, less exposure bias).
                         During inference, always use model's own prediction.
        """
        batch_size, tgt_len = tgt.shape
        output_vocab_size = self.decoder.fc.out_features
        
        # Store decoder outputs
        outputs = torch.zeros(batch_size, tgt_len, output_vocab_size,
                             device=self.device)
        
        # Encode input
        enc_outputs, hidden, cell = self.encoder(src)
        
        # First decoder input: <SOS> token
        dec_input = tgt[:, 0:1]  # (batch, 1)
        
        for t in range(1, tgt_len):
            # Decode one step
            output, hidden, cell = self.decoder(dec_input, hidden, cell)
            outputs[:, t] = output
            
            # Teacher forcing decision
            use_teacher_forcing = (torch.rand(1).item() < teacher_forcing_ratio)
            
            if use_teacher_forcing:
                dec_input = tgt[:, t:t+1]      # Use true next token
            else:
                dec_input = output.argmax(1).unsqueeze(1)  # Use predicted token
        
        return outputs
```

---

## 5. Training & Optimization Tips

### Complete Training Loop

```python
import torch
import torch.nn as nn
from torch.optim import Adam
from torch.optim.lr_scheduler import ReduceLROnPlateau


def train_sequence_model(model: nn.Module,
                          train_loader,
                          val_loader,
                          num_classes: int = 2,
                          num_epochs: int = 10,
                          lr: float = 1e-3,
                          clip_grad: float = 1.0,
                          device: str = 'cuda' if torch.cuda.is_available() else 'cpu'):
    """
    Production training loop with:
    - Gradient clipping (prevents exploding gradients)
    - Learning rate scheduling
    - Early stopping
    - Model checkpointing
    """
    device = torch.device(device)
    model = model.to(device)
    
    optimizer = Adam(model.parameters(), lr=lr, weight_decay=1e-5)
    scheduler = ReduceLROnPlateau(optimizer, patience=2, factor=0.5, 
                                   verbose=True)
    criterion = nn.CrossEntropyLoss(ignore_index=0)  # ignore padding
    
    best_val_loss = float('inf')
    patience_counter = 0
    early_stop_patience = 5
    
    for epoch in range(num_epochs):
        # ── Training Phase ─────────────────────────────────
        model.train()
        train_loss, train_correct, train_total = 0, 0, 0
        
        for batch in train_loader:
            inputs = batch['input_ids'].to(device)
            labels = batch['labels'].to(device)
            lengths = batch.get('lengths')
            if lengths is not None:
                lengths = lengths.to(device)
            
            optimizer.zero_grad()
            
            logits = model(inputs, lengths) if lengths is not None \
                     else model(inputs)
            
            loss = criterion(logits, labels)
            loss.backward()
            
            # CRITICAL: Gradient clipping for RNN/LSTM
            torch.nn.utils.clip_grad_norm_(
                model.parameters(), clip_grad
            )
            
            optimizer.step()
            
            train_loss += loss.item()
            preds = logits.argmax(dim=-1)
            train_correct += (preds == labels).sum().item()
            train_total += labels.size(0)
        
        # ── Validation Phase ────────────────────────────────
        model.eval()
        val_loss, val_correct, val_total = 0, 0, 0
        
        with torch.no_grad():
            for batch in val_loader:
                inputs = batch['input_ids'].to(device)
                labels = batch['labels'].to(device)
                
                logits = model(inputs)
                loss = criterion(logits, labels)
                
                val_loss += loss.item()
                preds = logits.argmax(dim=-1)
                val_correct += (preds == labels).sum().item()
                val_total += labels.size(0)
        
        avg_val_loss = val_loss / len(val_loader)
        scheduler.step(avg_val_loss)
        
        print(f"Epoch {epoch+1}/{num_epochs} | "
              f"Train Loss: {train_loss/len(train_loader):.4f} | "
              f"Train Acc: {train_correct/train_total:.4f} | "
              f"Val Loss: {avg_val_loss:.4f} | "
              f"Val Acc: {val_correct/val_total:.4f}")
        
        # ── Checkpointing ───────────────────────────────────
        if avg_val_loss < best_val_loss:
            best_val_loss = avg_val_loss
            patience_counter = 0
            torch.save({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'val_loss': best_val_loss,
            }, 'best_model.pt')
            print(f"  → Saved new best model (val_loss={best_val_loss:.4f})")
        else:
            patience_counter += 1
            if patience_counter >= early_stop_patience:
                print(f"Early stopping triggered at epoch {epoch+1}")
                break
    
    # Load best model
    checkpoint = torch.load('best_model.pt')
    model.load_state_dict(checkpoint['model_state_dict'])
    return model
```

---

## RNN vs LSTM vs GRU — Full Comparison

| Aspect | RNN | LSTM | GRU |
|--------|-----|------|-----|
| Parameters | Fewest | Most | ~75% of LSTM |
| Long-range dependencies | ❌ Poor | ✅ Good | ✅ Good |
| Vanishing gradient | ❌ Severe | ✅ Solved | ✅ Solved |
| Speed | Fastest | Slowest | ~20% faster than LSTM |
| Memory | Lowest | Highest | Moderate |
| Performance | Weakest | Best for long seq | Comparable to LSTM |
| When to use | Very short seq | Long text, complex patterns | Default choice |

---

## Common Pitfalls

| Pitfall | Symptom | Fix |
|---------|---------|-----|
| No gradient clipping | NaN loss, exploding gradients | `clip_grad_norm_` with clip=1.0 |
| Wrong batch_first setting | Shape errors | Set `batch_first=True` consistently |
| Not packing padded sequences | Slow training, wrong gradients on padding | Use `pack_padded_sequence` |
| Forgetting to detach hidden | Memory leak during inference | Use `hidden.detach()` when truncating BPTT |
| Too many layers | Overfitting, slow | Start with 2 layers, add if needed |
| Very deep stacks without dropout | Overfitting | Add dropout between layers |

---

## Quick Revision Summary

| Concept | One-liner |
|---------|-----------|
| **RNN** | Shared weights across time; suffers from vanishing gradients |
| **BPTT** | Backprop unrolled through time; gradient products → vanish/explode |
| **LSTM** | Gates (forget/input/output) + separate cell state = long-range memory |
| **GRU** | Simplified LSTM with 2 gates; faster, comparable performance |
| **Bidirectional** | Process sequence forward and backward; doubles output size |
| **Seq2Seq** | Encoder → context vector → Decoder; limited by bottleneck |
| **Teacher Forcing** | Feed true labels during training for faster convergence |
| **Gradient Clipping** | Cap gradient norm to prevent exploding gradients |

### Interview Flashpoints
1. **Why does LSTM solve vanishing gradient?** — Cell state gradient path is `∂cₜ/∂cₜ₋₁ = fₜ` (element-wise, controlled by learned gate), not a matrix product
2. **LSTM vs GRU — when to choose?** — GRU for smaller datasets/faster training; LSTM for complex long-range patterns
3. **Bidirectional vs unidirectional?** — BiLSTM for understanding tasks; Unidirectional for generation (can't look ahead)
4. **What is the Seq2Seq bottleneck?** — All input must fit in one fixed-size vector → attention solves this
5. **What is teacher forcing?** — During training, feed true previous token instead of model prediction; prevents error accumulation but causes exposure bias

---

*Next: [Module 05 — Attention Mechanisms](./05_attention_mechanisms.md)*
