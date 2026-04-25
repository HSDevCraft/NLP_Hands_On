# Module 03 — Word Embeddings

> **Prerequisites:** Module 02 (Feature Engineering)  
> **Leads to:** Sequence Models (Module 04)  
> **Interview Weight:** ⭐⭐⭐⭐⭐ (Core concept — always tested deeply)

---

## The Fundamental Problem with Sparse Representations

TF-IDF and BoW create vectors where similar words are orthogonal:
```
"king"  = [1, 0, 0, 0, 0, ...]
"queen" = [0, 1, 0, 0, 0, ...]
cosine("king", "queen") = 0  ← No relationship captured!
```

Word embeddings solve this by learning **dense, low-dimensional** vectors where semantically similar words are **geometrically close**:
```
"king"  ≈ [0.24, -0.31,  0.87, ...]  (300-dim)
"queen" ≈ [0.22, -0.29,  0.91, ...]
cosine("king", "queen") ≈ 0.85  ← High similarity!
```

---

## 1. Word2Vec

### Conceptual Understanding

Word2Vec (Mikolov et al., 2013) trains a **shallow neural network** to predict either:
- **CBOW (Continuous Bag of Words):** Predict center word from context words
- **Skip-gram:** Predict context words from center word

The embedding weights learned during this prediction task *are* the word vectors — the prediction task is a pretext task; the vectors are the true goal.

### Visual Intuition

```
CBOW:
[love, NLP] → [??] → "I"
Context words predict center word

Skip-gram:
"I" → [??] → [love, NLP, processing]
Center word predicts context words

Both learn the same thing from different angles.
Skip-gram works better for rare words.
CBOW is faster and works better for frequent words.
```

### Mathematical Foundation

**Skip-gram Objective:**
```
Maximize: Σᵢ Σ₋c≤j≤c,j≠0 log P(wᵢ₊ⱼ | wᵢ)

Where: P(wₒ | wᵢ) = exp(v'ₒᵀ vᵢ) / Σw exp(v'w vᵢ)
```

- `vᵢ` = input (center) embedding of word i
- `v'ₒ` = output (context) embedding of word o
- Full softmax is expensive — replaced by **Negative Sampling** or **Hierarchical Softmax**

**Negative Sampling Objective:**
```
log σ(v'ₒᵀ vᵢ) + Σₖ Eₙₑ𝓰[log σ(-v'ₙₑ𝓰ᵀ vᵢ)]
```
Instead of normalizing over full vocabulary, contrast correct pair with k "negative" random words. This makes training O(k) instead of O(|V|).

**Why does analogy arithmetic work?**
```
king - man + woman ≈ queen

This works because embeddings encode relational structure:
v(king) - v(man) ≈ v(royalty_female_offset)
v(royalty_female_offset) + v(woman) ≈ v(queen)
```

### Implementation

```python
import numpy as np
from collections import defaultdict, Counter
from typing import List, Tuple
import random
import math


# ── From-Scratch Skip-gram with Negative Sampling ──────────
class Word2VecSkipgram:
    """
    Educational Word2Vec Skip-gram implementation.
    For production, use gensim.
    """
    
    def __init__(self, embedding_dim: int = 50,
                 window_size: int = 2,
                 negative_samples: int = 5,
                 learning_rate: float = 0.01,
                 epochs: int = 100,
                 min_count: int = 1):
        self.dim = embedding_dim
        self.window = window_size
        self.neg_samples = negative_samples
        self.lr = learning_rate
        self.epochs = epochs
        self.min_count = min_count
        
        # Embeddings (input and output)
        self.W = None   # Input embeddings  (V × D)
        self.W_prime = None  # Output embeddings (V × D)
        self.vocab = {}
        self.idx2word = {}
        self.word_freq = {}
    
    def _build_vocab(self, corpus: List[List[str]]):
        """Build vocabulary and negative sampling distribution."""
        counts = Counter(w for sent in corpus for w in sent)
        vocab_words = [w for w, c in counts.items() 
                       if c >= self.min_count]
        
        self.vocab = {w: i for i, w in enumerate(vocab_words)}
        self.idx2word = {i: w for w, i in self.vocab.items()}
        self.word_freq = {w: counts[w] for w in vocab_words}
        
        # Negative sampling distribution: P(w) ∝ freq(w)^(3/4)
        # (3/4 power smooths distribution — rare words sampled more often)
        freq_array = np.array([self.word_freq[self.idx2word[i]] 
                               for i in range(len(self.vocab))], 
                              dtype=np.float32)
        freq_array = freq_array ** 0.75
        self.neg_dist = freq_array / freq_array.sum()
    
    def _init_embeddings(self):
        V = len(self.vocab)
        # Xavier initialization
        scale = np.sqrt(2.0 / (V + self.dim))
        self.W = np.random.uniform(-scale, scale, (V, self.dim))
        self.W_prime = np.zeros((V, self.dim))
    
    def _sigmoid(self, x: np.ndarray) -> np.ndarray:
        return 1 / (1 + np.exp(-np.clip(x, -500, 500)))
    
    def _get_negative_samples(self, positive_idx: int) -> List[int]:
        """Sample k negative words (not the positive word)."""
        neg_indices = []
        while len(neg_indices) < self.neg_samples:
            idx = np.random.choice(len(self.vocab), p=self.neg_dist)
            if idx != positive_idx:
                neg_indices.append(idx)
        return neg_indices
    
    def _train_pair(self, center_idx: int, context_idx: int) -> float:
        """
        Update embeddings for one (center, context) pair.
        Returns loss.
        """
        # Positive sample
        neg_indices = self._get_negative_samples(context_idx)
        all_contexts = [context_idx] + neg_indices
        labels = [1] + [0] * self.neg_samples
        
        center_vec = self.W[center_idx]  # shape: (D,)
        loss = 0.0
        grad_center = np.zeros(self.dim)
        
        for ctx_idx, label in zip(all_contexts, labels):
            ctx_vec = self.W_prime[ctx_idx]
            score = np.dot(center_vec, ctx_vec)
            pred = self._sigmoid(score)
            error = pred - label
            loss -= (label * math.log(pred + 1e-10) + 
                     (1 - label) * math.log(1 - pred + 1e-10))
            
            # Gradient updates
            grad_center += error * ctx_vec
            self.W_prime[ctx_idx] -= self.lr * error * center_vec
        
        self.W[center_idx] -= self.lr * grad_center
        return loss
    
    def train(self, corpus: List[List[str]]):
        """Train the model on tokenized corpus."""
        self._build_vocab(corpus)
        self._init_embeddings()
        
        for epoch in range(self.epochs):
            total_loss = 0.0
            pairs = 0
            
            for sentence in corpus:
                for center_pos, center_word in enumerate(sentence):
                    if center_word not in self.vocab:
                        continue
                    center_idx = self.vocab[center_word]
                    
                    # Context window
                    start = max(0, center_pos - self.window)
                    end = min(len(sentence), center_pos + self.window + 1)
                    
                    for ctx_pos in range(start, end):
                        if ctx_pos == center_pos:
                            continue
                        ctx_word = sentence[ctx_pos]
                        if ctx_word not in self.vocab:
                            continue
                        
                        loss = self._train_pair(
                            center_idx, self.vocab[ctx_word]
                        )
                        total_loss += loss
                        pairs += 1
            
            if (epoch + 1) % 10 == 0:
                print(f"Epoch {epoch+1}/{self.epochs}, "
                      f"Loss: {total_loss/max(pairs,1):.4f}")
    
    def get_embedding(self, word: str) -> np.ndarray:
        if word not in self.vocab:
            raise KeyError(f"'{word}' not in vocabulary")
        return self.W[self.vocab[word]]
    
    def most_similar(self, word: str, top_k: int = 5) -> List[Tuple]:
        target = self.get_embedding(word)
        
        similarities = []
        for w, idx in self.vocab.items():
            if w == word:
                continue
            vec = self.W[idx]
            # Cosine similarity
            sim = np.dot(target, vec) / (
                np.linalg.norm(target) * np.linalg.norm(vec) + 1e-10
            )
            similarities.append((w, float(sim)))
        
        return sorted(similarities, key=lambda x: -x[1])[:top_k]
    
    def analogy(self, a: str, b: str, c: str, top_k: int = 3) -> List[Tuple]:
        """
        Answer: a is to b as c is to ?
        Example: man is to king as woman is to ?
        Answer: queen
        
        v(b) - v(a) + v(c) ≈ v(answer)
        """
        target = (self.get_embedding(b) - 
                  self.get_embedding(a) + 
                  self.get_embedding(c))
        
        exclude = {a, b, c}
        similarities = []
        for w, idx in self.vocab.items():
            if w in exclude:
                continue
            vec = self.W[idx]
            sim = np.dot(target, vec) / (
                np.linalg.norm(target) * np.linalg.norm(vec) + 1e-10
            )
            similarities.append((w, float(sim)))
        
        return sorted(similarities, key=lambda x: -x[1])[:top_k]


# ── Production: Gensim Word2Vec ────────────────────────────
def gensim_word2vec_demo():
    """
    Production Word2Vec using Gensim — fast, optimized C backend.
    """
    from gensim.models import Word2Vec
    
    corpus = [
        ["I", "love", "natural", "language", "processing"],
        ["deep", "learning", "revolutionized", "NLP"],
        ["BERT", "GPT", "are", "transformer", "models"],
        ["word", "embeddings", "capture", "semantic", "meaning"],
        ["king", "queen", "man", "woman", "royal"],
        ["Paris", "France", "Berlin", "Germany", "capital"],
        ["cat", "dog", "pet", "animal", "fur"],
        ["neural", "network", "training", "gradient", "descent"],
    ]
    
    # Train Skip-gram model
    model = Word2Vec(
        sentences=corpus,
        vector_size=100,     # embedding dimension
        window=5,            # context window size
        min_count=1,         # ignore words with freq < min_count
        workers=4,           # parallel threads
        sg=1,                # 1=Skip-gram, 0=CBOW
        negative=10,         # negative samples
        epochs=100,
        alpha=0.025,         # initial learning rate
        min_alpha=0.0001,    # final learning rate
        seed=42
    )
    
    print("Vocabulary size:", len(model.wv))
    print("\nVector for 'king':", model.wv['king'][:5], "...")
    
    print("\nMost similar to 'king':")
    for word, score in model.wv.most_similar('king', topn=5):
        print(f"  {word:<15} {score:.4f}")
    
    print("\nAnalogy: man → king :: woman → ?")
    result = model.wv.most_similar(
        positive=['king', 'woman'], 
        negative=['man'], 
        topn=3
    )
    for word, score in result:
        print(f"  {word:<15} {score:.4f}")
    
    # Save and load
    model.save("word2vec_model.bin")
    model_loaded = Word2Vec.load("word2vec_model.bin")
    
    return model


if __name__ == "__main__":
    # Small demo of from-scratch model
    corpus = [
        ["natural", "language", "processing"],
        ["language", "model", "predicts", "words"],
        ["word", "embeddings", "capture", "meaning"],
        ["deep", "learning", "language", "model"],
    ]
    
    print("=== From-Scratch Word2Vec ===")
    model = Word2VecSkipgram(
        embedding_dim=20, window_size=2, 
        negative_samples=3, epochs=50
    )
    model.train(corpus)
    
    print("\nMost similar to 'language':")
    print(model.most_similar('language', top_k=3))
```

---

## 2. GloVe (Global Vectors)

### Conceptual Understanding

While Word2Vec trains on local context windows, **GloVe** (Pennington et al., 2014) leverages **global corpus statistics** through a co-occurrence matrix. It directly factorizes the co-occurrence matrix, combining the best of both matrix factorization (LSA) and context-window methods.

**Core Insight:** The ratio of co-occurrence probabilities encodes meaning:
```
P("ice" | "solid")   / P("steam" | "solid")   >> 1  → "solid" relates to "ice"
P("ice" | "water")   / P("steam" | "water")   ≈ 1   → "water" relates to both
P("ice" | "fashion") / P("steam" | "fashion") ≈ 1   → "fashion" unrelated to both
```

### Mathematical Foundation

**GloVe Objective:**
```
J = Σᵢ,ⱼ f(Xᵢⱼ) (wᵢᵀ w̃ⱼ + bᵢ + b̃ⱼ - log Xᵢⱼ)²

Where:
- Xᵢⱼ = co-occurrence count of words i and j
- wᵢ, w̃ⱼ = word and context vectors
- bᵢ, b̃ⱼ = bias terms
- f(x) = weighting function that down-weights very common co-occurrences
```

**Weighting function:**
```
f(x) = (x/xₘₐₓ)^α  if x < xₘₐₓ
      = 1            otherwise
(α = 3/4, xₘₐₓ = 100 typically)
```

Final embeddings: `w + w̃` (average of word and context vectors)

### Using Pre-trained GloVe

```python
import numpy as np
from typing import Dict, List, Optional


class GloVeLoader:
    """
    Load and use pre-trained GloVe embeddings.
    Download: https://nlp.stanford.edu/projects/glove/
    Files: glove.6B.zip (Wikipedia + Gigaword)
    """
    
    def __init__(self, filepath: str, dim: int = 100):
        """
        Args:
            filepath: Path to GloVe text file (e.g., glove.6B.100d.txt)
            dim: Embedding dimension (50, 100, 200, 300)
        """
        self.dim = dim
        self.embeddings: Dict[str, np.ndarray] = {}
        self._load(filepath)
    
    def _load(self, filepath: str):
        """Load GloVe vectors from text file."""
        print(f"Loading GloVe embeddings from {filepath}...")
        with open(filepath, 'r', encoding='utf-8') as f:
            for line in f:
                values = line.split()
                word = values[0]
                vector = np.array(values[1:], dtype=np.float32)
                self.embeddings[word] = vector
        print(f"Loaded {len(self.embeddings):,} word vectors (dim={self.dim})")
    
    def get(self, word: str, 
            oov_strategy: str = 'zero') -> Optional[np.ndarray]:
        """
        Get embedding for a word.
        
        oov_strategy:
            'zero'   → Return zero vector
            'random' → Return random vector  
            'raise'  → Raise KeyError
        """
        word = word.lower()
        if word in self.embeddings:
            return self.embeddings[word]
        
        if oov_strategy == 'zero':
            return np.zeros(self.dim, dtype=np.float32)
        elif oov_strategy == 'random':
            return np.random.normal(0, 0.1, self.dim).astype(np.float32)
        elif oov_strategy == 'raise':
            raise KeyError(f"'{word}' not in GloVe vocabulary")
    
    def sentence_embedding(self, sentence: str, 
                            method: str = 'mean') -> np.ndarray:
        """
        Convert sentence to embedding by aggregating word vectors.
        
        method:
            'mean'   → Average of word vectors (most common)
            'sum'    → Sum of word vectors
            'max'    → Element-wise max pooling
        """
        tokens = sentence.lower().split()
        vectors = [self.get(t) for t in tokens]
        
        if not vectors:
            return np.zeros(self.dim)
        
        stack = np.stack(vectors)
        
        if method == 'mean':
            return stack.mean(axis=0)
        elif method == 'sum':
            return stack.sum(axis=0)
        elif method == 'max':
            return stack.max(axis=0)
    
    def cosine_similarity(self, word1: str, word2: str) -> float:
        v1 = self.get(word1)
        v2 = self.get(word2)
        norm1, norm2 = np.linalg.norm(v1), np.linalg.norm(v2)
        if norm1 == 0 or norm2 == 0:
            return 0.0
        return float(np.dot(v1, v2) / (norm1 * norm2))
    
    def most_similar(self, word: str, top_k: int = 10) -> List[tuple]:
        target = self.get(word)
        if target is None:
            return []
        
        scores = {}
        for w, vec in self.embeddings.items():
            if w == word:
                continue
            norm_t = np.linalg.norm(target)
            norm_v = np.linalg.norm(vec)
            if norm_t > 0 and norm_v > 0:
                scores[w] = float(np.dot(target, vec) / (norm_t * norm_v))
        
        return sorted(scores.items(), key=lambda x: -x[1])[:top_k]
    
    def build_embedding_matrix(self, vocabulary: Dict[str, int],
                                oov_strategy: str = 'random') -> np.ndarray:
        """
        Build embedding matrix for a custom vocabulary.
        Used to initialize embedding layers in neural networks.
        
        Args:
            vocabulary: word → index mapping
            oov_strategy: How to handle OOV words
        
        Returns:
            Matrix of shape (vocab_size, embedding_dim)
        """
        vocab_size = len(vocabulary)
        matrix = np.zeros((vocab_size, self.dim), dtype=np.float32)
        
        found, not_found = 0, 0
        for word, idx in vocabulary.items():
            vec = self.get(word, oov_strategy=oov_strategy)
            if vec is not None:
                matrix[idx] = vec
                found += 1
            else:
                not_found += 1
        
        print(f"Coverage: {found}/{vocab_size} ({found/vocab_size:.1%})")
        return matrix


# ── Simulating GloVe for demo (without actual file) ─────────
def demo_glove_with_gensim():
    """Load pre-trained GloVe via gensim (downloads automatically)."""
    import gensim.downloader as api
    
    # Available: 'glove-wiki-gigaword-50', 'glove-wiki-gigaword-100',
    #            'glove-wiki-gigaword-200', 'glove-wiki-gigaword-300'
    print("Loading GloVe vectors...")
    glove = api.load('glove-wiki-gigaword-50')
    
    print(f"Vocabulary: {len(glove):,} words")
    print(f"Vector dim: {glove.vector_size}")
    
    # Semantic similarity
    pairs = [("king", "queen"), ("cat", "dog"), 
             ("france", "germany"), ("happy", "sad")]
    
    print("\nCosine Similarities:")
    for w1, w2 in pairs:
        sim = glove.similarity(w1, w2)
        print(f"  {w1:12} ↔ {w2:12}: {sim:.4f}")
    
    # Analogy
    print("\nAnalogy: Paris → France :: Berlin → ?")
    result = glove.most_similar(
        positive=["berlin", "france"], 
        negative=["paris"], 
        topn=3
    )
    print(result)
    
    return glove
```

---

## 3. FastText

### Conceptual Understanding

FastText (Bojanowski et al., 2017) extends Word2Vec by representing each word as a **bag of character n-grams**. This solves two critical Word2Vec/GloVe failures:

1. **OOV words:** New words can be represented via their character n-grams
2. **Morphologically rich languages:** "run", "running", "runner" share n-grams → similar vectors

```
Word: "where"
Character n-grams (n=3): <wh, whe, her, ere, re>, <where>
(< and > mark word boundaries)

The word embedding = sum of all n-gram embeddings
```

### Mathematical Foundation

```
FastText word score = wᵢᵀ · ( Σ_{g∈G(w)} zg )

Where:
- G(w) = set of n-grams for word w
- zg   = embedding of n-gram g
- wᵢ   = center word representation
```

### Implementation

```python
from gensim.models import FastText
from gensim.models.fasttext import load_facebook_model
import numpy as np


def fasttext_training_demo():
    """Train FastText on custom corpus."""
    corpus = [
        ["natural", "language", "processing", "is", "amazing"],
        ["deep", "learning", "models", "learn", "representations"],
        ["morphological", "analysis", "handles", "word", "forms"],
        ["running", "runner", "runs", "ran", "run"],
        ["tokenization", "tokenize", "token", "tokens"],
        ["NLP", "naturally", "natural", "language"],
    ]
    
    model = FastText(
        sentences=corpus,
        vector_size=100,
        window=5,
        min_count=1,
        workers=4,
        sg=1,            # Skip-gram
        min_n=3,         # minimum n-gram size
        max_n=6,         # maximum n-gram size
        epochs=100,
        seed=42
    )
    
    print("=== FastText Advantages ===")
    
    # 1. OOV handling — Word2Vec would fail here
    oov_word = "tokenizer"  # not in training corpus
    print(f"\nVector for OOV word '{oov_word}':")
    print(model.wv[oov_word][:5], "...")  # Works! Uses character n-grams
    
    # 2. Morphological similarity
    print("\nWords similar to 'running' (morphological aware):")
    try:
        for word, score in model.wv.most_similar("running", topn=5):
            print(f"  {word:<20} {score:.4f}")
    except Exception as e:
        print(f"  Note: {e}")
    
    # 3. Word similarity
    print("\nSimilarity scores:")
    pairs = [("run", "running"), ("natural", "naturally"),
             ("token", "tokenization")]
    for w1, w2 in pairs:
        try:
            sim = model.wv.similarity(w1, w2)
            print(f"  {w1:15} ↔ {w2:20}: {sim:.4f}")
        except Exception as e:
            print(f"  {w1}/{w2}: {e}")
    
    return model


def fasttext_oov_comparison():
    """
    Demonstrate why FastText handles OOV better than Word2Vec/GloVe.
    """
    print("\n=== OOV Handling Comparison ===")
    print()
    print(f"{'Method':<15} {'OOV Handling':<30} {'Morphology'}")
    print("-" * 70)
    print(f"{'Word2Vec':<15} {'Zero/Random vector':<30} {'No'}")
    print(f"{'GloVe':<15} {'Zero/Random vector':<30} {'No'}")
    print(f"{'FastText':<15} {'Via character n-grams':<30} {'Yes'}")
    print(f"{'BERT':<15} {'Subword tokenization':<30} {'Via WordPiece'}")
    
    print("\n─── FastText OOV Example ───")
    print("Training words: ['run', 'running', 'runner']")
    print("Query: 'unrunnable' (OOV)")
    print()
    print("Character n-grams of 'unrunnable':")
    word = "unrunnable"
    ngrams = set()
    for n in range(3, 7):
        for i in range(len(word) - n + 1):
            ngrams.add(word[i:i+n])
    print(f"  {sorted(ngrams)}")
    print("\nShared n-grams with 'run': 'run', 'unn'")
    print("→ 'unrunnable' gets meaningful vector even though OOV!")
```

---

## 4. Contextual Embeddings

### Why Static Embeddings Fall Short

All Word2Vec, GloVe, and FastText produce **static embeddings**: each word has exactly one vector regardless of context.

```
"The bank is by the river."    → bank = [0.2, 0.5, ...] 
"I deposited money in the bank." → bank = [0.2, 0.5, ...]  ← Same vector!
```

But "bank" means completely different things! Enter **contextual embeddings**.

| Model | Contextual? | Architecture | Released |
|-------|-------------|--------------|---------|
| Word2Vec | ❌ Static | Shallow NN | 2013 |
| GloVe | ❌ Static | Matrix factorization | 2014 |
| FastText | ❌ Static | Subword + shallow | 2017 |
| ELMo | ✅ Contextual | BiLSTM | 2018 |
| BERT | ✅ Contextual | Transformer (encoder) | 2018 |
| GPT | ✅ Contextual | Transformer (decoder) | 2018 |

### ELMo — The Bridge

```python
def elmo_concept():
    """
    ELMo (Embeddings from Language Models) key ideas:
    - Train deep bidirectional LSTM language model
    - Extract embeddings from ALL layers (not just last)
    - Weighted combination of layers = final ELMo embedding
    - Each word gets DIFFERENT embedding depending on context
    """
    print("ELMo Layer Intuition:")
    print("  Layer 1 (token): Character-level features (morphology)")
    print("  Layer 2 (low): Syntactic features (POS, dependencies)")
    print("  Layer 3 (high): Semantic features (meaning, context)")
    print()
    print("Task-specific optimal weighting:")
    print("  NER    → Lower layers (syntax matters more)")
    print("  SRL    → Higher layers (semantics matter more)")
    print("  QA     → Higher layers")
```

---

## 5. Sentence Embeddings

### Beyond Word-Level

For tasks like semantic search and document similarity, we need sentence-level embeddings.

```python
from sentence_transformers import SentenceTransformer
import numpy as np
from sklearn.metrics.pairwise import cosine_similarity


def sentence_embeddings_demo():
    """
    Sentence-BERT (SBERT) — state-of-art sentence embeddings.
    Uses siamese network training for semantic similarity.
    """
    # Load pre-trained model (downloads on first use)
    model = SentenceTransformer('all-MiniLM-L6-v2')
    # Other options: 'all-mpnet-base-v2' (better quality)
    #                'paraphrase-multilingual-MiniLM-L12-v2' (multilingual)
    
    sentences = [
        "The weather is lovely today",
        "It's so sunny outside!",
        "He drove to the stadium",
        "NLP is a subfield of artificial intelligence",
        "Natural language processing helps computers understand text",
    ]
    
    # Encode — returns numpy array (N × 384 for MiniLM-L6-v2)
    embeddings = model.encode(sentences, 
                               normalize_embeddings=True,
                               batch_size=32,
                               show_progress_bar=False)
    
    print(f"Embeddings shape: {embeddings.shape}")
    
    # Pairwise similarity matrix
    sim_matrix = cosine_similarity(embeddings)
    
    print("\nSemantic Similarity Matrix:")
    print(f"{'':40}", end="")
    for i in range(len(sentences)):
        print(f" S{i}", end="")
    print()
    
    for i, sent in enumerate(sentences):
        print(f"S{i}: {sent[:38]:38}", end="")
        for j in range(len(sentences)):
            print(f" {sim_matrix[i][j]:.2f}", end="")
        print()
    
    # Semantic search
    def semantic_search(query: str, corpus: list, top_k: int = 3):
        query_emb = model.encode([query], normalize_embeddings=True)
        corpus_emb = model.encode(corpus, normalize_embeddings=True)
        
        scores = cosine_similarity(query_emb, corpus_emb)[0]
        ranked = sorted(enumerate(scores), key=lambda x: -x[1])
        
        print(f"\nQuery: '{query}'")
        print("Results:")
        for rank, (idx, score) in enumerate(ranked[:top_k], 1):
            print(f"  {rank}. [{score:.4f}] {corpus[idx]}")
    
    semantic_search("how is the weather", sentences)
    
    return model, embeddings


if __name__ == "__main__":
    sentence_embeddings_demo()
```

---

## 6. Embedding Visualization

```python
import numpy as np
import matplotlib.pyplot as plt
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE


def visualize_embeddings(words: list, 
                          embeddings: np.ndarray,
                          method: str = 'pca',
                          title: str = "Word Embeddings"):
    """
    Visualize high-dimensional embeddings in 2D.
    PCA: Fast, linear — preserves global structure
    t-SNE: Slower, non-linear — preserves local clusters
    """
    if method == 'pca':
        reducer = PCA(n_components=2, random_state=42)
    elif method == 'tsne':
        reducer = TSNE(n_components=2, random_state=42, 
                       perplexity=min(30, len(words)-1))
    
    coords_2d = reducer.fit_transform(embeddings)
    
    plt.figure(figsize=(12, 8))
    plt.scatter(coords_2d[:, 0], coords_2d[:, 1], 
                alpha=0.7, s=100, c='steelblue')
    
    for i, word in enumerate(words):
        plt.annotate(word, 
                     xy=(coords_2d[i, 0], coords_2d[i, 1]),
                     fontsize=11, ha='center', va='bottom')
    
    plt.title(f"{title} ({method.upper()})", fontsize=14)
    plt.tight_layout()
    plt.savefig(f"embeddings_{method}.png", dpi=150)
    plt.show()
    
    print(f"Saved: embeddings_{method}.png")
```

---

## Comparison: Word2Vec vs GloVe vs FastText

| Aspect | Word2Vec | GloVe | FastText |
|--------|----------|-------|----------|
| Training | Local context window | Global co-occurrence | Local context + char n-grams |
| OOV | ❌ No | ❌ No | ✅ Yes (char n-grams) |
| Speed | Fast | Moderate | Slower |
| Morphology | No | No | ✅ Yes |
| Analogy | Good | Excellent | Good |
| Rare words | Poor | Moderate | ✅ Good |
| Multilingual | Limited | Limited | ✅ Good |
| Memory | Low | Low | Higher (n-gram table) |

---

## Quick Revision Summary

| Concept | Key Formula/Idea | Interview Point |
|---------|-----------------|-----------------|
| **Word2Vec CBOW** | Context → Center word | Faster, better for frequent words |
| **Word2Vec Skip-gram** | Center → Context words | Better for rare words |
| **Negative Sampling** | Contrast pos vs neg pairs | Makes training O(k) not O(V) |
| **GloVe** | Factorize log co-occurrence | Best analogy task performance |
| **FastText** | Word = Σ char n-grams | Solves OOV problem |
| **SBERT** | Siamese BERT fine-tune | Best sentence similarity |
| **Static vs Contextual** | One vector vs context-dependent | BERT is contextual |

### Interview Flashpoints
1. **Why does word2vec king-man+woman=queen work?** — Linear structure of semantic relationships in the embedding space; direction vectors encode relational meaning
2. **CBOW vs Skip-gram?** — Skip-gram better for rare words (predicts many things from one); CBOW faster (predicts one thing from many)
3. **Why negative sampling?** — Computing full softmax over 100K vocab is O(V); negative sampling approximates it with k samples
4. **GloVe vs Word2Vec?** — GloVe uses global statistics (more data efficient); W2V uses local windows (may miss global patterns)
5. **Why FastText for morphology?** — Turkish/Finnish/German have many word forms; char n-grams provide smooth coverage
6. **Limitation of all three?** — Static: polysemy (bank=river|financial) gets one vector. BERT fixes this.

---

*Next: [Module 04 — Sequence Models](./04_sequence_models.md)*
