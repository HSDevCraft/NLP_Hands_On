# Module 02 — Feature Engineering for NLP

> **Prerequisites:** Module 01 (Text Preprocessing)  
> **Leads to:** Word Embeddings (Module 03)  
> **Interview Weight:** ⭐⭐⭐⭐ (Classical NLP — always tested as baseline)

---

## Why Feature Engineering?

Machine learning models require numerical input. Feature engineering is the bridge between raw text and model-ready vectors. Before deep learning, feature engineering *was* the core skill. Even today, understanding these methods is essential because:

1. They form the **baseline** for any NLP project
2. They explain **why embeddings work** (learned, dense versions of sparse features)
3. They are **computationally cheap** for small datasets
4. Interviewers use them to test fundamental understanding

---

## 1. Bag of Words (BoW)

### Conceptual Understanding

BoW represents a document as a **count vector** over a fixed vocabulary. Each dimension corresponds to a unique word; the value is how many times that word appears in the document. The model is "bag" because **word order is completely discarded**.

**Visual Intuition:**
```
Corpus:
  Doc 1: "I love NLP"
  Doc 2: "I love Python"
  Doc 3: "NLP is amazing"

Vocabulary (sorted): [amazing, i, is, love, nlp, python]

Doc 1 vector: [0, 1, 0, 1, 1, 0]
Doc 2 vector: [0, 1, 0, 1, 0, 1]
Doc 3 vector: [1, 0, 1, 0, 1, 0]
```

### Mathematical Foundation

Given vocabulary V = {v₁, v₂, ..., vₙ}, for document d:

```
BoW(d) = [count(v₁,d), count(v₂,d), ..., count(vₙ,d)]
```

The resulting matrix has shape `(num_documents, |V|)`, typically very **sparse**.

### Implementation

```python
import numpy as np
from sklearn.feature_extraction.text import CountVectorizer
from collections import Counter
from typing import List, Tuple


# ── From Scratch Implementation ────────────────────────────
class BagOfWords:
    """
    From-scratch BoW implementation for educational clarity.
    """
    
    def __init__(self, min_freq: int = 1, max_vocab: int = None):
        self.min_freq = min_freq
        self.max_vocab = max_vocab
        self.vocabulary_ = {}
        self.inverse_vocab_ = {}
    
    def fit(self, corpus: List[str]) -> 'BagOfWords':
        """Build vocabulary from corpus."""
        # Count all tokens
        all_counts = Counter()
        for doc in corpus:
            tokens = doc.lower().split()
            all_counts.update(tokens)
        
        # Filter by min frequency
        vocab_words = [w for w, c in all_counts.items() 
                       if c >= self.min_freq]
        
        # Sort by frequency (most common first)
        vocab_words.sort(key=lambda w: -all_counts[w])
        
        # Optionally limit vocabulary size
        if self.max_vocab:
            vocab_words = vocab_words[:self.max_vocab]
        
        # Create word → index mapping
        self.vocabulary_ = {word: idx 
                            for idx, word in enumerate(sorted(vocab_words))}
        self.inverse_vocab_ = {v: k for k, v in self.vocabulary_.items()}
        
        return self
    
    def transform(self, corpus: List[str]) -> np.ndarray:
        """Convert documents to BoW vectors."""
        vocab_size = len(self.vocabulary_)
        matrix = np.zeros((len(corpus), vocab_size), dtype=np.int32)
        
        for doc_idx, doc in enumerate(corpus):
            tokens = doc.lower().split()
            for token in tokens:
                if token in self.vocabulary_:
                    word_idx = self.vocabulary_[token]
                    matrix[doc_idx, word_idx] += 1
        
        return matrix
    
    def fit_transform(self, corpus: List[str]) -> np.ndarray:
        return self.fit(corpus).transform(corpus)
    
    def get_feature_names(self) -> List[str]:
        return [self.inverse_vocab_[i] for i in range(len(self.vocabulary_))]


# ── Sklearn Implementation (Production) ────────────────────
def bow_sklearn_demo(corpus: List[str]):
    """
    Production BoW with sklearn — handles ngrams, min_df, max_features.
    """
    # Basic BoW
    vectorizer = CountVectorizer(
        lowercase=True,
        stop_words='english',
        min_df=1,            # minimum document frequency
        max_df=0.95,         # ignore terms in >95% of docs (too common)
        max_features=10000,  # vocabulary size cap
        token_pattern=r'\b[a-zA-Z]{2,}\b'  # only alpha tokens, len >= 2
    )
    
    X = vectorizer.fit_transform(corpus)
    vocab = vectorizer.get_feature_names_out()
    
    print(f"Vocabulary size: {len(vocab)}")
    print(f"Matrix shape:    {X.shape}")
    print(f"Matrix sparsity: {1 - X.nnz / (X.shape[0] * X.shape[1]):.2%}")
    print(f"\nSample vocabulary: {list(vocab[:10])}")
    print(f"\nDoc-term matrix:\n{X.toarray()}")
    
    return X, vectorizer


if __name__ == "__main__":
    corpus = [
        "I love natural language processing",
        "Natural language processing is amazing",
        "I love machine learning and deep learning",
        "Deep learning powers modern NLP systems",
    ]
    
    print("=== From-Scratch BoW ===")
    bow = BagOfWords()
    X = bow.fit_transform(corpus)
    print("Vocabulary:", bow.get_feature_names())
    print("Matrix:\n", X)
    
    print("\n=== Sklearn BoW ===")
    X_sk, vec = bow_sklearn_demo(corpus)
```

### Strengths and Limitations

| Aspect | Detail |
|--------|--------|
| ✅ Simple | Easy to understand and implement |
| ✅ Interpretable | Each feature = a word |
| ✅ Fast | Sparse matrix operations |
| ❌ High Dimensionality | Vocabulary can be 100K+ |
| ❌ No Semantics | "good" and "great" are unrelated |
| ❌ No Order | "cat bites dog" = "dog bites cat" |
| ❌ Sparse | Most entries are zero |

---

## 2. TF-IDF (Term Frequency — Inverse Document Frequency)

### Conceptual Understanding

BoW treats all word occurrences equally. But "the" appearing 100 times is less informative than "transformer" appearing 3 times. TF-IDF weights words by their **local frequency** (TF) against their **global rarity** (IDF).

**Core Idea:** A word is important if it appears frequently in *this* document but rarely across *all* documents.

### Mathematical Foundation

**Term Frequency (TF):**
```
TF(t, d) = count(t in d) / |d|
```
(Raw count divided by document length — normalizes for document length)

**Inverse Document Frequency (IDF):**
```
IDF(t, D) = log( (|D| + 1) / (df(t) + 1) ) + 1
```
Where:
- `|D|` = total number of documents
- `df(t)` = number of documents containing term t
- `+1` smoothing prevents division by zero (sklearn default)

**TF-IDF Score:**
```
TF-IDF(t, d, D) = TF(t, d) × IDF(t, D)
```

**Example Calculation:**
```
Corpus: 10 documents
Term "NLP": appears in 2 documents, 5 times in doc₁ (100 words)

TF("NLP", doc₁)   = 5/100 = 0.05
IDF("NLP")        = log((10+1)/(2+1)) + 1 = log(3.67) + 1 ≈ 2.30
TF-IDF("NLP")     = 0.05 × 2.30 = 0.115

Term "the": appears in all 10 documents, 10 times in doc₁
TF("the", doc₁)   = 10/100 = 0.10
IDF("the")        = log((10+1)/(10+1)) + 1 = log(1) + 1 = 1.0
TF-IDF("the")     = 0.10 × 1.0 = 0.10

NLP scores higher despite lower raw count → correct behavior!
```

### Implementation

```python
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from typing import List, Dict
import math


# ── From-Scratch TF-IDF ─────────────────────────────────────
class TFIDFVectorizer:
    """Educational from-scratch TF-IDF implementation."""
    
    def __init__(self, smooth_idf: bool = True, 
                 sublinear_tf: bool = False):
        """
        Args:
            smooth_idf: Add 1 to numerator/denominator (prevents div by zero)
            sublinear_tf: Use 1 + log(tf) instead of tf (dampens high freq)
        """
        self.smooth_idf = smooth_idf
        self.sublinear_tf = sublinear_tf
        self.vocabulary_ = {}
        self.idf_ = {}
    
    def _compute_tf(self, tokens: List[str]) -> Dict[str, float]:
        """Compute term frequency for a document."""
        counts = Counter(tokens)
        total = len(tokens)
        if self.sublinear_tf:
            return {t: 1 + math.log(c) if c > 0 else 0 
                    for t, c in counts.items()}
        return {t: c / total for t, c in counts.items()}
    
    def _compute_idf(self, corpus_tokens: List[List[str]]) -> Dict[str, float]:
        """Compute IDF for all terms across corpus."""
        N = len(corpus_tokens)
        df = Counter()
        
        for tokens in corpus_tokens:
            # Count each term once per document
            df.update(set(tokens))
        
        idf = {}
        for term in df:
            if self.smooth_idf:
                idf[term] = math.log((N + 1) / (df[term] + 1)) + 1
            else:
                idf[term] = math.log(N / df[term]) + 1
        return idf
    
    def fit(self, corpus: List[str]) -> 'TFIDFVectorizer':
        corpus_tokens = [doc.lower().split() for doc in corpus]
        
        # Build vocabulary
        all_words = sorted(set(
            word for tokens in corpus_tokens for word in tokens
        ))
        self.vocabulary_ = {w: i for i, w in enumerate(all_words)}
        
        # Compute IDF
        self.idf_ = self._compute_idf(corpus_tokens)
        return self
    
    def transform(self, corpus: List[str]) -> np.ndarray:
        vocab_size = len(self.vocabulary_)
        matrix = np.zeros((len(corpus), vocab_size))
        
        for doc_idx, doc in enumerate(corpus):
            tokens = doc.lower().split()
            tf = self._compute_tf(tokens)
            
            for term, tf_val in tf.items():
                if term in self.vocabulary_:
                    col = self.vocabulary_[term]
                    idf_val = self.idf_.get(term, 0)
                    matrix[doc_idx, col] = tf_val * idf_val
        
        # L2 normalize each row
        norms = np.linalg.norm(matrix, axis=1, keepdims=True)
        norms[norms == 0] = 1
        return matrix / norms
    
    def fit_transform(self, corpus: List[str]) -> np.ndarray:
        return self.fit(corpus).transform(corpus)


# ── Sklearn TF-IDF (Production) ─────────────────────────────
def tfidf_sklearn_demo(corpus: List[str]):
    """
    Sklearn TF-IDF with key production parameters explained.
    """
    vectorizer = TfidfVectorizer(
        lowercase=True,
        stop_words='english',
        ngram_range=(1, 2),     # unigrams and bigrams
        min_df=1,               # min document frequency
        max_df=0.90,            # max document frequency ratio
        max_features=50000,     # cap vocabulary
        sublinear_tf=True,      # use 1 + log(tf) — better for long docs
        norm='l2',              # L2 normalize rows
        smooth_idf=True         # add 1 to prevent zero division
    )
    
    X = vectorizer.fit_transform(corpus)
    features = vectorizer.get_feature_names_out()
    
    print(f"Shape: {X.shape}")
    print(f"Non-zero entries: {X.nnz}")
    print(f"Sparsity: {1 - X.nnz / (X.shape[0] * X.shape[1]):.2%}")
    
    # Show top TF-IDF terms per document
    print("\n── Top TF-IDF Terms Per Document ──")
    for doc_idx, doc in enumerate(corpus):
        row = X[doc_idx].toarray().flatten()
        top_indices = row.argsort()[::-1][:5]
        top_terms = [(features[i], round(row[i], 4)) 
                     for i in top_indices if row[i] > 0]
        print(f"Doc {doc_idx}: {top_terms}")
    
    return X, vectorizer


# ── Cosine Similarity for Document Retrieval ────────────────
def find_similar_documents(query: str, 
                            corpus: List[str],
                            vectorizer: TfidfVectorizer,
                            top_k: int = 3) -> List[Tuple]:
    """
    Use TF-IDF + cosine similarity for document retrieval.
    Classic IR (Information Retrieval) approach.
    """
    from sklearn.metrics.pairwise import cosine_similarity
    
    # Vectorize corpus
    corpus_matrix = vectorizer.transform(corpus)
    
    # Vectorize query using same vocabulary
    query_vec = vectorizer.transform([query])
    
    # Compute similarity
    similarities = cosine_similarity(query_vec, corpus_matrix).flatten()
    
    # Rank
    ranked = sorted(enumerate(similarities), key=lambda x: -x[1])
    
    print(f"\nQuery: '{query}'")
    print("── Top Matches ──")
    for rank, (idx, score) in enumerate(ranked[:top_k], 1):
        print(f"  {rank}. [{score:.4f}] {corpus[idx]}")
    
    return ranked[:top_k]


if __name__ == "__main__":
    from collections import Counter
    
    corpus = [
        "Natural language processing enables computers to understand text",
        "Deep learning models are used in modern NLP applications",
        "BERT and GPT are powerful transformer models for NLP",
        "Machine learning algorithms learn patterns from data",
        "Text classification sentiment analysis named entity recognition",
    ]
    
    print("=== From-Scratch TF-IDF ===")
    tfidf_scratch = TFIDFVectorizer(smooth_idf=True, sublinear_tf=True)
    X_scratch = tfidf_scratch.fit_transform(corpus)
    print(f"Matrix shape: {X_scratch.shape}")
    
    print("\n=== Sklearn TF-IDF ===")
    X_sk, vec = tfidf_sklearn_demo(corpus)
    
    print("\n=== Document Retrieval ===")
    find_similar_documents("transformer NLP model", corpus, vec)
```

---

## 3. N-Grams

### Conceptual Understanding

N-grams capture **local word order** by treating sequences of n consecutive tokens as single features. They partially address the order-blindness of BoW.

```
Text: "I love natural language processing"

Unigrams (n=1): ["I", "love", "natural", "language", "processing"]
Bigrams  (n=2): ["I love", "love natural", "natural language", "language processing"]
Trigrams (n=3): ["I love natural", "love natural language", "natural language processing"]
```

### Why N-grams Matter
- `"not good"` (bigram) ≠ `"good"` (unigram) — captures negation
- `"New York"` (bigram) is a named entity — unigrams lose this
- `"machine learning"` vs `"machine"` + `"learning"` — very different semantics

### Mathematical Foundation

For a token sequence T = [t₁, t₂, ..., tₙ], the set of k-grams is:
```
k-grams(T) = {(tᵢ, tᵢ₊₁, ..., tᵢ₊ₖ₋₁) : i ∈ [1, n-k+1]}
```

**Language Model N-gram Probability:**
```
P(w₁, w₂, ..., wₙ) ≈ ∏ P(wᵢ | wᵢ₋(k-1), ..., wᵢ₋₁)
```
This is the foundation of **statistical language models** (pre-neural).

### Implementation

```python
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
from typing import List, Generator
import re


# ── From-Scratch N-gram Generator ──────────────────────────
def generate_ngrams(tokens: List[str], n: int) -> Generator:
    """Generate n-grams from token list."""
    for i in range(len(tokens) - n + 1):
        yield tuple(tokens[i:i + n])


def get_ngram_features(text: str, 
                        n_range: tuple = (1, 3)) -> dict:
    """Extract all n-grams for a given range."""
    tokens = text.lower().split()
    features = {}
    
    for n in range(n_range[0], n_range[1] + 1):
        ngrams = list(generate_ngrams(tokens, n))
        features[f"{n}-grams"] = [' '.join(g) for g in ngrams]
    
    return features


# ── Character N-grams ───────────────────────────────────────
def char_ngrams(text: str, n: int) -> List[str]:
    """
    Character-level n-grams — robust to misspellings and morphology.
    FastText uses character n-grams internally.
    
    "running" with n=3:
    ['run', 'unn', 'nni', 'nin', 'ing']
    """
    text = text.lower().replace(' ', '_')  # mark word boundaries
    return [text[i:i+n] for i in range(len(text) - n + 1)]


# ── Sklearn N-gram Vectorizer ───────────────────────────────
def ngram_tfidf_demo(corpus: List[str]):
    """
    TF-IDF with n-gram range — the standard production approach.
    (1,2) = unigrams + bigrams
    (1,3) = unigrams + bigrams + trigrams
    """
    configs = [
        {"ngram_range": (1, 1), "label": "Unigrams only"},
        {"ngram_range": (1, 2), "label": "Uni + Bigrams"},
        {"ngram_range": (1, 3), "label": "Uni + Bi + Trigrams"},
        {"ngram_range": (2, 2), "label": "Bigrams only"},
    ]
    
    print(f"{'Config':<25} {'Vocab Size':>12} {'Matrix Shape':>15}")
    print("-" * 55)
    
    for cfg in configs:
        vec = TfidfVectorizer(
            ngram_range=cfg["ngram_range"],
            min_df=1,
            max_features=None
        )
        X = vec.fit_transform(corpus)
        print(f"{cfg['label']:<25} {len(vec.vocabulary_):>12} {str(X.shape):>15}")
    
    # Character n-grams (handles typos, morphology, agglutinative languages)
    char_vec = TfidfVectorizer(
        analyzer='char_wb',  # char n-grams at word boundaries
        ngram_range=(3, 5),
        min_df=1
    )
    X_char = char_vec.fit_transform(corpus)
    print(f"{'Char n-grams (3-5)':<25} {len(char_vec.vocabulary_):>12} {str(X_char.shape):>15}")


# ── N-gram Language Model ───────────────────────────────────
class NgramLanguageModel:
    """
    Simple Bigram language model with Laplace smoothing.
    Demonstrates the statistical foundation of language models.
    """
    
    def __init__(self, n: int = 2):
        self.n = n
        self.ngram_counts = Counter()
        self.context_counts = Counter()
        self.vocab = set()
    
    def train(self, corpus: List[str]):
        """Train the n-gram model."""
        for text in corpus:
            tokens = ['<START>'] * (self.n - 1) + text.lower().split() + ['<END>']
            self.vocab.update(tokens)
            
            for ngram in generate_ngrams(tokens, self.n):
                self.ngram_counts[ngram] += 1
                self.context_counts[ngram[:-1]] += 1
    
    def probability(self, word: str, context: tuple, 
                    smoothing: float = 1.0) -> float:
        """
        Compute P(word | context) with Laplace smoothing.
        P(w | context) = (count(context + w) + k) / (count(context) + k * |V|)
        """
        ngram = context + (word,)
        numerator = self.ngram_counts[ngram] + smoothing
        denominator = self.context_counts[context] + smoothing * len(self.vocab)
        return numerator / denominator
    
    def perplexity(self, text: str) -> float:
        """
        Perplexity = exp(-1/N * Σ log P(wᵢ | context))
        Lower perplexity = better model.
        """
        tokens = ['<START>'] * (self.n - 1) + text.lower().split() + ['<END>']
        log_prob = 0.0
        N = 0
        
        for i in range(self.n - 1, len(tokens)):
            word = tokens[i]
            context = tuple(tokens[i - self.n + 1:i])
            prob = self.probability(word, context)
            log_prob += math.log(prob + 1e-10)
            N += 1
        
        return math.exp(-log_prob / N) if N > 0 else float('inf')


if __name__ == "__main__":
    import math
    from collections import Counter
    
    corpus = [
        "I love natural language processing",
        "Deep learning is amazing for NLP",
        "Transformers revolutionized NLP forever",
        "BERT uses bidirectional attention mechanism",
    ]
    
    # N-gram feature extraction
    text = "natural language processing is powerful"
    features = get_ngram_features(text, n_range=(1, 3))
    for n_type, grams in features.items():
        print(f"{n_type}: {grams}")
    
    print("\nCharacter n-grams for 'running':")
    print(char_ngrams("running", 3))
    
    print("\n── N-gram TF-IDF Comparison ──")
    ngram_tfidf_demo(corpus)
```

---

## 4. Co-occurrence Matrix

### Conceptual Understanding

A co-occurrence matrix counts how often words appear **near each other** within a window. This is the foundation of **distributional semantics**:

> "You shall know a word by the company it keeps." — J.R. Firth

Words with similar co-occurrence patterns tend to have similar meanings. This is exactly what GloVe (Global Vectors) learns from!

### Mathematical Foundation

Given window size w, for words i and j:
```
X[i][j] = count(j appears within window w of i)
```

**PMI (Pointwise Mutual Information):**
```
PMI(i, j) = log( P(i, j) / (P(i) × P(j)) )
           = log( X[i][j] × N / (X[i*] × X[*j]) )
```
Positive PMI (PPMI) = max(0, PMI) is used in practice.

### Implementation

```python
import numpy as np
from collections import defaultdict
from typing import List


def build_cooccurrence_matrix(corpus: List[str], 
                               window_size: int = 2,
                               min_count: int = 1) -> tuple:
    """
    Build word co-occurrence matrix from corpus.
    
    Args:
        corpus: List of text documents
        window_size: Context window on each side
        min_count: Minimum word frequency to include
    
    Returns:
        (cooccurrence_matrix, word2idx, idx2word)
    """
    from collections import Counter
    
    # Build vocabulary
    word_counts = Counter()
    tokenized = [doc.lower().split() for doc in corpus]
    for tokens in tokenized:
        word_counts.update(tokens)
    
    # Filter by min_count
    vocab = [w for w, c in word_counts.items() if c >= min_count]
    vocab.sort()
    word2idx = {w: i for i, w in enumerate(vocab)}
    idx2word = {i: w for w, i in word2idx.items()}
    
    V = len(vocab)
    cooc_matrix = np.zeros((V, V), dtype=np.float32)
    
    # Fill co-occurrence counts
    for tokens in tokenized:
        for center_pos, center_word in enumerate(tokens):
            if center_word not in word2idx:
                continue
            center_idx = word2idx[center_word]
            
            # Context window
            start = max(0, center_pos - window_size)
            end = min(len(tokens), center_pos + window_size + 1)
            
            for context_pos in range(start, end):
                if context_pos == center_pos:
                    continue
                context_word = tokens[context_pos]
                if context_word not in word2idx:
                    continue
                context_idx = word2idx[context_word]
                
                # Weight by distance (GloVe-style)
                distance = abs(context_pos - center_pos)
                cooc_matrix[center_idx, context_idx] += 1.0 / distance
    
    return cooc_matrix, word2idx, idx2word


def compute_ppmi(cooc_matrix: np.ndarray) -> np.ndarray:
    """
    Compute Positive Pointwise Mutual Information from co-occurrence.
    PPMI is a strong baseline for word similarity.
    """
    # Row sums (word marginals)
    row_sums = cooc_matrix.sum(axis=1, keepdims=True)
    col_sums = cooc_matrix.sum(axis=0, keepdims=True)
    total = cooc_matrix.sum()
    
    # P(i,j) / (P(i) * P(j)) — avoid division by zero
    with np.errstate(divide='ignore', invalid='ignore'):
        pmi = np.log2(
            (cooc_matrix * total) / 
            (row_sums @ col_sums + 1e-10) + 1e-10
        )
    
    # Positive PMI: max(0, PMI)
    ppmi = np.maximum(0, pmi)
    return ppmi


if __name__ == "__main__":
    corpus = [
        "the cat sat on the mat",
        "the dog sat on the floor", 
        "the cat and the dog are friends",
        "cats and dogs are common pets",
    ]
    
    matrix, w2i, i2w = build_cooccurrence_matrix(corpus, window_size=2)
    ppmi = compute_ppmi(matrix)
    
    # Find most similar words to 'cat'
    if 'cat' in w2i:
        cat_vec = ppmi[w2i['cat']]
        similarities = {}
        for word, idx in w2i.items():
            if word != 'cat':
                # Cosine similarity
                norm_a = np.linalg.norm(cat_vec)
                norm_b = np.linalg.norm(ppmi[idx])
                if norm_a > 0 and norm_b > 0:
                    sim = np.dot(cat_vec, ppmi[idx]) / (norm_a * norm_b)
                    similarities[word] = sim
        
        top = sorted(similarities.items(), key=lambda x: -x[1])[:5]
        print("Most similar to 'cat':", top)
```

---

## 5. Feature Engineering Pipeline & Strategy

### When to Use What

```
Dataset Size + Task Complexity Decision Tree:

Is data < 10K samples?
├── YES → Use BoW/TF-IDF + classical ML (SVM, LogReg)
│         Fast, interpretable, often competitive
└── NO  → Are you using a transformer baseline?
          ├── YES → Raw tokenization (no manual features needed)
          └── NO  → TF-IDF + n-grams → train neural model
                    OR add handcrafted features on top
```

### Comparison Table

| Feature | Dimensionality | Captures Order | Semantics | Speed | Best For |
|---------|---------------|----------------|-----------|-------|----------|
| BoW | High (sparse) | No | No | Fastest | Baseline, small data |
| TF-IDF | High (sparse) | No | Partial | Fast | IR, classification |
| Bigrams | Very High | Partial | Partial | Fast | Phrase detection |
| Char n-grams | High | Char-level | Morphology | Moderate | Noisy text, typos |
| Co-occurrence | High (dense) | Window-level | Yes | Slow | Pre-embedding era |
| Word Embeddings | Low (dense) | No (avg) | Yes | Moderate | Modern baseline |

---

## Quick Revision Summary

| Concept | Core Formula | Key Point |
|---------|-------------|-----------|
| **BoW** | count(word, doc) | Order-blind, sparse |
| **TF-IDF** | TF × IDF | Weights rare, informative words |
| **N-grams** | Sequences of n tokens | Captures local order |
| **PPMI** | max(0, log P(i,j)/P(i)P(j)) | Positive semantic similarity |
| **Cosine Similarity** | dot(a,b)/(‖a‖‖b‖) | Standard IR similarity measure |

### Interview Flashpoints
1. **Why TF-IDF over BoW?** — IDF penalizes stopwords that appear in every document
2. **Why sublinear TF?** — Raw TF overweights very frequent words; log dampens this
3. **N-gram trade-off** — More n → more context captured but exponentially larger vocabulary
4. **Why TF-IDF fails for semantics** — "car" and "automobile" are completely unrelated in BoW/TF-IDF space → motivation for word embeddings
5. **Character vs word n-grams** — Char handles OOV and morphology; word captures semantics better

---

*Next: [Module 03 — Word Embeddings](./03_word_embeddings.md)*
