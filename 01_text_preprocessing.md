# Module 01 — Text Preprocessing

> **Prerequisites:** Basic Python  
> **Leads to:** Feature Engineering (Module 02)  
> **Interview Weight:** ⭐⭐⭐⭐ (Fundamental — always tested)

---

## Why Preprocessing Matters

Raw text is noisy, inconsistent, and machine-unfriendly. Before any model sees your text, it must be cleaned, normalized, and structured. Poor preprocessing is the #1 silent killer of NLP systems — models may appear to train fine but generalize poorly due to upstream noise.

> **Rule of thumb:** Garbage in → Garbage out. A clean, well-preprocessed dataset with a simple model often outperforms a dirty dataset with a sophisticated model.

---

## 1. Text Cleaning

### Conceptual Understanding
Text cleaning removes irrelevant noise: HTML tags, URLs, special characters, numbers (when not meaningful), extra whitespace, and encoding artifacts. The goal is to retain only semantically meaningful content.

### What to Clean (Decision Framework)

| Noise Type | Keep? | Reason |
|------------|-------|--------|
| HTML tags | No | Not linguistic content |
| URLs | Task-dependent | Useful for web classification |
| Numbers | Task-dependent | Keep for financial/medical NLP |
| Punctuation | Task-dependent | Needed for sentence splitting |
| Emojis | Task-dependent | Sentiment analysis → keep |
| Extra whitespace | No | Increases token count |
| Accented chars | Normalize | `café` → `cafe` |

### Implementation

```python
import re
import unicodedata
import html


def clean_text(text: str, 
               remove_urls: bool = True,
               remove_html: bool = True,
               remove_numbers: bool = False,
               remove_punctuation: bool = False,
               normalize_whitespace: bool = True,
               normalize_unicode: bool = True) -> str:
    """
    Production-grade text cleaning pipeline.
    
    Args:
        text: Raw input string
        remove_urls: Strip http(s) URLs
        remove_html: Strip HTML/XML tags
        remove_numbers: Remove digit sequences
        remove_punctuation: Remove non-alphanumeric chars
        normalize_whitespace: Collapse multiple spaces/newlines
        normalize_unicode: Convert accented chars to ASCII
    
    Returns:
        Cleaned text string
    """
    if not isinstance(text, str):
        return ""
    
    # 1. Decode HTML entities (&amp; → &, &lt; → <)
    text = html.unescape(text)
    
    # 2. Remove HTML/XML tags
    if remove_html:
        text = re.sub(r'<[^>]+>', ' ', text)
    
    # 3. Remove URLs
    if remove_urls:
        text = re.sub(
            r'https?://\S+|www\.\S+', 
            ' ', text
        )
    
    # 4. Normalize unicode (accented → base ASCII)
    if normalize_unicode:
        text = unicodedata.normalize('NFKD', text)
        text = text.encode('ascii', 'ignore').decode('utf-8')
    
    # 5. Remove numbers
    if remove_numbers:
        text = re.sub(r'\b\d+\b', ' ', text)
    
    # 6. Remove punctuation (keep spaces)
    if remove_punctuation:
        text = re.sub(r'[^\w\s]', ' ', text)
    
    # 7. Normalize whitespace (newlines, tabs, multiple spaces)
    if normalize_whitespace:
        text = re.sub(r'\s+', ' ', text).strip()
    
    return text


# ── Example Usage ──────────────────────────────────────────
if __name__ == "__main__":
    raw = """
    <p>Check out this article: https://example.com/nlp-guide &amp; 
    learn NLP!!! 😊  café  résumé  123 numbers</p>
    """
    
    print("RAW:", repr(raw))
    print("CLEANED:", clean_text(raw))
    # Output: "Check out this article & learn NLP cafe resume 123 numbers"
    
    print("AGGRESSIVE:", clean_text(raw, 
                                     remove_numbers=True, 
                                     remove_punctuation=True))
    # Output: "Check out this article learn NLP cafe resume numbers"
```

### Common Pitfalls
- **Don't** blindly remove all punctuation — `"U.S.A"` → `"U S A"` loses meaning
- **Don't** remove numbers in financial or medical NLP
- Emoji removal loses sentiment signal in social media data

---

## 2. Tokenization

### Conceptual Understanding
Tokenization splits text into atomic units called **tokens** — these can be words, subwords, characters, or sentences. The choice of tokenization strategy fundamentally determines what your model can represent.

### Visual Intuition
```
Input:  "I can't stop learning NLP!"
         │
         ▼
Word:   ["I", "can't", "stop", "learning", "NLP", "!"]
         │
         ▼
Subword: ["I", "can", "'t", "stop", "learn", "##ing", "NLP", "!"]
         │
         ▼
Char:   ["I", " ", "c", "a", "n", "'", "t", ...]
```

### Types of Tokenization

| Type | Vocabulary Size | OOV Handling | Use Case |
|------|----------------|--------------|----------|
| Word | Large (~100K) | Poor | Simple classical NLP |
| Subword (BPE) | Medium (~32K) | Excellent | Transformers (GPT) |
| Subword (WordPiece) | Medium (~30K) | Excellent | BERT |
| Character | Tiny (256) | Perfect | Noisy text, morphology |
| Sentence | N/A | N/A | Paragraph splitting |

### Implementation

```python
import nltk
import spacy
from transformers import AutoTokenizer

nltk.download('punkt', quiet=True)
nltk.download('punkt_tab', quiet=True)

# ── 1. Word Tokenization ────────────────────────────────────
def word_tokenize_demo(text: str):
    # NLTK word tokenizer (rule-based)
    from nltk.tokenize import word_tokenize, TweetTokenizer
    
    # Standard
    tokens = word_tokenize(text)
    print("NLTK word_tokenize:", tokens)
    
    # Tweet-aware (preserves hashtags, mentions)
    tweet_tok = TweetTokenizer(preserve_case=False, 
                                strip_handles=True,
                                reduce_len=True)
    print("TweetTokenizer:", tweet_tok.tokenize(text))
    
    return tokens


# ── 2. Sentence Tokenization ────────────────────────────────
def sentence_tokenize_demo(text: str):
    from nltk.tokenize import sent_tokenize
    sentences = sent_tokenize(text)
    print("Sentences:", sentences)
    return sentences


# ── 3. Subword Tokenization (BPE — GPT-style) ──────────────
def bpe_tokenize_demo(text: str):
    tokenizer = AutoTokenizer.from_pretrained("gpt2")
    
    tokens = tokenizer.tokenize(text)
    ids = tokenizer.encode(text)
    decoded = tokenizer.decode(ids)
    
    print(f"BPE Tokens: {tokens}")
    print(f"Token IDs:  {ids}")
    print(f"Decoded:    {decoded}")
    
    return tokens, ids


# ── 4. WordPiece Tokenization (BERT-style) ─────────────────
def wordpiece_tokenize_demo(text: str):
    tokenizer = AutoTokenizer.from_pretrained("bert-base-uncased")
    
    tokens = tokenizer.tokenize(text)
    ids = tokenizer.encode(text, add_special_tokens=True)
    
    print(f"WordPiece Tokens: {tokens}")
    print(f"Token IDs:        {ids}")
    # [CLS] token at start, [SEP] at end
    
    return tokens, ids


# ── 5. SpaCy Tokenizer (Linguistic-aware) ──────────────────
def spacy_tokenize_demo(text: str):
    nlp = spacy.load("en_core_web_sm")
    doc = nlp(text)
    
    tokens = [token.text for token in doc]
    print("SpaCy tokens:", tokens)
    
    # SpaCy is rule-based and handles special cases:
    # "don't" → ["do", "n't"]
    # "U.S.A." → ["U.S.A."]
    
    return tokens


# ── Custom Regex Tokenizer ──────────────────────────────────
def regex_tokenize(text: str, 
                   pattern: str = r'\b[a-zA-Z]+\b') -> list:
    """Tokenize using a custom regex pattern."""
    return re.findall(pattern, text)


# ── Demo ───────────────────────────────────────────────────
if __name__ == "__main__":
    import re
    text = "I can't stop learning NLP! It's amazing in 2024."
    
    print("=" * 50)
    word_tokenize_demo(text)
    print("=" * 50)
    sentence_tokenize_demo("I love NLP. It is powerful. Let's build!")
    print("=" * 50)
    bpe_tokenize_demo(text)
    print("=" * 50)
    wordpiece_tokenize_demo(text)
```

### Production Best Practice
- Use **HuggingFace `AutoTokenizer`** — it automatically loads the correct tokenizer for any pretrained model
- Always tokenize and model with the **same tokenizer** — mismatch = garbage output
- Set `max_length` and `truncation=True` to avoid OOM errors on long documents

---

## 3. Stemming

### Conceptual Understanding
Stemming is a **heuristic** process that chops off word suffixes to get a "stem" — the root form. It is fast but linguistically crude. The stem may not be a real word.

**Mathematical View:** Stemming applies a sequence of string transformation rules:
```
running → runn  (suffix "-ing" removed)
studies → studi (suffix "-ies" → "i")
easily  → easili
```

### Implementation

```python
from nltk.stem import PorterStemmer, LancasterStemmer, SnowballStemmer


def stemming_comparison(words: list) -> dict:
    """
    Compare three major stemmers on the same word list.
    Porter: Most common, balanced aggressiveness
    Lancaster: Most aggressive, smallest stems
    Snowball: Multilingual, improved Porter
    """
    porter = PorterStemmer()
    lancaster = LancasterStemmer()
    snowball = SnowballStemmer("english")
    
    results = {}
    header = f"{'Word':<15} {'Porter':<15} {'Lancaster':<15} {'Snowball':<15}"
    print(header)
    print("-" * len(header))
    
    for word in words:
        p = porter.stem(word)
        l = lancaster.stem(word)
        s = snowball.stem(word)
        results[word] = {"porter": p, "lancaster": l, "snowball": s}
        print(f"{word:<15} {p:<15} {l:<15} {s:<15}")
    
    return results


if __name__ == "__main__":
    words = ["running", "runs", "runner", "easily", "fairly",
             "studies", "studied", "studying", "generalization",
             "unhappy", "happiness", "maximum"]
    
    stemming_comparison(words)
```

**Output:**
```
Word            Porter          Lancaster       Snowball       
running         run             run             run            
studies         studi           study           studi          
generalization  gener           gen             general        
happiness       happi           hap             happi          
```

### Stemmer Comparison

| Stemmer | Speed | Accuracy | Aggressiveness | Multilingual |
|---------|-------|----------|----------------|--------------|
| Porter | Fast | Moderate | Low | No |
| Lancaster | Fastest | Low | High | No |
| Snowball | Fast | Moderate-High | Medium | Yes (15 langs) |

### When to Use Stemming
- ✅ Search engines (recall-focused retrieval)
- ✅ High-throughput pipelines where speed > accuracy
- ✅ Classical ML (BoW + TF-IDF) pipelines
- ❌ Tasks requiring exact word meaning (NER, QA)
- ❌ Modern transformer pipelines (they use subword tokenization)

---

## 4. Lemmatization

### Conceptual Understanding
Lemmatization uses **vocabulary and morphological analysis** to return the base dictionary form (lemma) of a word. Unlike stemming, lemmas are always real words.

```
running  → run      (verb)
better   → good     (adjective — requires POS context)
studies  → study    (verb)
studies  → study    (noun — same here, but context matters)
mice     → mouse
```

**Key insight:** Lemmatization needs **Part-of-Speech (POS)** context to be accurate.  
`"better"` as adjective → `"good"` but `"better"` as verb → `"better"` (no change).

### Implementation

```python
import nltk
import spacy
from nltk.stem import WordNetLemmatizer
from nltk.corpus import wordnet

nltk.download(['wordnet', 'averaged_perceptron_tagger', 
               'averaged_perceptron_tagger_eng'], quiet=True)


def get_wordnet_pos(nltk_tag: str) -> str:
    """Convert NLTK POS tag to WordNet POS tag."""
    tag_map = {
        'J': wordnet.ADJ,
        'V': wordnet.VERB,
        'N': wordnet.NOUN,
        'R': wordnet.ADV
    }
    return tag_map.get(nltk_tag[0], wordnet.NOUN)


def nltk_lemmatize(text: str) -> list:
    """
    NLTK lemmatization with POS-aware tagging.
    Without POS: "better" → "better" (wrong)
    With POS:    "better" as ADJ → "good" (correct)
    """
    lemmatizer = WordNetLemmatizer()
    tokens = nltk.word_tokenize(text)
    
    # Get POS tags
    pos_tags = nltk.pos_tag(tokens)
    
    # Lemmatize with correct POS
    lemmas = [
        lemmatizer.lemmatize(token, get_wordnet_pos(tag))
        for token, tag in pos_tags
    ]
    
    print(f"Original:  {tokens}")
    print(f"POS Tags:  {[tag for _, tag in pos_tags]}")
    print(f"Lemmas:    {lemmas}")
    
    return lemmas


def spacy_lemmatize(text: str) -> list:
    """
    SpaCy lemmatization — more accurate, production-grade.
    Handles contractions, multi-word expressions, etc.
    """
    nlp = spacy.load("en_core_web_sm")
    doc = nlp(text)
    
    result = [(token.text, token.lemma_, token.pos_) 
              for token in doc]
    
    print(f"\n{'Token':<15} {'Lemma':<15} {'POS':<10}")
    print("-" * 40)
    for token, lemma, pos in result:
        print(f"{token:<15} {lemma:<15} {pos:<10}")
    
    return [lemma for _, lemma, _ in result]


if __name__ == "__main__":
    text = "The striped bats are hanging on their feet for best"
    
    print("─── NLTK Lemmatization ───")
    nltk_lemmatize(text)
    
    print("\n─── SpaCy Lemmatization ───")
    spacy_lemmatize(text)
```

### Stemming vs Lemmatization — The Definitive Comparison

| Aspect | Stemming | Lemmatization |
|--------|----------|---------------|
| Output | May not be a real word | Always a real dictionary word |
| Speed | Very fast (rule-based) | Slower (lookup-based) |
| Accuracy | Lower | Higher |
| POS awareness | No | Yes (SpaCy) |
| Good for | Search, IR systems | Semantic analysis |
| Example: "flies" | "fli" | "fly" (verb) or "fly" (noun) |

---

## 5. Stopword Removal

### Conceptual Understanding
Stopwords are high-frequency, low-information words: *"the", "is", "at", "which", "on"*. Removing them reduces dimensionality and noise in classical NLP pipelines.

**Critical caveat:** Stopwords are context-sensitive. In sentiment analysis, *"not"* and *"never"* are stopwords in NLTK but carry critical negation meaning.

### Implementation

```python
import nltk
from nltk.corpus import stopwords
from collections import Counter
import re

nltk.download('stopwords', quiet=True)


class StopwordHandler:
    """
    Flexible stopword management for production NLP systems.
    """
    
    def __init__(self, language: str = 'english',
                 custom_add: list = None,
                 custom_remove: list = None):
        """
        Args:
            language: NLTK language code
            custom_add: Additional words to treat as stopwords
            custom_remove: Words to remove from the stopword list
        """
        self.stopwords = set(stopwords.words(language))
        
        # Customize — critical for production
        if custom_add:
            self.stopwords.update(custom_add)
        if custom_remove:
            self.stopwords -= set(custom_remove)
    
    def remove(self, tokens: list) -> list:
        """Remove stopwords from token list."""
        return [t for t in tokens if t.lower() not in self.stopwords]
    
    def analyze_document(self, text: str) -> dict:
        """Analyze stopword distribution in text."""
        tokens = re.findall(r'\b\w+\b', text.lower())
        total = len(tokens)
        stop_count = sum(1 for t in tokens if t in self.stopwords)
        
        return {
            "total_tokens": total,
            "stopword_tokens": stop_count,
            "content_tokens": total - stop_count,
            "stopword_ratio": stop_count / total if total > 0 else 0,
            "top_stopwords": Counter(
                t for t in tokens if t in self.stopwords
            ).most_common(5)
        }
    
    def filter_text(self, text: str) -> str:
        """Remove stopwords and return clean string."""
        tokens = text.split()
        filtered = self.remove(tokens)
        return ' '.join(filtered)


if __name__ == "__main__":
    # Sentiment-aware: preserve negations
    handler = StopwordHandler(
        custom_remove=['not', 'no', 'never', 'nor', 'neither', 
                       'hardly', 'barely', 'scarcely']
    )
    
    text = "I do not like this product at all, it is never good"
    tokens = text.lower().split()
    
    print("Original:", tokens)
    print("Filtered:", handler.remove(tokens))
    # "not" and "never" are preserved
    
    stats = handler.analyze_document(text)
    print(f"\nStopword ratio: {stats['stopword_ratio']:.1%}")
```

### When to Remove Stopwords (Decision Table)

| Task | Remove Stopwords? | Reason |
|------|------------------|--------|
| TF-IDF / BoW | ✅ Yes | Reduces dimensionality |
| Sentiment Analysis | ⚠️ Partial | Keep negations ("not good") |
| BERT/Transformers | ❌ No | Model handles them naturally |
| Information Retrieval | ✅ Yes | Faster indexing |
| Text Summarization | ❌ No | Context needed |
| NER / POS Tagging | ❌ No | Structural tokens matter |

---

## 6. Text Normalization

### Conceptual Understanding
Normalization standardizes text to reduce surface variation without losing meaning:
- Lowercasing (`"NLP"` → `"nlp"`)
- Contraction expansion (`"can't"` → `"cannot"`)
- Slang/abbreviation expansion (`"u r gr8"` → `"you are great"`)
- Number normalization (`"100"` → `"one hundred"` or vice versa)

### Implementation

```python
import re


class TextNormalizer:
    """
    Comprehensive text normalization for NLP pipelines.
    """
    
    CONTRACTIONS = {
        "can't": "cannot", "won't": "will not", "n't": " not",
        "'re": " are", "'ve": " have", "'ll": " will",
        "'d": " would", "'m": " am", "it's": "it is",
        "i'm": "i am", "you're": "you are", "he's": "he is",
        "she's": "she is", "we're": "we are", "they're": "they are",
        "i've": "i have", "you've": "you have", "we've": "we have",
        "i'll": "i will", "you'll": "you will", "isn't": "is not",
        "aren't": "are not", "wasn't": "was not", "weren't": "were not",
        "haven't": "have not", "hasn't": "has not", "hadn't": "had not",
        "doesn't": "does not", "didn't": "did not", "wouldn't": "would not",
        "couldn't": "could not", "shouldn't": "should not"
    }
    
    def expand_contractions(self, text: str) -> str:
        """Expand English contractions."""
        text = text.lower()
        for contraction, expansion in self.CONTRACTIONS.items():
            text = re.sub(re.escape(contraction), expansion, text)
        return text
    
    def normalize_repeating_chars(self, text: str, 
                                   max_repeat: int = 2) -> str:
        """
        Normalize character repetitions in social media text.
        "Soooooo goooood" → "Soo good" (max_repeat=2)
        """
        pattern = r'(.)\1{' + str(max_repeat) + r',}'
        replacement = r'\1' * max_repeat
        return re.sub(pattern, replacement, text)
    
    def remove_extra_whitespace(self, text: str) -> str:
        """Normalize all whitespace to single space."""
        return re.sub(r'\s+', ' ', text).strip()
    
    def normalize_unicode_punctuation(self, text: str) -> str:
        """Replace fancy quotes and dashes with ASCII equivalents."""
        replacements = {
            '\u2018': "'", '\u2019': "'",  # left/right single quotes
            '\u201c': '"', '\u201d': '"',  # left/right double quotes
            '\u2013': '-', '\u2014': '--', # en-dash, em-dash
            '\u2026': '...',               # ellipsis
        }
        for unicode_char, ascii_char in replacements.items():
            text = text.replace(unicode_char, ascii_char)
        return text
    
    def normalize(self, text: str,
                  lowercase: bool = True,
                  expand_contractions: bool = True,
                  normalize_repeats: bool = True) -> str:
        """Full normalization pipeline."""
        text = self.normalize_unicode_punctuation(text)
        
        if expand_contractions:
            text = self.expand_contractions(text)
        
        if lowercase:
            text = text.lower()
        
        if normalize_repeats:
            text = self.normalize_repeating_chars(text)
        
        text = self.remove_extra_whitespace(text)
        return text


if __name__ == "__main__":
    normalizer = TextNormalizer()
    
    tests = [
        "I can't believe it's sooooo amazing!!!",
        "They're won\u2019t be any issues with NLP",
        "She\u2019s the best AI engineer I\u2019ve ever met",
        "This is\u2014without a doubt\u2014the greatest guide"
    ]
    
    for text in tests:
        print(f"IN:  {text}")
        print(f"OUT: {normalizer.normalize(text)}\n")
```

---

## 7. Complete Preprocessing Pipeline

### Production-Grade Implementation

```python
import re
import html
import unicodedata
import nltk
import spacy
from dataclasses import dataclass, field
from typing import Optional
from functools import lru_cache

nltk.download(['punkt', 'stopwords', 'averaged_perceptron_tagger',
               'wordnet', 'punkt_tab', 'averaged_perceptron_tagger_eng'], 
              quiet=True)


@dataclass
class PreprocessingConfig:
    """Configuration for the full preprocessing pipeline."""
    lowercase: bool = True
    remove_html: bool = True
    remove_urls: bool = True
    remove_numbers: bool = False
    remove_punctuation: bool = False
    expand_contractions: bool = True
    remove_stopwords: bool = True
    stopwords_language: str = 'english'
    custom_stopwords: list = field(default_factory=list)
    preserve_negations: bool = True
    use_lemmatization: bool = True
    use_stemming: bool = False  # mutually exclusive with lemmatization
    min_token_length: int = 2
    max_token_length: int = 50


class NLPPreprocessor:
    """
    End-to-end, configurable NLP preprocessing pipeline.
    Production-ready with caching and error handling.
    """
    
    CONTRACTIONS = {
        "can't": "cannot", "won't": "will not", "n't": " not",
        "'re": " are", "'ve": " have", "'ll": " will",
        "it's": "it is", "i'm": "i am", "'d": " would"
    }
    
    NEGATIONS = {'not', 'no', 'never', 'nor', 'neither', 
                 'hardly', 'barely', 'scarcely', 'nothing',
                 'nobody', 'nowhere', 'without'}
    
    def __init__(self, config: PreprocessingConfig = None):
        self.config = config or PreprocessingConfig()
        self._setup_components()
    
    def _setup_components(self):
        """Initialize NLP components (done once at startup)."""
        from nltk.corpus import stopwords
        from nltk.stem import WordNetLemmatizer, PorterStemmer
        
        self.lemmatizer = WordNetLemmatizer()
        self.stemmer = PorterStemmer()
        
        # Build stopword set
        base_stops = set(stopwords.words(self.config.stopwords_language))
        
        if self.config.preserve_negations:
            base_stops -= self.NEGATIONS
        
        if self.config.custom_stopwords:
            base_stops.update(self.config.custom_stopwords)
        
        self.stopwords = base_stops
        
        # SpaCy for lemmatization (load once)
        if self.config.use_lemmatization:
            try:
                self.nlp = spacy.load("en_core_web_sm", 
                                       disable=["ner", "parser"])
            except OSError:
                self.nlp = None
                print("SpaCy model not found. Using NLTK lemmatizer.")
    
    def clean(self, text: str) -> str:
        """Step 1: Basic cleaning."""
        if not isinstance(text, str) or not text.strip():
            return ""
        
        text = html.unescape(text)
        
        if self.config.remove_html:
            text = re.sub(r'<[^>]+>', ' ', text)
        
        if self.config.remove_urls:
            text = re.sub(r'https?://\S+|www\.\S+', ' ', text)
        
        # Unicode normalization
        text = unicodedata.normalize('NFKD', text)
        text = text.encode('ascii', 'ignore').decode('utf-8')
        
        return text
    
    def normalize(self, text: str) -> str:
        """Step 2: Normalization."""
        # Expand contractions
        if self.config.expand_contractions:
            text = text.lower()
            for contraction, expansion in self.CONTRACTIONS.items():
                text = re.sub(re.escape(contraction), expansion, text)
        
        if self.config.lowercase:
            text = text.lower()
        
        if self.config.remove_numbers:
            text = re.sub(r'\b\d+\b', ' ', text)
        
        if self.config.remove_punctuation:
            text = re.sub(r'[^\w\s]', ' ', text)
        
        text = re.sub(r'\s+', ' ', text).strip()
        return text
    
    def tokenize(self, text: str) -> list:
        """Step 3: Tokenization."""
        return nltk.word_tokenize(text)
    
    def filter_tokens(self, tokens: list) -> list:
        """Step 4: Filter by length and stopwords."""
        filtered = []
        for t in tokens:
            if len(t) < self.config.min_token_length:
                continue
            if len(t) > self.config.max_token_length:
                continue
            if self.config.remove_stopwords and t.lower() in self.stopwords:
                continue
            filtered.append(t)
        return filtered
    
    def lemmatize_or_stem(self, tokens: list) -> list:
        """Step 5: Lemmatize or stem."""
        if self.config.use_lemmatization:
            if self.nlp is not None:
                doc = self.nlp(' '.join(tokens))
                return [token.lemma_ for token in doc]
            else:
                # Fallback to NLTK
                pos_tags = nltk.pos_tag(tokens)
                from nltk.corpus import wordnet
                tag_map = {'J': wordnet.ADJ, 'V': wordnet.VERB,
                           'N': wordnet.NOUN, 'R': wordnet.ADV}
                return [
                    self.lemmatizer.lemmatize(
                        token, tag_map.get(tag[0], wordnet.NOUN)
                    )
                    for token, tag in pos_tags
                ]
        
        if self.config.use_stemming:
            return [self.stemmer.stem(t) for t in tokens]
        
        return tokens
    
    def process(self, text: str) -> dict:
        """
        Full pipeline: text → cleaned tokens.
        
        Returns dict with intermediate results for debugging.
        """
        original = text
        
        # Pipeline stages
        cleaned = self.clean(text)
        normalized = self.normalize(cleaned)
        tokens = self.tokenize(normalized)
        filtered = self.filter_tokens(tokens)
        final_tokens = self.lemmatize_or_stem(filtered)
        
        return {
            "original": original,
            "cleaned": cleaned,
            "normalized": normalized,
            "tokens": tokens,
            "filtered_tokens": filtered,
            "final_tokens": final_tokens,
            "processed_text": ' '.join(final_tokens)
        }
    
    def process_batch(self, texts: list, 
                       show_progress: bool = False) -> list:
        """Process a list of texts efficiently."""
        results = []
        total = len(texts)
        for i, text in enumerate(texts):
            result = self.process(text)
            results.append(result)
            if show_progress and (i + 1) % 100 == 0:
                print(f"Processed {i+1}/{total}")
        return results


# ── Demo ───────────────────────────────────────────────────
if __name__ == "__main__":
    config = PreprocessingConfig(
        lowercase=True,
        remove_html=True,
        remove_urls=True,
        expand_contractions=True,
        remove_stopwords=True,
        preserve_negations=True,
        use_lemmatization=True,
        min_token_length=2
    )
    
    preprocessor = NLPPreprocessor(config)
    
    texts = [
        "<p>I can't believe this product is so amazing!</p> Check https://example.com",
        "Running, runs, runner — all forms of the verb 'run'",
        "The cats are sitting on their mats. Dogs don't like cats.",
    ]
    
    for text in texts:
        result = preprocessor.process(text)
        print(f"Input:  {result['original'][:60]}...")
        print(f"Output: {result['processed_text']}")
        print()
```

---

## Quick Revision Summary

### Key Takeaways

| Concept | One-liner |
|---------|-----------|
| **Text Cleaning** | Remove noise (HTML, URLs, encoding artifacts) |
| **Tokenization** | Split text into atomic units (words/subwords/chars) |
| **Stemming** | Heuristic suffix chopping — fast but crude |
| **Lemmatization** | Dictionary-based morphological reduction — accurate |
| **Stopwords** | Remove high-freq, low-info words — task-dependent |
| **Normalization** | Standardize surface forms (contractions, case, repeats) |

### Interview Flashpoints
1. **Stemming vs Lemmatization** — Speed vs Accuracy; Stem may not be real word; Lemma needs POS context
2. **Why not always remove stopwords?** — Negations, discourse markers, semantic roles
3. **BPE vs WordPiece** — BPE merges most frequent pairs (GPT); WordPiece maximizes language model probability (BERT)
4. **OOV problem** — Word-level tokenizers fail on unseen words; subword solves this
5. **Why preprocessing differs for transformers** — BERT/GPT handle most normalization internally via subword tokenization

---

*Next: [Module 02 — Feature Engineering](./02_feature_engineering.md)*
