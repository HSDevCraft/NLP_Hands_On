# Module 08 — NLP Tasks: Classification, NER, POS, QA, Summarization, Translation

> **Prerequisites:** Module 07 (Fine-Tuning)  
> **Leads to:** System Design (Module 09)  
> **Interview Weight:** ⭐⭐⭐⭐⭐ (Practical application — always asked)

---

## Task Taxonomy

```
NLP Tasks
├── Sequence-to-Label
│   ├── Text Classification (sentiment, topic, intent)
│   └── Document Classification
│
├── Token-to-Label
│   ├── Named Entity Recognition (NER)
│   └── Part-of-Speech (POS) Tagging
│
├── Span Extraction
│   └── Extractive Question Answering
│
├── Sequence-to-Sequence (Generation)
│   ├── Machine Translation
│   ├── Text Summarization (Abstractive)
│   ├── Abstractive QA
│   └── Paraphrase Generation
│
└── Ranking / Retrieval
    ├── Semantic Search
    └── Passage Retrieval
```

---

## 1. Text Classification

### Conceptual Understanding

Map a text sequence to one of N discrete categories. The most fundamental NLP task.

**Examples:**
- Sentiment: positive/negative/neutral
- Topic: sports/politics/tech/finance
- Intent: book_flight/check_balance/cancel_order
- Toxicity: toxic/non-toxic
- Spam: spam/ham

### Implementation — Full Pipeline

```python
import torch
import torch.nn as nn
import numpy as np
from transformers import AutoTokenizer, AutoModelForSequenceClassification
from torch.utils.data import Dataset, DataLoader
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix
import seaborn as sns
import matplotlib.pyplot as plt
from typing import List, Dict, Tuple, Optional


class SentimentClassificationPipeline:
    """
    End-to-end sentiment analysis with BERT.
    Handles: tokenization, training, evaluation, inference.
    """
    
    LABEL_MAP = {0: "negative", 1: "neutral", 2: "positive"}
    
    def __init__(self, model_name: str = "distilbert-base-uncased",
                 num_classes: int = 3,
                 max_length: int = 128,
                 device: str = None):
        self.device = torch.device(
            device or ('cuda' if torch.cuda.is_available() else 'cpu')
        )
        self.max_length = max_length
        self.num_classes = num_classes
        
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModelForSequenceClassification.from_pretrained(
            model_name, num_labels=num_classes
        ).to(self.device)
    
    def tokenize(self, texts: List[str]) -> Dict:
        return self.tokenizer(
            texts,
            max_length=self.max_length,
            padding=True,
            truncation=True,
            return_tensors="pt"
        )
    
    def predict(self, texts: List[str], 
                batch_size: int = 32) -> List[Dict]:
        """
        Production inference with batch processing.
        Returns label + confidence score for each text.
        """
        self.model.eval()
        all_results = []
        
        for i in range(0, len(texts), batch_size):
            batch = texts[i:i + batch_size]
            encoded = self.tokenize(batch)
            
            input_ids = encoded['input_ids'].to(self.device)
            attention_mask = encoded['attention_mask'].to(self.device)
            
            with torch.no_grad():
                logits = self.model(
                    input_ids=input_ids,
                    attention_mask=attention_mask
                ).logits
            
            probs = torch.softmax(logits, dim=-1).cpu().numpy()
            
            for j, prob in enumerate(probs):
                pred_class = int(prob.argmax())
                all_results.append({
                    "text": batch[j],
                    "label": self.LABEL_MAP[pred_class],
                    "confidence": float(prob.max()),
                    "probabilities": {
                        self.LABEL_MAP[k]: float(v) 
                        for k, v in enumerate(prob)
                    }
                })
        
        return all_results
    
    def evaluate(self, texts: List[str], 
                 true_labels: List[int]) -> Dict:
        """Comprehensive evaluation with metrics."""
        results = self.predict(texts)
        pred_labels = [
            {v: k for k, v in self.LABEL_MAP.items()}[r['label']] 
            for r in results
        ]
        
        report = classification_report(
            true_labels, pred_labels,
            target_names=list(self.LABEL_MAP.values()),
            output_dict=True
        )
        
        print(classification_report(
            true_labels, pred_labels,
            target_names=list(self.LABEL_MAP.values())
        ))
        
        return report


# ── Multi-label Classification ──────────────────────────────
class MultiLabelClassifier(nn.Module):
    """
    Multi-label: One document can belong to MULTIPLE categories.
    Example: Article about "tech AND finance"
    
    Key differences vs multi-class:
    - Use sigmoid (not softmax) — independent per class
    - Use BCEWithLogitsLoss (not CrossEntropyLoss)
    - Threshold at 0.5 (or tuned threshold) for predictions
    """
    
    def __init__(self, model_name: str, 
                 num_labels: int,
                 threshold: float = 0.5):
        super().__init__()
        from transformers import AutoModel
        self.bert = AutoModel.from_pretrained(model_name)
        hidden_size = self.bert.config.hidden_size
        self.classifier = nn.Sequential(
            nn.Dropout(0.3),
            nn.Linear(hidden_size, num_labels)
        )
        self.threshold = threshold
    
    def forward(self, input_ids, attention_mask):
        outputs = self.bert(input_ids=input_ids, attention_mask=attention_mask)
        pooled = outputs.last_hidden_state[:, 0, :]
        return self.classifier(pooled)  # Raw logits (apply sigmoid later)
    
    def predict(self, logits: torch.Tensor) -> torch.Tensor:
        """Convert logits to binary predictions using threshold."""
        probs = torch.sigmoid(logits)
        return (probs >= self.threshold).int()
    
    @staticmethod
    def loss(logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        """Binary cross-entropy with logits — numerically stable."""
        return nn.functional.binary_cross_entropy_with_logits(
            logits, targets.float()
        )
```

---

## 2. Named Entity Recognition (NER)

### Conceptual Understanding

NER identifies and classifies **named entities** in text: persons, organizations, locations, dates, quantities, etc.

**BIO / BIOES Tagging Scheme:**
```
Text:  "Apple   CEO   Tim   Cook   is   in   San   Francisco"
BIO:   B-ORG   O     B-PER I-PER  O    O    B-LOC  I-LOC

B = Begin of entity
I = Inside entity
O = Outside (not an entity)
E = End (BIOES only)
S = Single token entity (BIOES only)
```

### Implementation

```python
from transformers import (
    AutoTokenizer, AutoModelForTokenClassification,
    pipeline as hf_pipeline
)
from torch.utils.data import Dataset
import torch


class NERDataset(Dataset):
    """
    Dataset for token classification (NER).
    Handles the tokenization-label alignment problem:
    
    Original: ["San", "Francisco"]  → [B-LOC, I-LOC]
    Tokenized: ["San", "Fr", "##an", "##cisco"] → ??
    
    Solution: Assign label to FIRST subword, -100 to rest
    (CrossEntropyLoss ignores -100 automatically)
    """
    
    def __init__(self, sentences: List[List[str]],
                 labels: List[List[str]],
                 tokenizer,
                 label2id: Dict[str, int],
                 max_length: int = 512):
        self.sentences = sentences
        self.labels = labels
        self.tokenizer = tokenizer
        self.label2id = label2id
        self.max_length = max_length
    
    def __len__(self):
        return len(self.sentences)
    
    def __getitem__(self, idx):
        words = self.sentences[idx]
        word_labels = self.labels[idx]
        
        tokenized = self.tokenizer(
            words,
            is_split_into_words=True,  # Input is already tokenized!
            max_length=self.max_length,
            padding='max_length',
            truncation=True,
            return_tensors='pt'
        )
        
        # Align labels with subword tokenization
        word_ids = tokenized.word_ids()
        aligned_labels = []
        previous_word_id = None
        
        for word_id in word_ids:
            if word_id is None:
                # Special tokens ([CLS], [SEP], padding)
                aligned_labels.append(-100)
            elif word_id != previous_word_id:
                # First subword of a word → assign actual label
                aligned_labels.append(self.label2id[word_labels[word_id]])
            else:
                # Subsequent subwords → assign -100 (ignored in loss)
                aligned_labels.append(-100)
            previous_word_id = word_id
        
        return {
            'input_ids': tokenized['input_ids'].squeeze(),
            'attention_mask': tokenized['attention_mask'].squeeze(),
            'labels': torch.tensor(aligned_labels, dtype=torch.long)
        }


class NERModel:
    """Production NER with post-processing for entity aggregation."""
    
    ENTITY_TYPES = ["PER", "ORG", "LOC", "DATE", "MONEY", "MISC"]
    
    def __init__(self, model_name: str = "dslim/bert-base-NER"):
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModelForTokenClassification.from_pretrained(model_name)
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.model.to(self.device)
        
        # Use HuggingFace pipeline for inference
        self.ner_pipeline = hf_pipeline(
            "ner",
            model=self.model,
            tokenizer=self.tokenizer,
            aggregation_strategy="simple",  # Merge B-/I- tokens
            device=0 if torch.cuda.is_available() else -1
        )
    
    def extract_entities(self, text: str) -> List[Dict]:
        """
        Extract named entities with positions.
        aggregation_strategy="simple" merges multi-token entities.
        """
        entities = self.ner_pipeline(text)
        
        # Normalize output format
        result = []
        for entity in entities:
            result.append({
                'entity': entity['entity_group'],  # e.g., "PER"
                'text': entity['word'],
                'score': round(entity['score'], 4),
                'start': entity['start'],
                'end': entity['end']
            })
        
        return result
    
    def extract_entity_dict(self, text: str) -> Dict[str, List[str]]:
        """Group entities by type."""
        entities = self.extract_entities(text)
        entity_dict = {etype: [] for etype in self.ENTITY_TYPES}
        
        for entity in entities:
            etype = entity['entity']
            if etype in entity_dict:
                entity_dict[etype].append(entity['text'])
        
        return {k: v for k, v in entity_dict.items() if v}


def ner_demo():
    """Quick NER demonstration."""
    ner = NERModel()
    
    texts = [
        "Apple CEO Tim Cook announced a new iPhone in San Francisco on Monday.",
        "OpenAI, founded in 2015, raised $10 billion from Microsoft.",
        "The European Central Bank in Frankfurt raised interest rates by 25 basis points.",
    ]
    
    for text in texts:
        print(f"\nText: {text}")
        entities = ner.extract_entities(text)
        for e in entities:
            print(f"  [{e['entity']:8}] '{e['text']}' ({e['score']:.3f})")
```

---

## 3. Part-of-Speech (POS) Tagging

### Conceptual Understanding

POS tagging assigns grammatical categories (noun, verb, adjective, etc.) to each word. It's a prerequisite for parsing and enables downstream tasks like:
- Information extraction
- Coreference resolution
- Text normalization

**Universal POS Tags (UPOS):**
```
NOUN, VERB, ADJ, ADV, PRON, DET, ADP, NUM, CONJ, INTJ, PUNCT, SYM, X
```

### Implementation

```python
import spacy


def pos_tagging_demo():
    """
    SpaCy POS tagging — production-grade, fast, accurate.
    """
    nlp = spacy.load("en_core_web_sm")
    
    text = "Apple's CEO Tim Cook announced record quarterly earnings yesterday."
    doc = nlp(text)
    
    print(f"{'Token':<15} {'POS (Coarse)':<15} {'POS (Fine)':<15} {'Dependency':<15} {'Head'}")
    print("-" * 75)
    for token in doc:
        print(f"{token.text:<15} {token.pos_:<15} {token.tag_:<15} "
              f"{token.dep_:<15} {token.head.text}")
    
    # Sentence chunking (noun phrase extraction)
    print("\nNoun Phrases:")
    for chunk in doc.noun_chunks:
        print(f"  '{chunk.text}' — root: {chunk.root.text} ({chunk.root.dep_})")
    
    return doc


def dependency_parsing_demo():
    """
    Dependency parsing — how tokens relate syntactically.
    """
    nlp = spacy.load("en_core_web_sm")
    text = "The quick brown fox jumps over the lazy dog"
    doc = nlp(text)
    
    print("Dependency Parse:")
    for token in doc:
        children = [child.text for child in token.children]
        print(f"  {token.text:<12} ← {token.dep_:<15} ← {token.head.text} "
              f"| children: {children}")
```

---

## 4. Question Answering (QA)

### Two Main Paradigms

```
Extractive QA:
  Answer is a SPAN from the context.
  "What is the capital of France?" → "Paris" (word from passage)
  Model: BERT fine-tuned to predict start/end positions

Abstractive (Generative) QA:
  Answer is GENERATED by the model (may not be in the context).
  Uses T5, GPT, or RAG
```

### Extractive QA Implementation

```python
from transformers import AutoTokenizer, AutoModelForQuestionAnswering
import torch


class ExtractiveQAModel:
    """
    BERT/RoBERTa for extractive question answering.
    Predicts start and end token positions of the answer span.
    """
    
    def __init__(self, model_name: str = "deepset/roberta-base-squad2"):
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModelForQuestionAnswering.from_pretrained(model_name)
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.model.to(self.device)
        self.model.eval()
    
    def answer(self, question: str, context: str,
               max_answer_length: int = 100,
               n_best: int = 3) -> List[Dict]:
        """
        Find answer span in context.
        Returns top-n candidate answers with scores.
        """
        inputs = self.tokenizer(
            question,
            context,
            max_length=512,
            truncation=True,
            stride=128,          # Overlapping windows for long contexts
            return_overflowing_tokens=True,  # Handle long contexts
            return_offsets_mapping=True,
            padding=True,
            return_tensors="pt"
        )
        
        # Remove fields not needed by the model
        offset_mapping = inputs.pop("offset_mapping")
        sample_map = inputs.pop("overflow_to_sample_mapping", None)
        
        inputs = {k: v.to(self.device) for k, v in inputs.items()}
        
        with torch.no_grad():
            outputs = self.model(**inputs)
        
        start_logits = outputs.start_logits.cpu().numpy()
        end_logits = outputs.end_logits.cpu().numpy()
        
        # Decode best answer
        answers = []
        for i in range(len(start_logits)):
            # Find best start + end pair
            start_idx = int(start_logits[i].argmax())
            end_idx = int(end_logits[i].argmax())
            
            if end_idx < start_idx:
                continue
            if end_idx - start_idx > max_answer_length:
                continue
            
            # Map token positions back to original text
            offsets = offset_mapping[i]
            start_char = offsets[start_idx][0]
            end_char = offsets[end_idx][1]
            answer_text = context[start_char:end_char]
            
            score = (float(start_logits[i][start_idx]) + 
                    float(end_logits[i][end_idx]))
            
            answers.append({
                "answer": answer_text,
                "start": int(start_char),
                "end": int(end_char),
                "score": score
            })
        
        return sorted(answers, key=lambda x: -x['score'])[:n_best]


# ── Retrieval-Augmented Generation (RAG) ────────────────────
class SimpleRAG:
    """
    Retrieval-Augmented Generation.
    
    Pipeline:
    1. Build knowledge base (documents)
    2. Index with dense embeddings
    3. At query time:
       a. Embed query
       b. Retrieve top-k relevant documents
       c. Generate answer conditioned on retrieved docs + query
    
    Solves: LLM hallucination, stale knowledge, domain-specific info
    """
    
    def __init__(self, retriever_model: str = "all-MiniLM-L6-v2",
                 generator_model: str = "deepset/roberta-base-squad2"):
        from sentence_transformers import SentenceTransformer
        from sklearn.metrics.pairwise import cosine_similarity
        
        self.encoder = SentenceTransformer(retriever_model)
        self.qa_model = ExtractiveQAModel(generator_model)
        
        self.documents = []
        self.doc_embeddings = None
    
    def index(self, documents: List[str]):
        """Build searchable index from documents."""
        self.documents = documents
        self.doc_embeddings = self.encoder.encode(
            documents, normalize_embeddings=True, show_progress_bar=True
        )
        print(f"Indexed {len(documents)} documents")
    
    def retrieve(self, query: str, top_k: int = 3) -> List[Tuple[str, float]]:
        """Find most relevant documents for a query."""
        from sklearn.metrics.pairwise import cosine_similarity
        
        query_emb = self.encoder.encode(
            [query], normalize_embeddings=True
        )
        scores = cosine_similarity(query_emb, self.doc_embeddings)[0]
        ranked = sorted(enumerate(scores), key=lambda x: -x[1])
        
        return [(self.documents[i], float(s)) for i, s in ranked[:top_k]]
    
    def answer(self, question: str, top_k: int = 3) -> Dict:
        """Full RAG pipeline: retrieve → generate answer."""
        # Step 1: Retrieve relevant context
        retrieved = self.retrieve(question, top_k=top_k)
        context = " ".join([doc for doc, _ in retrieved])
        
        # Step 2: Extract answer from retrieved context
        answers = self.qa_model.answer(question, context, n_best=1)
        
        return {
            "question": question,
            "answer": answers[0]["answer"] if answers else "No answer found",
            "confidence": answers[0]["score"] if answers else 0,
            "retrieved_docs": retrieved
        }
```

---

## 5. Text Summarization

### Two Approaches

```
Extractive Summarization:
  Select most important sentences from the original text.
  Pro: Factually accurate (uses original words)
  Con: Disconnected, unnatural reading

Abstractive Summarization:
  Generate new sentences that capture the meaning.
  Pro: Natural, concise, can paraphrase
  Con: May hallucinate or distort facts
```

### Implementation

```python
from transformers import pipeline, AutoModelForSeq2SeqLM, AutoTokenizer
import re


class TextSummarizer:
    """
    Production summarization supporting multiple strategies.
    """
    
    def __init__(self, model_name: str = "facebook/bart-large-cnn",
                 device: int = -1):
        """
        Models:
        - 'facebook/bart-large-cnn': Best general summarization
        - 'google/pegasus-xsum': Best for extreme summarization
        - 'facebook/bart-large-xsum': Shorter, more abstractive
        - 'sshleifer/distilbart-cnn-12-6': Faster distilled version
        """
        self.summarizer = pipeline(
            "summarization",
            model=model_name,
            device=device
        )
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
    
    def summarize(self, text: str,
                  max_length: int = 150,
                  min_length: int = 40,
                  num_beams: int = 4,
                  length_penalty: float = 2.0,
                  no_repeat_ngram_size: int = 3) -> str:
        """
        Args:
            max_length: Maximum summary length in tokens
            min_length: Minimum summary length in tokens
            num_beams: Beam search width (higher = better quality, slower)
            length_penalty: > 1.0 encourages longer summaries
            no_repeat_ngram_size: Prevents repetition
        """
        # Handle long documents with chunking
        token_count = len(self.tokenizer(text)['input_ids'])
        
        if token_count > 1024:
            return self._chunk_and_summarize(text, max_length, min_length)
        
        result = self.summarizer(
            text,
            max_length=max_length,
            min_length=min_length,
            num_beams=num_beams,
            length_penalty=length_penalty,
            no_repeat_ngram_size=no_repeat_ngram_size,
            early_stopping=True
        )
        return result[0]['summary_text']
    
    def _chunk_and_summarize(self, text: str, 
                              max_length: int,
                              min_length: int,
                              chunk_size: int = 800) -> str:
        """
        Hierarchical summarization for long documents.
        1. Split into chunks
        2. Summarize each chunk
        3. Summarize the summaries
        """
        # Split into sentences
        sentences = re.split(r'(?<=[.!?])\s+', text)
        
        # Group into chunks
        chunks = []
        current_chunk = []
        current_length = 0
        
        for sent in sentences:
            sent_tokens = len(self.tokenizer(sent)['input_ids'])
            if current_length + sent_tokens > chunk_size and current_chunk:
                chunks.append(' '.join(current_chunk))
                current_chunk = [sent]
                current_length = sent_tokens
            else:
                current_chunk.append(sent)
                current_length += sent_tokens
        
        if current_chunk:
            chunks.append(' '.join(current_chunk))
        
        # Summarize each chunk
        chunk_summaries = [
            self.summarizer(chunk, max_length=150, min_length=30)[0]['summary_text']
            for chunk in chunks
        ]
        
        # Summarize the summaries
        combined = ' '.join(chunk_summaries)
        final_summary = self.summarizer(
            combined, max_length=max_length, min_length=min_length
        )[0]['summary_text']
        
        return final_summary
    
    def extractive_summarize(self, text: str, 
                              num_sentences: int = 3) -> str:
        """
        Simple extractive summarization using sentence scoring.
        No model needed — pure statistical approach.
        """
        from sklearn.feature_extraction.text import TfidfVectorizer
        from sklearn.metrics.pairwise import cosine_similarity
        
        sentences = re.split(r'(?<=[.!?])\s+', text)
        if len(sentences) <= num_sentences:
            return text
        
        # TF-IDF vectors for each sentence
        vectorizer = TfidfVectorizer(stop_words='english')
        tfidf_matrix = vectorizer.fit_transform(sentences)
        
        # Sentence importance = average cosine similarity with document centroid
        centroid = tfidf_matrix.mean(axis=0)
        scores = cosine_similarity(tfidf_matrix, centroid).flatten()
        
        # Select top sentences (preserving original order)
        top_indices = sorted(
            np.argsort(scores)[-num_sentences:].tolist()
        )
        
        return ' '.join([sentences[i] for i in top_indices])
```

---

## 6. Machine Translation

### Implementation

```python
from transformers import MarianMTModel, MarianTokenizer
from sacrebleu.metrics import BLEU


class NeuralMachineTranslator:
    """
    Neural machine translation using MarianMT models.
    Supports 1000+ language pairs.
    
    Model naming: Helsinki-NLP/opus-mt-{src}-{tgt}
    Examples:
    - Helsinki-NLP/opus-mt-en-de  (English → German)
    - Helsinki-NLP/opus-mt-en-fr  (English → French)
    - Helsinki-NLP/opus-mt-mul-en (Multiple → English)
    """
    
    def __init__(self, src_lang: str = "en", tgt_lang: str = "de"):
        model_name = f"Helsinki-NLP/opus-mt-{src_lang}-{tgt_lang}"
        
        self.tokenizer = MarianTokenizer.from_pretrained(model_name)
        self.model = MarianMTModel.from_pretrained(model_name)
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.model.to(self.device)
        self.model.eval()
    
    def translate(self, texts: List[str],
                  num_beams: int = 5,
                  max_length: int = 512) -> List[str]:
        """
        Translate a list of texts.
        
        num_beams: Higher = better quality but slower
        Beam search is the standard for MT (vs greedy or sampling)
        """
        inputs = self.tokenizer(
            texts,
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=max_length
        ).to(self.device)
        
        with torch.no_grad():
            translated = self.model.generate(
                **inputs,
                num_beams=num_beams,
                max_new_tokens=max_length,
                early_stopping=True,
                no_repeat_ngram_size=3
            )
        
        return [
            self.tokenizer.decode(t, skip_special_tokens=True)
            for t in translated
        ]
    
    def compute_bleu(self, hypotheses: List[str], 
                     references: List[List[str]]) -> float:
        """
        Compute BLEU score for translation quality.
        BLEU: Bilingual Evaluation Understudy
        Range: 0-100. Higher = better.
        Human: ~50-60, Good system: 35-50, Poor: <20
        """
        bleu = BLEU()
        result = bleu.corpus_score(hypotheses, references)
        return result.score


def translation_demo():
    translator = NeuralMachineTranslator("en", "de")
    
    texts = [
        "Natural language processing is a fascinating field.",
        "Transformers have revolutionized NLP since 2017.",
        "Machine translation can now approach human quality."
    ]
    
    translations = translator.translate(texts)
    
    for src, tgt in zip(texts, translations):
        print(f"EN: {src}")
        print(f"DE: {tgt}\n")
```

---

## 7. Task Selection Guide

### When to Use Which Approach

```python
TASK_SELECTION_GUIDE = {
    "Text Classification": {
        "small_data (<1K)": "Classical ML + TF-IDF (SVM, LogReg)",
        "medium_data (1K-10K)": "Fine-tune DistilBERT/BERT",
        "large_data (>10K)": "Fine-tune RoBERTa or DeBERTa-v3",
        "zero_shot": "facebook/bart-large-mnli or gpt-4",
        "multilingual": "xlm-roberta-base"
    },
    "NER": {
        "general": "dslim/bert-base-NER",
        "medical": "d4data/biomedical-ner-all",
        "custom": "Fine-tune BERT with BIO labels",
        "fast": "spaCy en_core_web_sm"
    },
    "QA": {
        "extractive": "deepset/roberta-base-squad2",
        "abstractive": "T5 or GPT-4",
        "with_retrieval": "RAG (DPR + FiD or GPT)",
        "closed_book": "GPT-3.5/4 with prompting"
    },
    "Summarization": {
        "news": "facebook/bart-large-cnn",
        "extreme": "google/pegasus-xsum",
        "scientific": "allenai/led-base-16384",
        "multilingual": "facebook/mbart-large-cc25",
        "fast": "sshleifer/distilbart-cnn-12-6"
    },
    "Translation": {
        "all_pairs": "Helsinki-NLP/opus-mt-{src}-{tgt}",
        "high_quality": "facebook/m2m100_418M or NLLB",
        "multilingual": "Helsinki-NLP/opus-mt-mul-en"
    }
}
```

### Comparison: Task-Specific vs General Models

| Task | Specialized Model | General LLM | Trade-off |
|------|-----------------|-------------|---------|
| Classification | DistilBERT fine-tuned | GPT-4 (zero-shot) | Speed vs Flexibility |
| NER | bert-base-NER | GPT-4 (prompting) | Accuracy vs No training |
| Summarization | BART-CNN | GPT-3.5 | Focused vs General |
| Translation | MarianMT | GPT-4 | Speed+cost vs Quality |
| QA | RoBERTa-SQuAD | GPT-4 + RAG | Latency vs Knowledge |

---

## Quick Revision Summary

| Task | Input | Output | Key Model | Loss |
|------|-------|--------|-----------|------|
| **Classification** | Sequence | Single label | BERT + linear | CrossEntropy |
| **Multi-label** | Sequence | Binary vector | BERT + linear | BCE |
| **NER** | Sequence | Token labels | BERT + linear/CRF | CrossEntropy |
| **POS Tagging** | Sequence | Token labels | BERT/SpaCy | CrossEntropy |
| **Extractive QA** | Q + Context | Start/End pos | RoBERTa | 2× CrossEntropy |
| **Abstractive QA** | Q + (Context) | Generated text | T5/GPT | LM loss |
| **Summarization** | Long text | Short text | BART/Pegasus | LM loss |
| **Translation** | Source text | Target text | MarianMT/mBART | LM loss |

### Interview Flashpoints
1. **BIO vs BIOES tagging?** — BIO: simple, standard; BIOES: explicit entity end marker = easier boundary detection
2. **How to handle subword tokenization in NER?** — Label only the first subword of each word; use -100 for subsequent subwords (ignored by CrossEntropyLoss)
3. **BLEU score limitations?** — N-gram overlap metric; misses paraphrases, doesn't measure fluency; better alternatives: BERTScore, COMET
4. **Extractive vs Abstractive QA?** — Extractive: finds span (faithful); Abstractive: generates answer (may hallucinate)
5. **Why RAG over pure LLM for QA?** — Reduces hallucination, enables real-time knowledge, traceable sources
6. **Multi-class vs multi-label?** — Multi-class: mutually exclusive (one label); multi-label: can have multiple labels; different loss functions

---

*Next: [Module 09 — System Design](./09_system_design.md)*
