# Module 10 — Evaluation & Optimization

> **Prerequisites:** Module 08 (NLP Tasks)  
> **Leads to:** Production Readiness (Module 11)  
> **Interview Weight:** ⭐⭐⭐⭐⭐ (Critical for any ML role)

---

## Why Evaluation Matters

> "You cannot improve what you do not measure."

A model with 95% accuracy sounds great — until you realize the dataset is 95% one class. Proper evaluation requires understanding *which* metric to optimize, *when* it can be misleading, and *how* to diagnose failures.

---

## 1. Classification Metrics

### Confusion Matrix Foundation

```
                    Predicted
                  Positive  Negative
Actual  Positive │   TP   │   FN   │  ← Type II Error (missed positives)
        Negative │   FP   │   TN   │  ← Type I Error (false alarms)

TP = True Positive  (predicted +, actually +)
TN = True Negative  (predicted -, actually -)
FP = False Positive (predicted +, actually -)  ← False alarm
FN = False Negative (predicted -, actually +)  ← Miss
```

### Core Metrics

```
Accuracy  = (TP + TN) / (TP + TN + FP + FN)
            Problem: Misleading for imbalanced datasets

Precision = TP / (TP + FP)
            "Of all positive predictions, how many were correct?"
            High precision = few false alarms
            
Recall    = TP / (TP + FN)      [also called Sensitivity / TPR]
            "Of all actual positives, how many did we catch?"
            High recall = few missed cases

F1 Score  = 2 × (Precision × Recall) / (Precision + Recall)
            Harmonic mean — balances precision and recall
            
F-beta    = (1 + β²) × (P × R) / (β²P + R)
            β > 1: Recall more important (medical diagnosis)
            β < 1: Precision more important (spam filtering)

MCC       = (TP×TN - FP×FN) / sqrt((TP+FP)(TP+FN)(TN+FP)(TN+FN))
(Matthews) Handles imbalance well; range: [-1, +1]
```

### Precision-Recall Trade-off

```
High Recall + Low Precision:
  Catch almost all positives, but many false alarms
  Use when: Cancer screening, fraud detection (miss is costly)

High Precision + Low Recall:
  Almost every positive prediction is correct, but miss many
  Use when: Spam filter (FP = legitimate email in spam is worse)

The threshold controls this trade-off:
  Lower threshold → More positives predicted → ↑ Recall, ↓ Precision
  Higher threshold → Fewer positives predicted → ↓ Recall, ↑ Precision
```

### Implementation

```python
import numpy as np
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    classification_report, confusion_matrix, roc_auc_score,
    average_precision_score, matthews_corrcoef, roc_curve,
    precision_recall_curve
)
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from typing import List, Dict, Optional, Tuple


class ClassificationEvaluator:
    """
    Comprehensive classification evaluation suite.
    """
    
    def __init__(self, label_names: Optional[List[str]] = None):
        self.label_names = label_names
    
    def evaluate(self, y_true: np.ndarray, 
                 y_pred: np.ndarray,
                 y_prob: Optional[np.ndarray] = None) -> Dict:
        """
        Full evaluation report.
        
        Args:
            y_true: Ground truth labels
            y_pred: Predicted labels
            y_prob: Predicted probabilities (for AUC, AP)
        """
        is_binary = len(np.unique(y_true)) == 2
        
        metrics = {
            "accuracy": accuracy_score(y_true, y_pred),
            "precision_macro": precision_score(y_true, y_pred, average='macro', zero_division=0),
            "recall_macro": recall_score(y_true, y_pred, average='macro', zero_division=0),
            "f1_macro": f1_score(y_true, y_pred, average='macro', zero_division=0),
            "f1_weighted": f1_score(y_true, y_pred, average='weighted', zero_division=0),
            "mcc": matthews_corrcoef(y_true, y_pred),
        }
        
        if y_prob is not None:
            if is_binary:
                metrics["roc_auc"] = roc_auc_score(y_true, y_prob[:, 1])
                metrics["avg_precision"] = average_precision_score(
                    y_true, y_prob[:, 1]
                )
            else:
                metrics["roc_auc_ovr"] = roc_auc_score(
                    y_true, y_prob, multi_class='ovr', average='macro'
                )
        
        # Per-class metrics
        report = classification_report(
            y_true, y_pred,
            target_names=self.label_names,
            output_dict=True,
            zero_division=0
        )
        metrics["per_class"] = {
            k: v for k, v in report.items() 
            if k not in ('accuracy', 'macro avg', 'weighted avg')
        }
        
        return metrics
    
    def print_report(self, y_true: np.ndarray, y_pred: np.ndarray,
                     y_prob: Optional[np.ndarray] = None):
        """Human-readable evaluation output."""
        metrics = self.evaluate(y_true, y_pred, y_prob)
        
        print("=" * 50)
        print("EVALUATION REPORT")
        print("=" * 50)
        print(f"Accuracy:          {metrics['accuracy']:.4f}")
        print(f"Precision (macro): {metrics['precision_macro']:.4f}")
        print(f"Recall (macro):    {metrics['recall_macro']:.4f}")
        print(f"F1 (macro):        {metrics['f1_macro']:.4f}")
        print(f"F1 (weighted):     {metrics['f1_weighted']:.4f}")
        print(f"MCC:               {metrics['mcc']:.4f}")
        if 'roc_auc' in metrics:
            print(f"ROC-AUC:           {metrics['roc_auc']:.4f}")
        if 'avg_precision' in metrics:
            print(f"Avg Precision:     {metrics['avg_precision']:.4f}")
        
        print("\nPer-Class Report:")
        print(classification_report(y_true, y_pred, 
                                    target_names=self.label_names,
                                    zero_division=0))
        
        # Confusion matrix
        cm = confusion_matrix(y_true, y_pred)
        print("Confusion Matrix:")
        print(cm)
        
        return metrics
    
    def find_optimal_threshold(self, y_true: np.ndarray,
                               y_prob: np.ndarray,
                               metric: str = 'f1') -> Tuple[float, float]:
        """
        Find optimal decision threshold for binary classification.
        
        metric: 'f1' | 'precision' | 'recall' | 'balanced_accuracy'
        Default threshold (0.5) is rarely optimal!
        """
        thresholds = np.linspace(0.01, 0.99, 99)
        best_threshold = 0.5
        best_score = 0.0
        
        for threshold in thresholds:
            y_pred_t = (y_prob[:, 1] >= threshold).astype(int)
            
            if metric == 'f1':
                score = f1_score(y_true, y_pred_t, zero_division=0)
            elif metric == 'precision':
                score = precision_score(y_true, y_pred_t, zero_division=0)
            elif metric == 'recall':
                score = recall_score(y_true, y_pred_t, zero_division=0)
            
            if score > best_score:
                best_score = score
                best_threshold = threshold
        
        print(f"Optimal threshold for {metric}: {best_threshold:.3f} "
              f"(score={best_score:.4f})")
        return best_threshold, best_score
    
    def plot_curves(self, y_true: np.ndarray,
                    y_prob: np.ndarray,
                    save_path: str = None):
        """Plot ROC and Precision-Recall curves."""
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))
        
        # ROC Curve
        fpr, tpr, _ = roc_curve(y_true, y_prob[:, 1])
        auc = roc_auc_score(y_true, y_prob[:, 1])
        ax1.plot(fpr, tpr, 'b-', label=f'AUC = {auc:.3f}')
        ax1.plot([0, 1], [0, 1], 'k--', label='Random')
        ax1.set_xlabel('False Positive Rate')
        ax1.set_ylabel('True Positive Rate')
        ax1.set_title('ROC Curve')
        ax1.legend()
        
        # PR Curve
        precision, recall, _ = precision_recall_curve(y_true, y_prob[:, 1])
        ap = average_precision_score(y_true, y_prob[:, 1])
        ax2.plot(recall, precision, 'r-', label=f'AP = {ap:.3f}')
        ax2.set_xlabel('Recall')
        ax2.set_ylabel('Precision')
        ax2.set_title('Precision-Recall Curve')
        ax2.legend()
        
        plt.tight_layout()
        if save_path:
            plt.savefig(save_path, dpi=150)
        plt.show()
```

### Metrics Selection Guide

| Scenario | Best Metric | Why |
|----------|------------|-----|
| Balanced dataset | F1 macro or Accuracy | Both work well |
| Imbalanced dataset | F1 weighted or MCC | Accuracy is misleading |
| Medical diagnosis | Recall (sensitivity) | Missing positives is catastrophic |
| Spam filter | Precision | Blocking legitimate email is costly |
| Fraud detection | F2 (β=2) or Recall | Missing fraud is worse than false alarm |
| Ranking/retrieval | MAP, NDCG | Order matters |
| Multi-label | Micro-F1 or LRAP | Multiple correct labels |

---

## 2. Generation Metrics

### BLEU Score

```
BLEU (Bilingual Evaluation Understudy):
  Measures n-gram precision between hypothesis and references.
  
  BLEU = BP × exp(Σᵢ wᵢ log pᵢ)
  
  Where:
  - pᵢ = n-gram precision for n=1,2,3,4
  - wᵢ = weights (usually uniform: 0.25 each)
  - BP = Brevity Penalty (penalizes short outputs)
  
  BP = 1 if len(hyp) > len(ref)
       exp(1 - len(ref)/len(hyp)) otherwise

  BLEU-4 ranges:
  < 10:  Almost useless
  10-19: Hard to understand
  20-29: Understandable with effort
  30-49: Good (competitive with human quality in some domains)
  50-59: High quality
  > 60:  Near human quality
```

### ROUGE Score

```
ROUGE (Recall-Oriented Understudy for Gisting Evaluation):
  Used primarily for SUMMARIZATION.
  
  ROUGE-N:  N-gram overlap between hypothesis and reference
  ROUGE-L:  Longest Common Subsequence (captures order)
  ROUGE-S:  Skip-bigram overlap
  
  ROUGE-1 F1 = 2 × (precision × recall) / (precision + recall)
  
  Precision = overlap_unigrams / hypothesis_unigrams
  Recall    = overlap_unigrams / reference_unigrams
```

### BERTScore

```
BERTScore (Zhang et al., 2020):
  Use BERT embeddings to compute semantic similarity.
  
  Unlike BLEU/ROUGE, captures paraphrases!
  "The cat sat" vs "The feline rested" → BLEU≈0, BERTScore≈0.85
  
  P_BERT = mean_max similarity of hypothesis tokens to reference
  R_BERT = mean_max similarity of reference tokens to hypothesis
  F_BERT = 2PR/(P+R)
```

### Implementation

```python
from nltk.translate.bleu_score import sentence_bleu, corpus_bleu, SmoothingFunction
from rouge_score import rouge_scorer
import evaluate  # HuggingFace evaluate library


class GenerationEvaluator:
    """
    Evaluate text generation quality with multiple metrics.
    """
    
    def __init__(self):
        self.rouge = rouge_scorer.RougeScorer(
            ['rouge1', 'rouge2', 'rougeL'], use_stemmer=True
        )
        self.smoothing = SmoothingFunction().method4
    
    def compute_bleu(self, hypotheses: List[str],
                     references: List[List[str]],
                     n_gram: int = 4) -> Dict:
        """
        Compute corpus-level BLEU score.
        
        Args:
            hypotheses: Generated texts
            references: List of reference lists (multiple refs allowed)
        """
        # Tokenize
        hyp_tokens = [h.lower().split() for h in hypotheses]
        ref_tokens = [[r.lower().split() for r in refs] 
                      for refs in references]
        
        # Corpus BLEU (more reliable than averaging sentence BLEU)
        weights = tuple([1.0 / n_gram] * n_gram)
        corpus_score = corpus_bleu(
            ref_tokens, hyp_tokens,
            weights=weights,
            smoothing_function=self.smoothing
        )
        
        # Individual sentence BLEU
        sentence_scores = [
            sentence_bleu(refs, hyp, weights=weights,
                         smoothing_function=self.smoothing)
            for hyp, refs in zip(hyp_tokens, ref_tokens)
        ]
        
        return {
            f"bleu_{n_gram}": corpus_score * 100,
            "avg_sentence_bleu": np.mean(sentence_scores) * 100,
            "std_sentence_bleu": np.std(sentence_scores) * 100
        }
    
    def compute_rouge(self, hypotheses: List[str],
                      references: List[str]) -> Dict:
        """Compute ROUGE-1, ROUGE-2, ROUGE-L scores."""
        all_scores = {"rouge1": [], "rouge2": [], "rougeL": []}
        
        for hyp, ref in zip(hypotheses, references):
            scores = self.rouge.score(ref, hyp)
            for metric, score in scores.items():
                all_scores[metric].append(score.fmeasure)
        
        return {
            metric: {
                "mean": np.mean(scores) * 100,
                "std": np.std(scores) * 100
            }
            for metric, scores in all_scores.items()
        }
    
    def compute_bertscore(self, hypotheses: List[str],
                          references: List[str],
                          model_type: str = "bert-base-uncased") -> Dict:
        """
        Compute BERTScore using HuggingFace evaluate.
        Requires: pip install evaluate bert-score
        """
        bertscore = evaluate.load("bertscore")
        results = bertscore.compute(
            predictions=hypotheses,
            references=references,
            model_type=model_type
        )
        return {
            "bertscore_precision": np.mean(results['precision']) * 100,
            "bertscore_recall": np.mean(results['recall']) * 100,
            "bertscore_f1": np.mean(results['f1']) * 100
        }
    
    def compute_perplexity(self, texts: List[str],
                            model, tokenizer,
                            device: str = 'cpu') -> float:
        """
        Perplexity: How "surprised" is the model by the text?
        
        PPL = exp(-1/N × Σ log P(wᵢ | w₁,...,wᵢ₋₁))
        
        Lower = better (model assigns higher probability to correct sequences)
        Random LM: very high (e.g., 1000)
        Good LM:   < 50 for standard text
        Human:     ~30-70 depending on domain
        """
        import torch
        
        model.eval()
        total_loss = 0.0
        total_tokens = 0
        
        for text in texts:
            inputs = tokenizer(text, return_tensors='pt').to(device)
            input_ids = inputs['input_ids']
            
            with torch.no_grad():
                outputs = model(**inputs, labels=input_ids)
            
            # Loss is already mean NLL over tokens
            total_loss += outputs.loss.item() * input_ids.size(1)
            total_tokens += input_ids.size(1)
        
        avg_loss = total_loss / total_tokens
        perplexity = np.exp(avg_loss)
        return float(perplexity)
    
    def evaluate_all(self, hypotheses: List[str],
                     references: List[str]) -> Dict:
        """Run all metrics and return unified report."""
        print("Computing BLEU...")
        bleu = self.compute_bleu(hypotheses, [[r] for r in references])
        
        print("Computing ROUGE...")
        rouge = self.compute_rouge(hypotheses, references)
        
        results = {**bleu, **rouge}
        
        print("\n=== Generation Evaluation Report ===")
        print(f"BLEU-4:   {results.get('bleu_4', 0):.2f}")
        print(f"ROUGE-1:  {results['rouge1']['mean']:.2f}")
        print(f"ROUGE-2:  {results['rouge2']['mean']:.2f}")
        print(f"ROUGE-L:  {results['rougeL']['mean']:.2f}")
        
        return results


# ── NER Evaluation ────────────────────────────────────────────
class NEREntityEvaluator:
    """
    Sequence labeling evaluation (strict entity matching).
    
    Three evaluation modes:
    1. Token-level: F1 on individual tokens (lenient)
    2. Entity-level exact: Both boundary and type must match (strict)
    3. Entity-level partial: Partial overlap counted (moderate)
    """
    
    def entity_level_f1(self, true_entities: List[List[Tuple]],
                         pred_entities: List[List[Tuple]]) -> Dict:
        """
        Strict entity-level evaluation.
        
        true_entities: [[(start, end, type), ...], ...]
        pred_entities: same format
        """
        tp = fp = fn = 0
        
        for true_ents, pred_ents in zip(true_entities, pred_entities):
            true_set = set(true_ents)
            pred_set = set(pred_ents)
            
            tp += len(true_set & pred_set)
            fp += len(pred_set - true_set)
            fn += len(true_set - pred_set)
        
        precision = tp / (tp + fp) if (tp + fp) > 0 else 0
        recall = tp / (tp + fn) if (tp + fn) > 0 else 0
        f1 = 2 * precision * recall / (precision + recall) \
             if (precision + recall) > 0 else 0
        
        return {"precision": precision, "recall": recall, "f1": f1,
                "tp": tp, "fp": fp, "fn": fn}
```

---

## 3. Error Analysis

### Systematic Error Analysis Framework

```python
class ErrorAnalyzer:
    """
    Systematic error analysis for NLP models.
    
    Error analysis steps:
    1. Identify error patterns (not just count errors)
    2. Slice by meta-features (length, domain, entity type)
    3. Identify worst-performing categories
    4. Root cause analysis
    5. Prioritize fixes
    """
    
    def __init__(self, label_names: Optional[List[str]] = None):
        self.label_names = label_names
    
    def find_error_patterns(self, texts: List[str],
                            y_true: np.ndarray,
                            y_pred: np.ndarray,
                            y_prob: np.ndarray = None) -> Dict:
        """
        Categorize and analyze prediction errors.
        """
        errors = []
        
        for i, (text, true, pred) in enumerate(zip(texts, y_true, y_pred)):
            if true != pred:
                error = {
                    "index": i,
                    "text": text,
                    "text_length": len(text.split()),
                    "true_label": self.label_names[true] if self.label_names else true,
                    "pred_label": self.label_names[pred] if self.label_names else pred,
                    "error_type": f"{true}→{pred}",
                }
                
                if y_prob is not None:
                    error["confidence"] = float(y_prob[i].max())
                    error["true_label_prob"] = float(y_prob[i][true])
                
                errors.append(error)
        
        # Analyze patterns
        analysis = {
            "total_errors": len(errors),
            "error_rate": len(errors) / len(texts),
        }
        
        # Error type distribution
        from collections import Counter
        error_types = Counter(e["error_type"] for e in errors)
        analysis["error_type_distribution"] = dict(error_types.most_common(10))
        
        # Length analysis (are errors correlated with text length?)
        error_lengths = [e["text_length"] for e in errors]
        correct_lengths = [len(t.split()) for t, tp, pp 
                          in zip(texts, y_true, y_pred) if tp == pp]
        
        analysis["avg_error_length"] = np.mean(error_lengths) if error_lengths else 0
        analysis["avg_correct_length"] = np.mean(correct_lengths) if correct_lengths else 0
        
        # High-confidence errors (model is confidently wrong — dangerous!)
        if y_prob is not None:
            high_conf_errors = [e for e in errors if e.get("confidence", 0) > 0.9]
            analysis["high_confidence_errors"] = len(high_conf_errors)
            analysis["high_conf_error_examples"] = high_conf_errors[:5]
        
        # Sort errors by confidence (worst first)
        errors.sort(key=lambda e: -e.get("confidence", 0))
        analysis["worst_errors"] = errors[:10]
        
        return analysis
    
    def slice_analysis(self, texts: List[str],
                       y_true: np.ndarray,
                       y_pred: np.ndarray,
                       slice_fn) -> Dict:
        """
        Evaluate model performance on different data slices.
        
        Example slice_fn: lambda text: "short" if len(text.split()) < 10 else "long"
        
        Reveals: Does the model perform worse on short texts?
                 On specific topics? On certain writing styles?
        """
        slices = {}
        
        for i, (text, true, pred) in enumerate(zip(texts, y_true, y_pred)):
            slice_key = slice_fn(text)
            if slice_key not in slices:
                slices[slice_key] = {"true": [], "pred": []}
            slices[slice_key]["true"].append(true)
            slices[slice_key]["pred"].append(pred)
        
        results = {}
        for slice_key, data in slices.items():
            true_arr = np.array(data["true"])
            pred_arr = np.array(data["pred"])
            results[slice_key] = {
                "count": len(true_arr),
                "accuracy": accuracy_score(true_arr, pred_arr),
                "f1": f1_score(true_arr, pred_arr, average='macro', zero_division=0)
            }
        
        # Print slice comparison
        print(f"\n{'Slice':<20} {'Count':>8} {'Accuracy':>10} {'F1 Macro':>10}")
        print("-" * 52)
        for key, metrics in sorted(results.items(), key=lambda x: -x[1]['count']):
            print(f"{key:<20} {metrics['count']:>8} "
                  f"{metrics['accuracy']:>10.4f} {metrics['f1']:>10.4f}")
        
        return results
    
    def calibration_analysis(self, y_true: np.ndarray,
                              y_prob: np.ndarray,
                              n_bins: int = 10) -> Dict:
        """
        Analyze model calibration.
        
        A well-calibrated model: when it says 80% confident, 
        it should be right ~80% of the time.
        
        Poor calibration is common in fine-tuned transformers!
        Fix with: Temperature scaling, Platt scaling
        """
        bin_boundaries = np.linspace(0, 1, n_bins + 1)
        bin_lowers = bin_boundaries[:-1]
        bin_uppers = bin_boundaries[1:]
        
        max_probs = y_prob.max(axis=1)
        pred_labels = y_prob.argmax(axis=1)
        correct = (pred_labels == y_true)
        
        calibration_data = []
        ece = 0.0  # Expected Calibration Error
        
        for lower, upper in zip(bin_lowers, bin_uppers):
            in_bin = (max_probs >= lower) & (max_probs < upper)
            prop_in_bin = in_bin.mean()
            
            if prop_in_bin > 0:
                accuracy_in_bin = correct[in_bin].mean()
                avg_confidence_in_bin = max_probs[in_bin].mean()
                ece += np.abs(accuracy_in_bin - avg_confidence_in_bin) * prop_in_bin
                
                calibration_data.append({
                    "confidence_range": f"[{lower:.1f}, {upper:.1f})",
                    "accuracy": accuracy_in_bin,
                    "avg_confidence": avg_confidence_in_bin,
                    "count": in_bin.sum()
                })
        
        print(f"\nExpected Calibration Error (ECE): {ece:.4f}")
        print(f"(0 = perfectly calibrated, >0.1 = poorly calibrated)\n")
        
        print(f"{'Conf. Range':<20} {'Accuracy':>10} {'Avg Conf':>10} {'Count':>8}")
        print("-" * 50)
        for d in calibration_data:
            print(f"{d['confidence_range']:<20} {d['accuracy']:>10.4f} "
                  f"{d['avg_confidence']:>10.4f} {d['count']:>8}")
        
        return {"ece": ece, "bins": calibration_data}
```

---

## 4. Hyperparameter Tuning

```python
from typing import Callable, Dict, Any
import optuna
import numpy as np


class HyperparameterOptimizer:
    """
    Principled hyperparameter tuning with Optuna.
    
    Key HP for NLP fine-tuning:
    1. Learning rate (most impactful)
    2. Batch size
    3. Number of epochs
    4. Warmup ratio
    5. Weight decay
    6. Dropout rate
    7. Max sequence length
    """
    
    def __init__(self, train_fn: Callable,
                 eval_fn: Callable,
                 direction: str = "maximize",
                 metric: str = "f1"):
        self.train_fn = train_fn
        self.eval_fn = eval_fn
        self.direction = direction
        self.metric = metric
    
    def objective(self, trial: optuna.Trial) -> float:
        """
        Optuna objective function.
        Suggests hyperparameters and evaluates them.
        """
        params = {
            # Learning rate: log-scale search (most important)
            "learning_rate": trial.suggest_float(
                "learning_rate", 1e-6, 1e-4, log=True
            ),
            # Batch size: powers of 2
            "batch_size": trial.suggest_categorical(
                "batch_size", [8, 16, 32, 64]
            ),
            # Training epochs
            "num_epochs": trial.suggest_int("num_epochs", 2, 8),
            # Warmup
            "warmup_ratio": trial.suggest_float("warmup_ratio", 0.0, 0.15),
            # Regularization
            "weight_decay": trial.suggest_float(
                "weight_decay", 1e-5, 0.1, log=True
            ),
            "dropout": trial.suggest_float("dropout", 0.0, 0.5),
            # Architecture
            "max_length": trial.suggest_categorical(
                "max_length", [64, 128, 256, 512]
            ),
        }
        
        # Train model
        model = self.train_fn(**params)
        
        # Evaluate
        metrics = self.eval_fn(model)
        return metrics[self.metric]
    
    def optimize(self, n_trials: int = 50,
                 n_jobs: int = 1,
                 timeout: int = 3600) -> Dict:
        """
        Run hyperparameter optimization.
        
        Optuna uses Bayesian optimization (TPE) — much more efficient
        than grid search or random search.
        
        n_trials: Number of configurations to try
        timeout:  Maximum seconds to run
        """
        study = optuna.create_study(
            direction=self.direction,
            sampler=optuna.samplers.TPESampler(seed=42),
            pruner=optuna.pruners.MedianPruner(n_warmup_steps=5)
        )
        
        study.optimize(
            self.objective,
            n_trials=n_trials,
            n_jobs=n_jobs,
            timeout=timeout,
            show_progress_bar=True
        )
        
        print(f"\nBest trial: {study.best_trial.number}")
        print(f"Best {self.metric}: {study.best_value:.4f}")
        print(f"Best params: {study.best_params}")
        
        return {
            "best_params": study.best_params,
            "best_value": study.best_value,
            "study": study
        }
    
    @staticmethod
    def print_hp_importance(study: optuna.Study):
        """Which hyperparameters had the most impact?"""
        importance = optuna.importance.get_param_importances(study)
        print("\nHyperparameter Importance:")
        for param, imp in sorted(importance.items(), key=lambda x: -x[1]):
            bar = "█" * int(imp * 30)
            print(f"  {param:<20} {bar} {imp:.3f}")
```

---

## 5. Bias, Fairness & Ethical Evaluation

### Bias Types in NLP

```
1. Historical Bias: Training data reflects historical inequities
   Example: Word embeddings associate "nurse" with female, "doctor" with male

2. Representation Bias: Certain groups are underrepresented
   Example: ASR systems perform worse on African American English

3. Measurement Bias: Labels reflect biased human judgments
   Example: Toxicity classifiers label African American dialect as toxic

4. Aggregation Bias: One model for all groups ignores subgroup differences
   Example: Medical NLP trained on Western literature fails globally

5. Amplification Bias: Model amplifies existing biases in training data
```

### Implementation

```python
class FairnessEvaluator:
    """
    Evaluate model fairness across demographic groups.
    
    Key fairness metrics:
    - Demographic Parity: Equal positive rate across groups
    - Equalized Odds: Equal TPR and FPR across groups
    - Individual Fairness: Similar individuals get similar predictions
    """
    
    def group_fairness_metrics(self, 
                                y_true: np.ndarray,
                                y_pred: np.ndarray,
                                group_labels: np.ndarray) -> Dict:
        """
        Compute fairness metrics across groups.
        
        Returns disparities between groups — highlight
        where model treats groups differently.
        """
        groups = np.unique(group_labels)
        metrics_by_group = {}
        
        for group in groups:
            mask = (group_labels == group)
            g_true = y_true[mask]
            g_pred = y_pred[mask]
            
            metrics_by_group[group] = {
                "count": int(mask.sum()),
                "accuracy": accuracy_score(g_true, g_pred),
                "f1": f1_score(g_true, g_pred, average='macro', zero_division=0),
                "positive_rate": float(g_pred.mean()),  # For demographic parity
                "tpr": float(recall_score(g_true, g_pred, zero_division=0)),
            }
        
        # Compute disparities between groups
        accs = [m["accuracy"] for m in metrics_by_group.values()]
        tprs = [m["tpr"] for m in metrics_by_group.values()]
        pos_rates = [m["positive_rate"] for m in metrics_by_group.values()]
        
        disparities = {
            "max_accuracy_gap": max(accs) - min(accs),
            "max_tpr_gap": max(tprs) - min(tprs),
            "max_positive_rate_gap": max(pos_rates) - min(pos_rates),
        }
        
        print("\n=== FAIRNESS ANALYSIS ===")
        print(f"\n{'Group':<15} {'Count':>8} {'Accuracy':>10} "
              f"{'F1':>8} {'Pos Rate':>10} {'TPR':>8}")
        print("-" * 60)
        for group, metrics in metrics_by_group.items():
            print(f"{str(group):<15} {metrics['count']:>8} "
                  f"{metrics['accuracy']:>10.4f} {metrics['f1']:>8.4f} "
                  f"{metrics['positive_rate']:>10.4f} {metrics['tpr']:>8.4f}")
        
        print(f"\nDisparities:")
        print(f"  Accuracy gap:     {disparities['max_accuracy_gap']:.4f}", 
              "⚠️ CONCERNING" if disparities['max_accuracy_gap'] > 0.05 else "✓ OK")
        print(f"  TPR gap:          {disparities['max_tpr_gap']:.4f}",
              "⚠️ CONCERNING" if disparities['max_tpr_gap'] > 0.05 else "✓ OK")
        print(f"  Pos. Rate gap:    {disparities['max_positive_rate_gap']:.4f}",
              "⚠️ CONCERNING" if disparities['max_positive_rate_gap'] > 0.05 else "✓ OK")
        
        return {"by_group": metrics_by_group, "disparities": disparities}
    
    def embedding_bias_test(self, model, tokenizer,
                            target_words: List[str],
                            attribute_words_a: List[str],
                            attribute_words_b: List[str]) -> float:
        """
        WEAT (Word Embedding Association Test).
        
        Measures bias: How associated are target concepts 
        with two sets of attribute words?
        
        Example:
          target_words: ["doctor", "engineer", "programmer"]
          attribute_a: ["he", "him", "man", "male"]  
          attribute_b: ["she", "her", "woman", "female"]
        
        Positive WEAT score: target_words more associated with A
        Negative WEAT score: target_words more associated with B
        Zero: No bias
        """
        def get_embedding(word: str) -> np.ndarray:
            inputs = tokenizer(word, return_tensors='pt')
            with torch.no_grad():
                outputs = model(**inputs)
            return outputs.last_hidden_state[0, 1, :].numpy()  # Skip [CLS]
        
        def cosine_sim(a: np.ndarray, b: np.ndarray) -> float:
            return float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-10))
        
        # Compute embeddings
        target_embs = [get_embedding(w) for w in target_words]
        attr_a_embs = [get_embedding(w) for w in attribute_words_a]
        attr_b_embs = [get_embedding(w) for w in attribute_words_b]
        
        # Association: cosine similarity to attribute set
        def association(target_emb, attr_embs):
            return np.mean([cosine_sim(target_emb, a) for a in attr_embs])
        
        # WEAT effect size
        diffs = [
            association(t, attr_a_embs) - association(t, attr_b_embs)
            for t in target_embs
        ]
        
        effect_size = np.mean(diffs) / (np.std(diffs) + 1e-10)
        
        print(f"WEAT Effect Size: {effect_size:.3f}")
        print("  > 0: More associated with A (group_a_words)")
        print("  < 0: More associated with B (group_b_words)")
        print("  ≈ 0: No strong bias detected")
        
        return effect_size
```

---

## 6. LLM Evaluation — Architect Level

### LLM-as-Judge (G-Eval Framework)

```python
from typing import List, Dict, Optional
import re
import numpy as np


class GEvalJudge:
    """
    G-Eval: NLG Evaluation using GPT-4 with Chain-of-Thought.
    Liu et al., 2023.
    
    Why LLM-as-Judge over BLEU/ROUGE:
    - Captures semantic quality (paraphrases, coherence, factuality)
    - Correlates 0.8+ with human judgments (BLEU correlates ~0.4)
    - Works without reference answers (reference-free evaluation)
    
    Bias risks to mitigate:
    - Verbosity bias: Longer responses preferred
    - Self-preference bias: GPT-4 prefers GPT-4 outputs
    - Positional bias: First option preferred in pairwise
    
    Mitigations:
    - Score with multiple prompts, average
    - Swap order in pairwise comparisons, check consistency
    - Normalize scores by length
    """
    
    COHERENCE_PROMPT = """You are evaluating the coherence of an AI-generated response.

Coherence: The quality of all sentences fitting together in a natural and logical way.

Evaluation Steps:
1. Read the source document carefully.
2. Read the AI response.
3. Think step by step about whether the response is well-structured and flows logically.
4. Rate the coherence on a scale of 1 (completely incoherent) to 5 (perfectly coherent).

Source: {source}
Response: {response}

Evaluation (explain reasoning first, then give score 1-5):"""

    FAITHFULNESS_PROMPT = """You are evaluating whether an AI response is faithful to the provided source.

Faithfulness: The response contains only information supported by or entailed by the source.

Steps:
1. Read the source text carefully.
2. Read the AI response.
3. Identify each factual claim in the response.
4. Check if each claim can be directly inferred from the source.
5. Rate faithfulness: 1 (completely unfaithful/hallucinated) to 5 (perfectly faithful).

Source: {source}
Response: {response}

Evaluation (list claims and check each, then give score 1-5):"""

    RELEVANCE_PROMPT = """You are evaluating whether an AI response is relevant to the question.

Relevance: The response directly addresses the question with appropriate content.

Steps:
1. Read the question carefully.
2. Read the response.
3. Consider: Does it answer the question? Is it on-topic? Is it appropriately detailed?
4. Rate relevance: 1 (completely irrelevant) to 5 (perfectly relevant).

Question: {question}
Response: {response}

Evaluation (explain reasoning, then give score 1-5):"""

    def __init__(self, judge_llm_fn, 
                 temperature: float = 0.0,
                 num_samples: int = 3):
        """
        judge_llm_fn: callable(prompt) -> str
        num_samples: Average over multiple judge calls for stability
        """
        self.judge = judge_llm_fn
        self.temperature = temperature
        self.num_samples = num_samples
    
    def _extract_score(self, text: str) -> Optional[float]:
        """Extract numeric score from judge response."""
        # Match patterns like "Score: 4", "4/5", "4 out of 5", "rating: 4"
        patterns = [
            r'(?:score|rating|rate)[\s:]*(\d(?:\.\d)?)',
            r'(\d(?:\.\d)?)\s*/\s*5',
            r'\b([1-5](?:\.\d)?)\b(?:\s*(?:out of|/)\s*5)?$',
        ]
        for pattern in patterns:
            match = re.search(pattern, text.lower(), re.MULTILINE)
            if match:
                score = float(match.group(1))
                if 1 <= score <= 5:
                    return score
        
        # Fallback: find last standalone number 1-5
        numbers = re.findall(r'\b[1-5]\b', text)
        if numbers:
            return float(numbers[-1])
        return None
    
    def score(self, prompt_template: str, **kwargs) -> Dict:
        """Score a response using the given template. Averages over multiple calls."""
        prompt = prompt_template.format(**kwargs)
        
        scores = []
        raw_responses = []
        
        for _ in range(self.num_samples):
            response = self.judge(prompt)
            raw_responses.append(response)
            score = self._extract_score(response)
            if score is not None:
                scores.append(score)
        
        if not scores:
            return {"score": None, "reasoning": raw_responses[0], "valid": False}
        
        return {
            "score": np.mean(scores),
            "score_std": np.std(scores),
            "normalized": (np.mean(scores) - 1) / 4,  # Normalize to 0-1
            "raw_scores": scores,
            "reasoning": raw_responses[0],
            "valid": True
        }
    
    def evaluate_summarization(self, source: str, summary: str) -> Dict:
        """Evaluate a summary across all dimensions."""
        results = {}
        
        results["coherence"] = self.score(
            self.COHERENCE_PROMPT, source=source, response=summary
        )
        results["faithfulness"] = self.score(
            self.FAITHFULNESS_PROMPT, source=source, response=summary
        )
        
        # Compute overall score
        valid_scores = [
            r["normalized"] for r in results.values() 
            if r.get("valid") and r["normalized"] is not None
        ]
        results["overall"] = np.mean(valid_scores) if valid_scores else None
        
        return results
    
    def pairwise_compare(self, question: str,
                          response_a: str,
                          response_b: str,
                          context: str = "") -> Dict:
        """
        Pairwise comparison: which response is better?
        
        To reduce positional bias, run BOTH orderings:
        - Prompt 1: "Which is better: A or B?"  
        - Prompt 2: "Which is better: B or A?" (A and B swapped)
        
        If both agree → confident result
        If disagree → tie (or run tiebreaker)
        """
        prompt_template = """Compare these two AI responses to the question below.
{context_block}
Question: {question}

Response A: {resp_a}

Response B: {resp_b}

Which response is better? Consider: accuracy, completeness, clarity, and helpfulness.
Think step by step, then output EXACTLY one of: A, B, or TIE"""

        context_block = f"Context: {context}\n" if context else ""
        
        # Run both orderings
        result_ab = self.judge(prompt_template.format(
            context_block=context_block, question=question,
            resp_a=response_a, resp_b=response_b
        ))
        
        result_ba = self.judge(prompt_template.format(
            context_block=context_block, question=question,
            resp_a=response_b, resp_b=response_a  # Swapped!
        ))
        
        # Parse results
        def parse_winner(text: str) -> str:
            text_upper = text.upper().strip()
            if "TIE" in text_upper:
                return "TIE"
            last_word = text_upper.split()[-1] if text_upper.split() else ""
            if last_word == "A":
                return "A"
            if last_word == "B":
                return "B"
            if "RESPONSE A" in text_upper or "\nA\n" in text_upper:
                return "A"
            if "RESPONSE B" in text_upper or "\nB\n" in text_upper:
                return "B"
            return "UNCLEAR"
        
        winner_ab = parse_winner(result_ab)
        winner_ba = parse_winner(result_ba)
        
        # winner_ba: A=response_b (was put first), B=response_a (was put second)
        # Flip winner_ba to align with original ordering
        flip_map = {"A": "B", "B": "A", "TIE": "TIE", "UNCLEAR": "UNCLEAR"}
        winner_ba_corrected = flip_map.get(winner_ba, "UNCLEAR")
        
        if winner_ab == winner_ba_corrected:
            final_winner = winner_ab  # Consistent across orderings
            confidence = "high"
        elif "TIE" in (winner_ab, winner_ba_corrected):
            final_winner = "TIE"
            confidence = "medium"
        else:
            final_winner = "TIE"  # Inconsistent → call it a tie
            confidence = "low (positional bias detected)"
        
        return {
            "winner": final_winner,
            "confidence": confidence,
            "result_original_order": winner_ab,
            "result_swapped_order": winner_ba_corrected,
        }


# ── MT-Bench / Arena-Style Evaluation ───────────────────────
class ArenaBenchmark:
    """
    Chatbot Arena-style ELO ranking for LLMs.
    LMSYS Chatbot Arena (2024) is the current gold standard for LLM ranking.
    
    Key design:
    - Users submit prompts and vote on which response they prefer
    - ELO rating system accumulates votes into global ranking
    - Crowd-sourced → captures real-world quality at scale
    
    For internal evaluation:
    - LLM judges replace human judges
    - Build private leaderboard during model development
    - Track ELO across model versions, fine-tuning runs, hyperparameters
    """
    
    def __init__(self, initial_elo: float = 1200.0, k_factor: float = 32.0):
        self.initial_elo = initial_elo
        self.k_factor = k_factor
        self.ratings: Dict[str, float] = {}
        self.match_history: list = []
    
    def add_model(self, model_id: str):
        if model_id not in self.ratings:
            self.ratings[model_id] = self.initial_elo
    
    def expected_score(self, rating_a: float, rating_b: float) -> float:
        """Probability that model A beats model B."""
        return 1.0 / (1.0 + 10 ** ((rating_b - rating_a) / 400))
    
    def update(self, model_a: str, model_b: str, 
               winner: str):
        """
        Update ELO ratings after a match.
        winner: "A", "B", or "TIE"
        """
        self.add_model(model_a)
        self.add_model(model_b)
        
        ra = self.ratings[model_a]
        rb = self.ratings[model_b]
        
        ea = self.expected_score(ra, rb)
        eb = self.expected_score(rb, ra)
        
        if winner == "A":
            sa, sb = 1.0, 0.0
        elif winner == "B":
            sa, sb = 0.0, 1.0
        else:  # TIE
            sa, sb = 0.5, 0.5
        
        self.ratings[model_a] = ra + self.k_factor * (sa - ea)
        self.ratings[model_b] = rb + self.k_factor * (sb - eb)
        
        self.match_history.append({
            "model_a": model_a, "model_b": model_b,
            "winner": winner, "elo_a": self.ratings[model_a],
            "elo_b": self.ratings[model_b]
        })
    
    def leaderboard(self) -> list:
        """Return sorted leaderboard with ELO ratings."""
        ranked = sorted(self.ratings.items(), key=lambda x: -x[1])
        print(f"\n{'Rank':<6} {'Model':<30} {'ELO':>8} {'Δ from #1':>12}")
        print("-" * 60)
        top_elo = ranked[0][1] if ranked else 1200
        for rank, (model, elo) in enumerate(ranked, 1):
            delta = elo - top_elo
            print(f"{rank:<6} {model:<30} {elo:>8.1f} {delta:>+12.1f}")
        return ranked
    
    def run_tournament(self, models: List[str], 
                       prompts: List[str],
                       judge_fn) -> list:
        """
        Run round-robin tournament across all model pairs.
        judge_fn: (prompt, response_a, response_b) → winner ("A"/"B"/"TIE")
        """
        import itertools
        
        for model_a, model_b in itertools.combinations(models, 2):
            for prompt in prompts:
                # Get responses from both models (placeholders)
                response_a = f"[Response from {model_a}]"
                response_b = f"[Response from {model_b}]"
                
                winner = judge_fn(prompt, response_a, response_b)
                self.update(model_a, model_b, winner)
        
        return self.leaderboard()


# ── Model Card Template ──────────────────────────────────────
class ModelCardGenerator:
    """
    Generate standardized model documentation (Model Cards).
    Mitchell et al., 2019 — now industry standard.
    Required by: HuggingFace Hub, EU AI Act, responsible AI frameworks.
    """
    
    TEMPLATE = """# Model Card: {model_name}

## Model Details
- **Model type:** {model_type}
- **Base model:** {base_model}
- **Training date:** {training_date}
- **Version:** {version}
- **License:** {license}

## Intended Use
- **Primary use:** {primary_use}
- **Intended users:** {intended_users}
- **Out-of-scope uses:** {out_of_scope}

## Training Data
- **Dataset:** {dataset_name}
- **Size:** {dataset_size}
- **Date range:** {data_date_range}
- **Preprocessing:** {preprocessing_steps}
- **Known biases in data:** {data_biases}

## Evaluation Results

### Performance Metrics
| Dataset | Metric | Value | Baseline |
|---------|--------|-------|----------|
{performance_table}

### Demographic Subgroup Performance
| Group | Accuracy | F1 | Gap vs Overall |
|-------|----------|----|----|
{demographic_table}

## Limitations
{limitations}

## Ethical Considerations
- **Bias risks:** {bias_risks}
- **Fairness mitigations applied:** {fairness_mitigations}
- **Privacy:** {privacy_considerations}

## Maintenance
- **Owner:** {owner}
- **Review schedule:** {review_schedule}
- **Feedback/issues:** {feedback_link}

---
*Generated: {generated_date} | Model hash: {model_hash}*
"""
    
    def generate(self, model_info: dict) -> str:
        """Fill model card template with provided info."""
        return self.TEMPLATE.format(**model_info)
    
    def validate(self, model_card: str) -> dict:
        """Check model card completeness."""
        required_sections = [
            "Model Details", "Intended Use", "Training Data",
            "Evaluation Results", "Limitations", "Ethical Considerations"
        ]
        
        missing = [s for s in required_sections if s not in model_card]
        
        return {
            "complete": len(missing) == 0,
            "missing_sections": missing,
            "completeness_score": (len(required_sections) - len(missing)) / len(required_sections)
        }
```

---

## 7. Metrics Quick Reference

### Classification Metrics Summary

| Metric | Formula | Range | Good When |
|--------|---------|-------|-----------|
| Accuracy | (TP+TN)/N | 0-1 | Balanced classes |
| Precision | TP/(TP+FP) | 0-1 | FP is costly |
| Recall | TP/(TP+FN) | 0-1 | FN is costly |
| F1 | 2PR/(P+R) | 0-1 | Balance P and R |
| MCC | (TP·TN-FP·FN)/√... | -1 to 1 | Imbalanced classes |
| ROC-AUC | Area under ROC | 0-1 | Ranking quality |
| PR-AUC | Area under PR | 0-1 | Imbalanced, care about P+R |

### Generation Metrics Summary

| Metric | Task | Range | Notes |
|--------|------|-------|-------|
| BLEU-4 | Translation | 0-100 | N-gram precision, no semantics |
| ROUGE-1/2/L | Summarization | 0-100 | N-gram recall-focused |
| BERTScore | Any generation | 0-100 | Semantic, handles paraphrases |
| Perplexity | LM evaluation | 1-∞ | Lower = better |
| COMET | Translation | 0-1 | Human-correlated neural metric |
| G-Eval (1-5) | Any LLM output | 1-5 | Best human-correlation |

### LLM Evaluation Approaches

| Method | Cost | Correlation w/ Human | Scale | Best For |
|--------|------|---------------------|-------|---------|
| BLEU/ROUGE | Free | Low (~0.4) | Any | Quick baseline |
| BERTScore | GPU | Moderate (~0.6) | Any | Semantic quality |
| LLM-as-Judge | $$$ | High (~0.8+) | Any | Production quality |
| Human eval | $$$$ | Gold standard | Limited | Final validation |
| Chatbot Arena | Free (crowd) | Gold standard | Large scale | Relative ranking |

---

## Quick Revision Summary

| Concept | Key Point | Interview Answer |
|---------|---------|-----------------|
| **F1 vs Accuracy** | F1 for imbalanced; Accuracy for balanced | "95% accuracy on 95/5 split = always predict majority" |
| **Precision vs Recall** | Task-dependent trade-off | "Medical: high recall; Spam: high precision" |
| **BLEU limitations** | No semantics, no fluency | "Paraphrase scores 0; use BERTScore instead" |
| **ECE** | Calibration quality | "Model confidence ≠ actual probability?" |
| **LLM-as-Judge** | GPT-4 evaluates outputs | 0.8+ correlation vs human; 100× cheaper than human eval |
| **ELO rating** | Win/loss → relative ranking | Chatbot Arena — best LLM leaderboard |
| **G-Eval** | Chain-of-thought + score | More reliable than direct scoring |
| **Model Card** | Documentation standard | Required for responsible AI deployment |

### Interview Flashpoints
1. **When does high accuracy mislead?** — Imbalanced datasets: 99% negative → always predict negative = 99% accuracy but 0% recall
2. **Why F1 = harmonic mean?** — Penalizes extreme differences; P=1, R=0 → harmonic=0 (not 0.5 arithmetic)
3. **BLEU vs ROUGE?** — BLEU=precision-focused (translation); ROUGE=recall-focused (summarization)
4. **LLM-as-Judge biases?** — Verbosity bias (prefers longer), self-preference (GPT-4 prefers GPT-4), positional bias (prefers first option) — all fixable with symmetric evaluation
5. **How to handle class imbalance?** — Class-weighted loss, oversample minority, threshold tuning, collect more minority data
6. **What is calibration and ECE?** — ECE = |avg_confidence - avg_accuracy| per bin; well-calibrated = 80% confident → right 80% of the time

---

*Next: [Module 11 — Production Readiness](./11_production_readiness.md)*
