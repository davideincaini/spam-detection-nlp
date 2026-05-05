# Spam Detection — End-to-End NLP Pipeline

## Problem
Classify email/SMS messages as spam or legitimate (ham) — a classic NLP binary classification problem used here to build and compare a complete text processing pipeline.

## Approach

### Text Preprocessing
- Tokenization, stopword removal, lemmatization (spaCy)
- Regex cleaning: remove URLs, special characters, numbers
- Meta-features extracted **before** preprocessing: message length, punctuation density, uppercase ratio — these are lost after text normalization but carry signal

### Feature Extraction
- TF-IDF vectorization with n-gram range (1,2)
- Topic modeling (LDA) as supplementary feature

### Models Compared
| Model | Notes |
|---|---|
| Naive Bayes | Strong baseline for text, fast, interpretable |
| Logistic Regression | Good with TF-IDF features |
| SVC | Best performance on this task |
| MLP | Neural baseline |

### Evaluation
Precision/Recall tradeoff analyzed explicitly — in spam detection, false positives (legitimate mail flagged as spam) are more damaging than false negatives. Threshold adjusted accordingly.

## Key Result
SVC + TF-IDF pipeline achieves strong precision on held-out test set. Meta-features (length, punctuation) contribute measurable lift over text features alone.

## What I Would Do Differently  
- Test transformer-based embeddings (sentence-transformers) for richer semantic representation
- Add adversarial examples: spam that mimics legitimate language patterns

## Stack
`Python` · `spaCy` · `nltk` · `scikit-learn` · `gensim` · `pandas`

---
*Part of [Davide Incaini's data science portfolio](https://github.com/davideincaini)*
