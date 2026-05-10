"""
================================================================
MediText AI — MILESTONE 2: TEXT PROCESSING & FEATURE ENGINEERING
================================================================
Implements:
  1. Text cleaning pipeline
  2. TF-IDF vectorizer
  3. Word2Vec embeddings
  4. BioBERT embeddings (primary)
  5. MESH feature engineering
  6. Combined feature matrix
"""

import re
import json
import pickle
import warnings
from pathlib import Path
from typing import List, Dict, Tuple, Optional

import numpy as np
import pandas as pd

# NLP
import spacy
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer
import nltk

# Sklearn
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import MultiLabelBinarizer, StandardScaler
from scipy.sparse import hstack, csr_matrix

# HuggingFace / PyTorch
import torch
from transformers import AutoTokenizer, AutoModel

warnings.filterwarnings("ignore")

# ── NLTK Downloads (run once) ─────────────────────────────────────────────────
def _ensure_nltk():
    for resource in ["stopwords", "wordnet", "omw-1.4"]:
        try:
            nltk.data.find(f"corpora/{resource}")
        except LookupError:
            nltk.download(resource, quiet=True)

_ensure_nltk()

STOPWORDS = set(stopwords.words("english"))
LEMMATIZER = WordNetLemmatizer()

# ── Medical abbreviation expansion (common subset) ───────────────────────────
MED_ABBREVS = {
    "wbc": "white blood cell",
    "rbc": "red blood cell",
    "bp":  "blood pressure",
    "hr":  "heart rate",
    "iv":  "intravenous",
    "im":  "intramuscular",
    "po":  "oral",
    "qd":  "daily",
    "bid": "twice daily",
    "tid": "three times daily",
    "prn": "as needed",
    "icu": "intensive care unit",
    "er":  "emergency room",
    "ct":  "computed tomography",
    "mri": "magnetic resonance imaging",
}


# ══════════════════════════════════════════════════════════════════════════════
# 1. TEXT CLEANING
# ══════════════════════════════════════════════════════════════════════════════

class MedicalTextCleaner:
    """
    Medical-domain text normalization pipeline.

    Design decisions:
    ─────────────────
    • Lemmatization (not stemming): medical terms lose meaning when stemmed
      e.g. "treated" → "treat" (good) vs "treating" → "treat" (good)
           "erythrocytes" → "erythrocyt" via Porter (BAD — not a word)
      Lemmatization preserves valid dictionary forms crucial for BioBERT.

    • Stopwords: removed for TF-IDF/Word2Vec but KEPT for BioBERT
      (transformer models need full sentence structure).

    • Medical abbreviations: expanded before stopword removal.
    """

    def __init__(self, keep_stopwords: bool = False):
        self.keep_stopwords = keep_stopwords

    def expand_abbreviations(self, text: str) -> str:
        """Replace known medical abbreviations with full forms."""
        tokens = text.lower().split()
        return " ".join(MED_ABBREVS.get(t, t) for t in tokens)

    def clean(self, text: str) -> str:
        """Full cleaning pipeline for classical ML features."""
        # Lowercase
        text = text.lower()
        # Remove URLs, emails
        text = re.sub(r"http\S+|www\.\S+|\S+@\S+", " ", text)
        # Remove special characters, keep hyphens in medical terms
        text = re.sub(r"[^a-z0-9\s\-]", " ", text)
        # Expand abbreviations
        text = self.expand_abbreviations(text)
        # Tokenize
        tokens = text.split()
        # Stopword removal (optional)
        if not self.keep_stopwords:
            tokens = [t for t in tokens if t not in STOPWORDS and len(t) > 1]
        # Lemmatize
        tokens = [LEMMATIZER.lemmatize(t) for t in tokens]
        return " ".join(tokens)

    def clean_for_transformer(self, text: str) -> str:
        """
        Light cleaning for BioBERT — preserve structure/grammar.
        Only removes obvious noise; keeps stopwords and punctuation.
        """
        text = re.sub(r"http\S+|www\.\S+|\S+@\S+", " ", text)
        text = re.sub(r"\s+", " ", text).strip()
        return text

    def batch_clean(self, texts: List[str], for_transformer: bool = False) -> List[str]:
        fn = self.clean_for_transformer if for_transformer else self.clean
        return [fn(t) for t in texts]


# ══════════════════════════════════════════════════════════════════════════════
# 2. TF-IDF VECTORIZER
# ══════════════════════════════════════════════════════════════════════════════

class TFIDFFeatureExtractor:
    """
    TF-IDF with n-grams.
    Best for: Logistic Regression, Random Forest baselines.
    Captures local keyword patterns (unigrams) and short phrases (bigrams).
    """

    def __init__(self, max_features: int = 20_000, ngram_range: tuple = (1, 2)):
        self.vectorizer = TfidfVectorizer(
            max_features=max_features,
            ngram_range=ngram_range,
            sublinear_tf=True,      # log(1 + tf) — dampens high-freq terms
            min_df=2,               # ignore terms appearing in <2 docs
            max_df=0.95,            # ignore terms in >95% of docs
            strip_accents="unicode",
        )
        self.fitted = False

    def fit_transform(self, texts: List[str]) -> csr_matrix:
        X = self.vectorizer.fit_transform(texts)
        self.fitted = True
        print(f"  TF-IDF matrix: {X.shape}  nnz={X.nnz:,}")
        return X

    def transform(self, texts: List[str]) -> csr_matrix:
        assert self.fitted, "Call fit_transform first"
        return self.vectorizer.transform(texts)

    def save(self, path: str) -> None:
        with open(path, "wb") as f:
            pickle.dump(self.vectorizer, f)

    def load(self, path: str) -> None:
        with open(path, "rb") as f:
            self.vectorizer = pickle.load(f)
        self.fitted = True


# ══════════════════════════════════════════════════════════════════════════════
# 3. WORD2VEC / GENSIM EMBEDDINGS
# ══════════════════════════════════════════════════════════════════════════════

class Word2VecFeatureExtractor:
    """
    Train a Word2Vec model on the corpus or load pretrained BioWordVec.
    Produces document-level embeddings by mean-pooling word vectors.

    Note: For production, use BioWordVec (pre-trained on PubMed + MIMIC-III)
    available at: https://github.com/ncats/BioWordVec
    """

    def __init__(self, vector_size: int = 200, window: int = 5, min_count: int = 2):
        self.vector_size = vector_size
        self.window      = window
        self.min_count   = min_count
        self.model       = None

    def train(self, tokenized_corpus: List[List[str]]) -> None:
        """Train Word2Vec on the corpus (fallback if BioWordVec unavailable)."""
        try:
            from gensim.models import Word2Vec
            self.model = Word2Vec(
                sentences=tokenized_corpus,
                vector_size=self.vector_size,
                window=self.window,
                min_count=self.min_count,
                workers=4,
                epochs=10,
                sg=1,  # Skip-gram (better for rare medical terms)
            )
            print(f"  Word2Vec trained: vocab={len(self.model.wv):,}")
        except ImportError:
            print("  ⚠️  gensim not installed — skipping Word2Vec")

    def embed_document(self, tokens: List[str]) -> np.ndarray:
        """Mean-pool word vectors for a tokenized document."""
        if self.model is None:
            return np.zeros(self.vector_size)
        vecs = [
            self.model.wv[t]
            for t in tokens
            if t in self.model.wv
        ]
        return np.mean(vecs, axis=0) if vecs else np.zeros(self.vector_size)

    def transform(self, tokenized_docs: List[List[str]]) -> np.ndarray:
        return np.vstack([self.embed_document(doc) for doc in tokenized_docs])


# ══════════════════════════════════════════════════════════════════════════════
# 4. BioBERT EMBEDDINGS  (PRIMARY — most important)
# ══════════════════════════════════════════════════════════════════════════════

class BioBERTEmbedder:
    """
    Extract contextualised embeddings from BioBERT.

    Why BioBERT over BERT?
    ─────────────────────
    BioBERT (dmis-lab/biobert-base-cased-v1.2) was pre-trained on:
      • PubMed abstracts (4.5B words)
      • PMC full-text articles (13.5B words)
    This gives it strong priors for:
      • Medical terminology (chorioamnionitis, erythrocytes, etc.)
      • Clinical abbreviations
      • Research paper writing style

    Two modes:
      1. `extract`  → [CLS] vector as sentence representation (fast)
      2. `finetune` → full model passed to PyTorch trainer (Milestone 3)
    """

    MODEL_NAME = "dmis-lab/biobert-base-cased-v1.2"
    MAX_LEN    = 512

    def __init__(self, device: Optional[str] = None):
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        print(f"  BioBERT device: {self.device}")
        self.tokenizer = AutoTokenizer.from_pretrained(self.MODEL_NAME)
        self.model     = AutoModel.from_pretrained(self.MODEL_NAME)
        self.model.eval()
        self.model.to(self.device)

    @torch.no_grad()
    def embed_batch(self, texts: List[str], batch_size: int = 8) -> np.ndarray:
        """
        Extract [CLS] embeddings (768-dim) for a list of texts.
        Uses batch processing to avoid OOM on GPU.
        """
        all_embeddings = []
        for i in range(0, len(texts), batch_size):
            batch = texts[i : i + batch_size]
            encoded = self.tokenizer(
                batch,
                max_length=self.MAX_LEN,
                padding="max_length",
                truncation=True,
                return_tensors="pt",
            )
            input_ids      = encoded["input_ids"].to(self.device)
            attention_mask = encoded["attention_mask"].to(self.device)
            token_type_ids = encoded.get("token_type_ids")
            if token_type_ids is not None:
                token_type_ids = token_type_ids.to(self.device)

            outputs = self.model(
                input_ids=input_ids,
                attention_mask=attention_mask,
                token_type_ids=token_type_ids,
            )
            # [CLS] token = first token hidden state → sentence representation
            cls_emb = outputs.last_hidden_state[:, 0, :].cpu().numpy()
            all_embeddings.append(cls_emb)

        embeddings = np.vstack(all_embeddings)
        print(f"  BioBERT embeddings: {embeddings.shape}")
        return embeddings

    def tokenize_for_finetuning(
        self,
        texts: List[str],
        labels: Optional[List[int]] = None,
    ) -> "BioBERTDataset":
        """
        Tokenise texts into a PyTorch Dataset for fine-tuning (Milestone 3).
        Returns a BioBERTDataset instance.
        """
        return BioBERTDataset(texts, labels, self.tokenizer, self.MAX_LEN)


# ── PyTorch Dataset for BioBERT fine-tuning ──────────────────────────────────

class BioBERTDataset(torch.utils.data.Dataset):
    """
    Tokenises and stores encoded inputs for the DataLoader.
    """

    def __init__(
        self,
        texts: List[str],
        labels: Optional[List[int]],
        tokenizer,
        max_len: int = 512,
    ):
        self.encodings = tokenizer(
            texts,
            max_length=max_len,
            padding="max_length",
            truncation=True,
            return_tensors="pt",
        )
        self.labels = torch.tensor(labels, dtype=torch.long) if labels is not None else None

    def __len__(self):
        return self.encodings["input_ids"].shape[0]

    def __getitem__(self, idx):
        item = {k: v[idx] for k, v in self.encodings.items()}
        if self.labels is not None:
            item["labels"] = self.labels[idx]
        return item


# ══════════════════════════════════════════════════════════════════════════════
# 5. MESH FEATURE ENGINEERING
# ══════════════════════════════════════════════════════════════════════════════

class MeshFeatureEngineer:
    """
    Convert MESH term lists → binary feature matrix.

    MeSH (Medical Subject Headings) are curated biomedical vocabulary tags.
    Example: ['Diabetes Mellitus', 'Insulin', 'Randomized Controlled Trial']

    Encoding strategy:
      • Multi-label binarization: each unique MESH → binary column
      • Top-K filtering: keep only the K most frequent terms to limit sparsity
    """

    def __init__(self, top_k: int = 200):
        self.top_k   = top_k
        self.mlb     = MultiLabelBinarizer()
        self.top_terms: List[str] = []
        self.fitted  = False

    def _select_top_k(self, mesh_lists: List[List[str]]) -> None:
        counter = {}
        for lst in mesh_lists:
            for term in lst:
                counter[term] = counter.get(term, 0) + 1
        self.top_terms = [
            t for t, _ in sorted(counter.items(), key=lambda x: -x[1])
        ][: self.top_k]

    def fit_transform(self, mesh_lists: List[List[str]]) -> np.ndarray:
        self._select_top_k(mesh_lists)
        # Keep only top-K terms per record
        filtered = [[t for t in lst if t in self.top_terms] for lst in mesh_lists]
        X = self.mlb.fit_transform(filtered)
        self.fitted = True
        print(f"  MESH features: {X.shape}  (top-{self.top_k} terms)")
        return X

    def transform(self, mesh_lists: List[List[str]]) -> np.ndarray:
        assert self.fitted
        filtered = [[t for t in lst if t in self.top_terms] for lst in mesh_lists]
        return self.mlb.transform(filtered)


# ══════════════════════════════════════════════════════════════════════════════
# 6. CUSTOM MEDICAL FEATURES
# ══════════════════════════════════════════════════════════════════════════════

class CustomMedicalFeatures:
    """
    Hand-crafted features capturing medical research signals.

    Features:
      • q_word_len        – question length in words
      • ctx_word_len      – total context length in words
      • mesh_count        – number of MeSH tags
      • context_count     – number of context paragraphs
      • has_results       – boolean: RESULTS section present
      • has_objective     – boolean: OBJECTIVE section present
      • reasoning_match   – reasoning_required == reasoning_free
      • stat_signal       – count of p-value / statistics mentions
    """

    STAT_PATTERNS = re.compile(
        r"\bp\s*[<>=]\s*0\.\d+|95%\s*ci|odds ratio|hazard ratio|relative risk"
        r"|confidence interval|statistical|significant",
        re.IGNORECASE,
    )

    def extract(self, df: pd.DataFrame) -> np.ndarray:
        feats = pd.DataFrame()
        feats["q_word_len"]      = df["question"].apply(lambda x: len(x.split()))
        feats["ctx_word_len"]    = df["combined_context"].apply(lambda x: len(x.split()))
        feats["mesh_count"]      = df["meshes"].apply(len)
        feats["context_count"]   = df["context_count"]
        feats["has_results"]     = df["labels"].apply(
            lambda l: int(any("RESULT" in s.upper() for s in l))
        )
        feats["has_objective"]   = df["labels"].apply(
            lambda l: int(any("OBJECTIVE" in s.upper() or "PURPOSE" in s.upper() for s in l))
        )
        feats["reasoning_match"] = (
            df["reasoning_required"] == df["reasoning_free"]
        ).astype(int)
        feats["stat_signal"]     = df["combined_context"].apply(
            lambda x: len(self.STAT_PATTERNS.findall(x))
        )
        return feats.values.astype(np.float32)

    @property
    def feature_names(self) -> List[str]:
        return [
            "q_word_len", "ctx_word_len", "mesh_count", "context_count",
            "has_results", "has_objective", "reasoning_match", "stat_signal",
        ]


# ══════════════════════════════════════════════════════════════════════════════
# 7. COMBINED FEATURE PIPELINE
# ══════════════════════════════════════════════════════════════════════════════

class FeaturePipeline:
    """
    Orchestrates all feature extraction strategies into named feature matrices.

    Usage:
        pipeline = FeaturePipeline(use_biobert=False)  # set True for GPU
        X_train  = pipeline.fit_transform(train_df)
        X_val    = pipeline.transform(val_df)
    """

    def __init__(self, use_biobert: bool = True):
        self.use_biobert = use_biobert
        self.cleaner     = MedicalTextCleaner(keep_stopwords=False)
        self.tfidf       = TFIDFFeatureExtractor(max_features=20_000)
        self.mesh_eng    = MeshFeatureEngineer(top_k=200)
        self.custom      = CustomMedicalFeatures()
        self.scaler      = StandardScaler(with_mean=False)
        self.biobert: Optional[BioBERTEmbedder] = None
        self.fitted      = False

        if use_biobert:
            print("  🔄 Loading BioBERT model…")
            self.biobert = BioBERTEmbedder()

    # ── Fit + Transform ───────────────────────────────────────────────────────
    def fit_transform(self, df: pd.DataFrame) -> Dict[str, np.ndarray]:
        """Returns dict of named feature matrices for model training."""
        print("\n🔧 Feature Extraction — FIT + TRANSFORM")

        # Clean text
        clean_texts = self.cleaner.batch_clean(df["input_text"].tolist())

        # TF-IDF
        X_tfidf = self.tfidf.fit_transform(clean_texts).toarray()

        # MESH
        X_mesh = self.mesh_eng.fit_transform(df["meshes"].tolist())

        # Custom handcrafted
        X_custom = self.custom.extract(df)

        # Scale custom + mesh
        X_handcrafted = np.hstack([X_mesh, X_custom])
        X_handcrafted = self.scaler.fit_transform(X_handcrafted)

        result = {
            "tfidf":       X_tfidf,
            "mesh":        X_mesh,
            "custom":      X_custom,
            "handcrafted": X_handcrafted,
            "combined_classical": np.hstack([X_tfidf, X_handcrafted]),
        }

        # BioBERT (optional — requires GPU for speed)
        if self.use_biobert and self.biobert:
            bert_texts = self.cleaner.batch_clean(
                df["input_text"].tolist(), for_transformer=True
            )
            X_bert = self.biobert.embed_batch(bert_texts)
            result["biobert"] = X_bert
            result["combined_all"] = np.hstack([X_bert, X_handcrafted])

        self.fitted = True
        print("\n  Feature matrix shapes:")
        for k, v in result.items():
            print(f"    {k:25s} → {v.shape}")
        return result

    # ── Transform only ────────────────────────────────────────────────────────
    def transform(self, df: pd.DataFrame) -> Dict[str, np.ndarray]:
        assert self.fitted, "Call fit_transform first"
        print("\n🔧 Feature Extraction — TRANSFORM")

        clean_texts  = self.cleaner.batch_clean(df["input_text"].tolist())
        X_tfidf      = self.tfidf.transform(clean_texts).toarray()
        X_mesh       = self.mesh_eng.transform(df["meshes"].tolist())
        X_custom     = self.custom.extract(df)
        X_handcrafted = self.scaler.transform(np.hstack([X_mesh, X_custom]))

        result = {
            "tfidf":       X_tfidf,
            "mesh":        X_mesh,
            "custom":      X_custom,
            "handcrafted": X_handcrafted,
            "combined_classical": np.hstack([X_tfidf, X_handcrafted]),
        }

        if self.use_biobert and self.biobert:
            bert_texts = self.cleaner.batch_clean(
                df["input_text"].tolist(), for_transformer=True
            )
            X_bert = self.biobert.embed_batch(bert_texts)
            result["biobert"]       = X_bert
            result["combined_all"]  = np.hstack([X_bert, X_handcrafted])

        return result

    # ── Dataset for fine-tuning ───────────────────────────────────────────────
    def get_finetune_dataset(
        self, df: pd.DataFrame, label_col: str = "label_id"
    ) -> "BioBERTDataset":
        """Return a BioBERTDataset ready for the PyTorch DataLoader."""
        assert self.biobert is not None, "BioBERT not initialised"
        texts  = self.cleaner.batch_clean(
            df["input_text"].tolist(), for_transformer=True
        )
        labels = df[label_col].tolist() if label_col in df else None
        return self.biobert.tokenize_for_finetuning(texts, labels)

    def save(self, dir_path: str = "artifacts/") -> None:
        Path(dir_path).mkdir(parents=True, exist_ok=True)
        self.tfidf.save(f"{dir_path}/tfidf.pkl")
        with open(f"{dir_path}/mesh_eng.pkl", "wb") as f:
            pickle.dump(self.mesh_eng, f)
        with open(f"{dir_path}/scaler.pkl", "wb") as f:
            pickle.dump(self.scaler, f)
        print(f"✅ Pipeline artifacts saved to {dir_path}/")


# ── Comparison Summary ────────────────────────────────────────────────────────

VECTORIZER_COMPARISON = """
┌─────────────────────────────────────────────────────────────────────────────┐
│  VECTORIZATION STRATEGY COMPARISON                                          │
├──────────────────┬───────────────────────┬──────────────────────────────────┤
│  Method          │  Strengths            │  Limitations                     │
├──────────────────┼───────────────────────┼──────────────────────────────────┤
│  TF-IDF          │ Fast, interpretable   │ No semantics, sparse, OOV        │
│  (20K features)  │ Works well w/ LR/RF   │ Ignores word order               │
├──────────────────┼───────────────────────┼──────────────────────────────────┤
│  Word2Vec        │ Dense, captures local │ No context sensitivity           │
│  (200-dim)       │ syntax; BioWordVec    │ Needs large corpus               │
├──────────────────┼───────────────────────┼──────────────────────────────────┤
│  BioBERT         │ Contextualised,       │ Slow, requires GPU for speed     │
│  (768-dim CLS)   │ domain-specific,      │ Fine-tuning needs ≥8GB VRAM      │
│  ★ RECOMMENDED   │ SOTA on biomedical    │                                  │
└──────────────────┴───────────────────────┴──────────────────────────────────┘
"""


# ─── Entry Point ─────────────────────────────────────────────────────────────
if __name__ == "__main__":
    print(VECTORIZER_COMPARISON)

    # Quick demo with TF-IDF only (no GPU needed)
    from milestone1_eda import preprocess_pipeline

    train, val, test, label_map = preprocess_pipeline(
        train_path="pqal_train_dev_set.json",
        test_path ="pqal_test_set.json",
    )

    pipeline = FeaturePipeline(use_biobert=False)  # set True on GPU machine
    X_train  = pipeline.fit_transform(train)
    X_val    = pipeline.transform(val)
    X_test   = pipeline.transform(test)

    pipeline.save("artifacts/")

    print("\nSample TF-IDF feature matrix (train):", X_train["tfidf"].shape)
    print("Sample combined_classical (train):",     X_train["combined_classical"].shape)
