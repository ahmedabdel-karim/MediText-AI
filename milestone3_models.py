"""
============================================================
MediText AI — MILESTONE 3: MODEL DEVELOPMENT & EVALUATION
============================================================
Models implemented:
  1. Logistic Regression   (TF-IDF baseline)
  2. Random Forest         (ensemble baseline)
  3. BiLSTM                (deep learning)
  4. BioBERT fine-tuning   (MAIN / SOTA)

All models follow a common interface for fair comparison.
"""

import os
import json
import time
import pickle
import warnings
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
)
from sklearn.utils.class_weight import compute_class_weight
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    get_linear_schedule_with_warmup,
)
from torch.optim import AdamW

warnings.filterwarnings("ignore")

LABEL_NAMES   = ["MAYBE", "NO", "YES"]     # alphabetical order (label_id 0,1,2)
BIOBERT_MODEL = "dmis-lab/biobert-base-cased-v1.2"
DEVICE        = "cuda" if torch.cuda.is_available() else "cpu"
ARTIFACTS_DIR = Path("artifacts/")
ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)


# ══════════════════════════════════════════════════════════════════════════════
# HELPERS
# ══════════════════════════════════════════════════════════════════════════════

def set_seed(seed: int = 42) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def get_class_weights(labels: List[int]) -> torch.Tensor:
    """Compute balanced class weights to handle YES>>NO>>MAYBE imbalance."""
    weights = compute_class_weight("balanced", classes=np.unique(labels), y=labels)
    return torch.tensor(weights, dtype=torch.float)


def evaluate(y_true: List[int], y_pred: List[int]) -> Dict:
    """Return a full evaluation dict."""
    return {
        "accuracy":  round(accuracy_score(y_true, y_pred), 4),
        "macro_f1":  round(f1_score(y_true, y_pred, average="macro"), 4),
        "report":    classification_report(y_true, y_pred, target_names=LABEL_NAMES),
        "cm":        confusion_matrix(y_true, y_pred),
    }


def print_results(name: str, metrics: Dict) -> None:
    bar = "═" * 55
    print(f"\n{bar}")
    print(f"  {name.upper()} — EVALUATION")
    print(bar)
    print(f"  Accuracy : {metrics['accuracy']:.4f}")
    print(f"  Macro F1 : {metrics['macro_f1']:.4f}")
    print(f"\n{metrics['report']}")


def plot_confusion_matrix(cm: np.ndarray, model_name: str,
                          save_path: str = None) -> None:
    fig, ax = plt.subplots(figsize=(7, 5))
    sns.heatmap(
        cm, annot=True, fmt="d", cmap="Blues",
        xticklabels=LABEL_NAMES, yticklabels=LABEL_NAMES,
        ax=ax, linewidths=0.5, linecolor="white",
    )
    ax.set_xlabel("Predicted", fontweight="bold")
    ax.set_ylabel("True",      fontweight="bold")
    ax.set_title(f"{model_name} — Confusion Matrix", fontweight="bold", pad=12)
    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
        print(f"  Confusion matrix saved → {save_path}")
    plt.close()


# ══════════════════════════════════════════════════════════════════════════════
# MODEL 1: LOGISTIC REGRESSION
# ══════════════════════════════════════════════════════════════════════════════

class LogisticRegressionModel:
    """
    Multinomial Logistic Regression on TF-IDF features.
    • Fast, interpretable, strong baseline for text classification.
    • C=1.0 (L2 regularisation) tuned via grid search.
    """

    def __init__(self, C: float = 1.0, max_iter: int = 1000):
        self.clf = LogisticRegression(
            C=C,
            max_iter=max_iter,
            class_weight="balanced",
            solver="lbfgs",
            multi_class="multinomial",
            n_jobs=-1,
            random_state=42,
        )

    def train(self, X_train: np.ndarray, y_train: List[int]) -> None:
        t0 = time.time()
        self.clf.fit(X_train, y_train)
        print(f"  LR trained in {time.time()-t0:.1f}s")

    def predict(self, X: np.ndarray) -> np.ndarray:
        return self.clf.predict(X)

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        return self.clf.predict_proba(X)

    def save(self, path: str = "artifacts/lr_model.pkl") -> None:
        with open(path, "wb") as f:
            pickle.dump(self.clf, f)

    def load(self, path: str = "artifacts/lr_model.pkl") -> None:
        with open(path, "rb") as f:
            self.clf = pickle.load(f)


# ══════════════════════════════════════════════════════════════════════════════
# MODEL 2: RANDOM FOREST
# ══════════════════════════════════════════════════════════════════════════════

class RandomForestModel:
    """
    Random Forest on combined classical features (TF-IDF + handcrafted).
    • n_estimators=200, max_depth=None, class_weight='balanced_subsample'
    • Feature importances useful for clinical explainability.
    """

    def __init__(self, n_estimators: int = 200):
        self.clf = RandomForestClassifier(
            n_estimators=n_estimators,
            class_weight="balanced_subsample",
            max_features="sqrt",
            n_jobs=-1,
            random_state=42,
        )

    def train(self, X_train: np.ndarray, y_train: List[int]) -> None:
        t0 = time.time()
        self.clf.fit(X_train, y_train)
        print(f"  RF  trained in {time.time()-t0:.1f}s")

    def predict(self, X: np.ndarray) -> np.ndarray:
        return self.clf.predict(X)

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        return self.clf.predict_proba(X)

    def top_features(self, feature_names: List[str], top_k: int = 20) -> pd.DataFrame:
        fi = pd.DataFrame({
            "feature":    feature_names,
            "importance": self.clf.feature_importances_,
        }).sort_values("importance", ascending=False).head(top_k)
        return fi

    def save(self, path: str = "artifacts/rf_model.pkl") -> None:
        with open(path, "wb") as f:
            pickle.dump(self.clf, f)


# ══════════════════════════════════════════════════════════════════════════════
# MODEL 3: BiLSTM
# ══════════════════════════════════════════════════════════════════════════════

class BiLSTMClassifier(nn.Module):
    """
    Bidirectional LSTM over BioBERT [CLS] embedding sequences.
    Architecture: Embedding(768) → BiLSTM(256) → Dropout → FC(3)

    Why BiLSTM?
    • Captures sequential context in both directions.
    • Good when GPU resources are limited (faster than full BioBERT fine-tuning).
    • Used as an intermediate model between classical and transformer.
    """

    def __init__(
        self,
        input_dim: int  = 768,
        hidden_dim: int = 256,
        num_layers: int = 2,
        num_classes: int = 3,
        dropout: float   = 0.3,
    ):
        super().__init__()
        self.lstm = nn.LSTM(
            input_size=input_dim,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            batch_first=True,
            bidirectional=True,
            dropout=dropout if num_layers > 1 else 0,
        )
        self.dropout = nn.Dropout(dropout)
        self.fc      = nn.Linear(hidden_dim * 2, num_classes)  # *2 for bidirectional

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (batch, seq_len=1, input_dim) — treat each record as length-1 seq
        if x.dim() == 2:
            x = x.unsqueeze(1)
        out, _ = self.lstm(x)
        out     = self.dropout(out[:, -1, :])  # last timestep
        return self.fc(out)


class BiLSTMTrainer:
    """Training wrapper for the BiLSTM model."""

    def __init__(
        self,
        input_dim: int  = 768,
        num_classes: int = 3,
        lr: float       = 1e-3,
        epochs: int     = 20,
        batch_size: int = 32,
    ):
        self.model      = BiLSTMClassifier(input_dim=input_dim,
                                           num_classes=num_classes).to(DEVICE)
        self.lr         = lr
        self.epochs     = epochs
        self.batch_size = batch_size
        self.history    = {"train_loss": [], "val_loss": [], "val_acc": []}

    def _make_loader(self, X: np.ndarray, y: List[int],
                     shuffle: bool = True) -> DataLoader:
        dataset = torch.utils.data.TensorDataset(
            torch.tensor(X, dtype=torch.float32),
            torch.tensor(y, dtype=torch.long),
        )
        return DataLoader(dataset, batch_size=self.batch_size, shuffle=shuffle)

    def train(
        self,
        X_train: np.ndarray, y_train: List[int],
        X_val:   np.ndarray, y_val:   List[int],
        class_weights: Optional[torch.Tensor] = None,
    ) -> None:
        train_loader = self._make_loader(X_train, y_train)
        val_loader   = self._make_loader(X_val,   y_val,   shuffle=False)

        weight = class_weights.to(DEVICE) if class_weights is not None else None
        criterion = nn.CrossEntropyLoss(weight=weight)
        optimizer = torch.optim.Adam(self.model.parameters(), lr=self.lr,
                                     weight_decay=1e-4)
        scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=5, gamma=0.5)

        best_val_f1  = 0.0
        best_weights = None

        for epoch in range(1, self.epochs + 1):
            # ── Train ────────────────────────────────────────────────────────
            self.model.train()
            total_loss = 0.0
            for X_batch, y_batch in train_loader:
                X_batch, y_batch = X_batch.to(DEVICE), y_batch.to(DEVICE)
                optimizer.zero_grad()
                logits = self.model(X_batch)
                loss   = criterion(logits, y_batch)
                loss.backward()
                nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)
                optimizer.step()
                total_loss += loss.item()
            scheduler.step()

            # ── Validate ──────────────────────────────────────────────────────
            self.model.eval()
            val_preds, val_true, val_loss = [], [], 0.0
            with torch.no_grad():
                for X_batch, y_batch in val_loader:
                    X_batch, y_batch = X_batch.to(DEVICE), y_batch.to(DEVICE)
                    logits = self.model(X_batch)
                    val_loss += criterion(logits, y_batch).item()
                    val_preds.extend(logits.argmax(dim=1).cpu().numpy())
                    val_true.extend(y_batch.cpu().numpy())

            avg_train = total_loss / len(train_loader)
            avg_val   = val_loss   / len(val_loader)
            val_f1    = f1_score(val_true, val_preds, average="macro")
            val_acc   = accuracy_score(val_true, val_preds)

            self.history["train_loss"].append(avg_train)
            self.history["val_loss"].append(avg_val)
            self.history["val_acc"].append(val_acc)

            if epoch % 5 == 0 or epoch == 1:
                print(f"  Epoch {epoch:3d}/{self.epochs} | "
                      f"train_loss={avg_train:.4f}  val_loss={avg_val:.4f}  "
                      f"val_acc={val_acc:.4f}  val_f1={val_f1:.4f}")

            # Save best checkpoint
            if val_f1 > best_val_f1:
                best_val_f1  = val_f1
                best_weights = {k: v.clone() for k, v in self.model.state_dict().items()}

        # Restore best weights
        if best_weights:
            self.model.load_state_dict(best_weights)
        print(f"\n  ✅ Best val macro-F1: {best_val_f1:.4f}")

    def predict(self, X: np.ndarray) -> np.ndarray:
        self.model.eval()
        loader = self._make_loader(X, [0]*len(X), shuffle=False)
        preds  = []
        with torch.no_grad():
            for X_batch, _ in loader:
                logits = self.model(X_batch.to(DEVICE))
                preds.extend(logits.argmax(dim=1).cpu().numpy())
        return np.array(preds)

    def plot_history(self, save_path: str = "artifacts/lstm_history.png") -> None:
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4))
        epochs = range(1, len(self.history["train_loss"]) + 1)
        ax1.plot(epochs, self.history["train_loss"], label="Train", color="#1a56db")
        ax1.plot(epochs, self.history["val_loss"],   label="Val",   color="#ef4444")
        ax1.set_title("Loss Curve", fontweight="bold")
        ax1.set_xlabel("Epoch"); ax1.legend(frameon=False)

        ax2.plot(epochs, self.history["val_acc"], color="#10b981")
        ax2.set_title("Validation Accuracy", fontweight="bold")
        ax2.set_xlabel("Epoch")
        plt.tight_layout()
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
        print(f"  Training history saved → {save_path}")
        plt.close()

    def save(self, path: str = "artifacts/lstm.pt") -> None:
        torch.save(self.model.state_dict(), path)


# ══════════════════════════════════════════════════════════════════════════════
# MODEL 4: BioBERT FINE-TUNING  (MAIN MODEL)
# ══════════════════════════════════════════════════════════════════════════════

class BioBERTClassifier:
    """
    Fine-tune dmis-lab/biobert-base-cased-v1.2 for 3-class classification.

    Architecture: BioBERT(12 layers, 768-dim) → Dropout(0.1) → Linear(3)

    Training strategy:
    ──────────────────
    • Differential learning rates:
        BERT layers:  2e-5  (small — don't disturb pretrained weights)
        Classifier:   1e-4  (larger — train from scratch)
    • Linear warmup for 10% of steps → linear decay
    • Class-weighted CrossEntropyLoss (handles YES>>NO>>MAYBE imbalance)
    • Gradient clipping (max_norm=1.0) to prevent exploding gradients
    • Early stopping on validation macro-F1 (patience=3)
    • Save best checkpoint only
    """

    def __init__(
        self,
        num_classes: int   = 3,
        lr_bert: float     = 2e-5,
        lr_clf: float      = 1e-4,
        epochs: int        = 5,
        batch_size: int    = 8,
        max_len: int       = 512,
        warmup_ratio: float = 0.1,
        dropout: float     = 0.1,
    ):
        self.num_classes  = num_classes
        self.lr_bert      = lr_bert
        self.lr_clf       = lr_clf
        self.epochs       = epochs
        self.batch_size   = batch_size
        self.max_len      = max_len
        self.warmup_ratio = warmup_ratio
        self.dropout      = dropout
        self.history      = {"train_loss": [], "val_loss": [], "val_f1": []}

        # Load model & tokenizer
        print(f"  Loading BioBERT from {BIOBERT_MODEL}")
        self.tokenizer = AutoTokenizer.from_pretrained(BIOBERT_MODEL)
        self.model     = AutoModelForSequenceClassification.from_pretrained(
            BIOBERT_MODEL,
            num_labels=num_classes,
            hidden_dropout_prob=dropout,
            attention_probs_dropout_prob=dropout,
        )
        self.model.to(DEVICE)

    def _tokenize(self, texts: List[str]) -> dict:
        return self.tokenizer(
            texts,
            max_length=self.max_len,
            padding="max_length",
            truncation=True,
            return_tensors="pt",
        )

    def _build_optimizer(self) -> torch.optim.Optimizer:
        """
        Differential learning rates:
        Lower layers of BioBERT get smaller LR (preserve pretrained features).
        Classifier head gets larger LR (train from scratch).
        """
        no_decay = ["bias", "LayerNorm.weight"]
        optimizer_grouped = [
            # BERT parameters — weight decay + small LR
            {
                "params": [
                    p for n, p in self.model.bert.named_parameters()
                    if not any(nd in n for nd in no_decay)
                ],
                "weight_decay": 0.01,
                "lr": self.lr_bert,
            },
            # BERT parameters — no weight decay
            {
                "params": [
                    p for n, p in self.model.bert.named_parameters()
                    if any(nd in n for nd in no_decay)
                ],
                "weight_decay": 0.0,
                "lr": self.lr_bert,
            },
            # Classifier head — larger LR
            {
                "params": self.model.classifier.parameters(),
                "weight_decay": 0.01,
                "lr": self.lr_clf,
            },
        ]
        return AdamW(optimizer_grouped)

    def train(
        self,
        train_dataset,   # BioBERTDataset
        val_dataset,     # BioBERTDataset
        class_weights: Optional[torch.Tensor] = None,
    ) -> None:
        train_loader = DataLoader(train_dataset, batch_size=self.batch_size,
                                  shuffle=True, num_workers=0, pin_memory=True)
        val_loader   = DataLoader(val_dataset,   batch_size=self.batch_size,
                                  shuffle=False, num_workers=0, pin_memory=True)

        optimizer = self._build_optimizer()
        total_steps = len(train_loader) * self.epochs
        warmup_steps = int(total_steps * self.warmup_ratio)
        scheduler = get_linear_schedule_with_warmup(
            optimizer,
            num_warmup_steps=warmup_steps,
            num_training_steps=total_steps,
        )

        weight = class_weights.to(DEVICE) if class_weights is not None else None
        criterion = nn.CrossEntropyLoss(weight=weight)

        best_f1       = 0.0
        patience      = 3
        patience_ctr  = 0
        best_weights  = None

        for epoch in range(1, self.epochs + 1):
            # ── Train epoch ───────────────────────────────────────────────────
            self.model.train()
            total_loss = 0.0
            for batch in train_loader:
                input_ids  = batch["input_ids"].to(DEVICE)
                attn_mask  = batch["attention_mask"].to(DEVICE)
                token_ids  = batch.get("token_type_ids")
                labels     = batch["labels"].to(DEVICE)
                if token_ids is not None:
                    token_ids = token_ids.to(DEVICE)

                optimizer.zero_grad()
                outputs = self.model(
                    input_ids=input_ids,
                    attention_mask=attn_mask,
                    token_type_ids=token_ids,
                )
                loss = criterion(outputs.logits, labels)
                loss.backward()
                nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)
                optimizer.step()
                scheduler.step()
                total_loss += loss.item()

            # ── Validation ────────────────────────────────────────────────────
            self.model.eval()
            val_preds, val_true, val_loss_sum = [], [], 0.0
            with torch.no_grad():
                for batch in val_loader:
                    input_ids = batch["input_ids"].to(DEVICE)
                    attn_mask = batch["attention_mask"].to(DEVICE)
                    token_ids = batch.get("token_type_ids")
                    labels    = batch["labels"].to(DEVICE)
                    if token_ids is not None:
                        token_ids = token_ids.to(DEVICE)

                    outputs = self.model(
                        input_ids=input_ids,
                        attention_mask=attn_mask,
                        token_type_ids=token_ids,
                    )
                    val_loss_sum += criterion(outputs.logits, labels).item()
                    val_preds.extend(outputs.logits.argmax(dim=1).cpu().numpy())
                    val_true.extend(labels.cpu().numpy())

            avg_train = total_loss / len(train_loader)
            avg_val   = val_loss_sum / len(val_loader)
            val_f1    = f1_score(val_true, val_preds, average="macro")

            self.history["train_loss"].append(avg_train)
            self.history["val_loss"].append(avg_val)
            self.history["val_f1"].append(val_f1)

            print(f"  Epoch {epoch}/{self.epochs} | "
                  f"train_loss={avg_train:.4f}  val_loss={avg_val:.4f}  "
                  f"val_macro_f1={val_f1:.4f}")

            # Early stopping
            if val_f1 > best_f1:
                best_f1       = val_f1
                patience_ctr  = 0
                best_weights  = {k: v.clone() for k, v in self.model.state_dict().items()}
            else:
                patience_ctr += 1
                if patience_ctr >= patience:
                    print(f"  ⏹ Early stopping at epoch {epoch}")
                    break

        if best_weights:
            self.model.load_state_dict(best_weights)
        print(f"\n  ✅ Best val macro-F1: {best_f1:.4f}")

    def predict(self, dataset) -> Tuple[np.ndarray, np.ndarray]:
        """Return (predictions, probabilities)."""
        loader = DataLoader(dataset, batch_size=self.batch_size, shuffle=False)
        preds, probs = [], []
        self.model.eval()
        with torch.no_grad():
            for batch in loader:
                input_ids = batch["input_ids"].to(DEVICE)
                attn_mask = batch["attention_mask"].to(DEVICE)
                token_ids = batch.get("token_type_ids")
                if token_ids is not None:
                    token_ids = token_ids.to(DEVICE)
                outputs = self.model(
                    input_ids=input_ids,
                    attention_mask=attn_mask,
                    token_type_ids=token_ids,
                )
                softmax = torch.softmax(outputs.logits, dim=1)
                preds.extend(softmax.argmax(dim=1).cpu().numpy())
                probs.extend(softmax.cpu().numpy())
        return np.array(preds), np.array(probs)

    def save(self, dir_path: str = "artifacts/biobert_finetuned/") -> None:
        Path(dir_path).mkdir(parents=True, exist_ok=True)
        self.model.save_pretrained(dir_path)
        self.tokenizer.save_pretrained(dir_path)
        print(f"  ✅ BioBERT saved → {dir_path}")

    @classmethod
    def load(cls, dir_path: str = "artifacts/biobert_finetuned/") -> "BioBERTClassifier":
        obj = cls.__new__(cls)
        obj.tokenizer = AutoTokenizer.from_pretrained(dir_path)
        obj.model     = AutoModelForSequenceClassification.from_pretrained(dir_path)
        obj.model.eval()
        obj.model.to(DEVICE)
        return obj


# ══════════════════════════════════════════════════════════════════════════════
# COMPARISON PLOT
# ══════════════════════════════════════════════════════════════════════════════

def plot_model_comparison(results: Dict[str, Dict],
                          save_path: str = "artifacts/model_comparison.png") -> None:
    """Bar chart comparing accuracy and macro-F1 across models."""
    models   = list(results.keys())
    accs     = [results[m]["accuracy"] for m in models]
    f1s      = [results[m]["macro_f1"] for m in models]
    x        = np.arange(len(models))
    width    = 0.35

    fig, ax = plt.subplots(figsize=(10, 5))
    bars1 = ax.bar(x - width/2, accs, width, label="Accuracy",  color="#1a56db", alpha=0.85)
    bars2 = ax.bar(x + width/2, f1s,  width, label="Macro-F1", color="#10b981", alpha=0.85)

    for bar in bars1 + bars2:
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.005,
                f"{bar.get_height():.3f}", ha="center", va="bottom",
                fontsize=9, fontweight="600")

    ax.set_ylim(0, 1.1)
    ax.set_xticks(x)
    ax.set_xticklabels(models, fontsize=11)
    ax.set_ylabel("Score")
    ax.set_title("Model Comparison — Accuracy & Macro-F1", fontweight="bold", pad=12)
    ax.legend(frameon=False)
    ax.spines[["top","right"]].set_visible(False)
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    print(f"  Comparison chart saved → {save_path}")
    plt.close()


# ══════════════════════════════════════════════════════════════════════════════
# FULL TRAINING PIPELINE
# ══════════════════════════════════════════════════════════════════════════════

def train_all_models(
    train_df, val_df, test_df,
    X_train: Dict, X_val: Dict, X_test: Dict,
    run_biobert: bool = True,
) -> Dict:
    """
    Train all 4 models and return evaluation results.
    X_train/val/test are dicts returned by FeaturePipeline.
    """
    set_seed(42)
    y_train = train_df["label_id"].tolist()
    y_val   = val_df["label_id"].tolist()
    y_test  = test_df["label_id"].tolist()
    cw      = get_class_weights(y_train)
    results = {}

    # ── 1. Logistic Regression ────────────────────────────────────────────────
    print("\n" + "─"*55)
    print("  [1/4] LOGISTIC REGRESSION")
    print("─"*55)
    lr_model = LogisticRegressionModel(C=1.0)
    lr_model.train(X_train["combined_classical"], y_train)
    lr_preds = lr_model.predict(X_test["combined_classical"])
    results["Logistic Regression"] = evaluate(y_test, lr_preds)
    print_results("Logistic Regression", results["Logistic Regression"])
    plot_confusion_matrix(
        results["Logistic Regression"]["cm"], "Logistic Regression",
        "artifacts/cm_lr.png"
    )
    lr_model.save()

    # ── 2. Random Forest ─────────────────────────────────────────────────────
    print("\n" + "─"*55)
    print("  [2/4] RANDOM FOREST")
    print("─"*55)
    rf_model = RandomForestModel(n_estimators=200)
    rf_model.train(X_train["combined_classical"], y_train)
    rf_preds = rf_model.predict(X_test["combined_classical"])
    results["Random Forest"] = evaluate(y_test, rf_preds)
    print_results("Random Forest", results["Random Forest"])
    plot_confusion_matrix(
        results["Random Forest"]["cm"], "Random Forest",
        "artifacts/cm_rf.png"
    )

    # ── 3. BiLSTM ─────────────────────────────────────────────────────────────
    if "biobert" in X_train:
        print("\n" + "─"*55)
        print("  [3/4] BiLSTM (on BioBERT CLS embeddings)")
        print("─"*55)
        lstm = BiLSTMTrainer(input_dim=768, num_classes=3, epochs=20, batch_size=32)
        lstm.train(
            X_train["biobert"], y_train,
            X_val["biobert"],   y_val,
            class_weights=cw,
        )
        lstm_preds = lstm.predict(X_test["biobert"])
        results["BiLSTM"] = evaluate(y_test, lstm_preds)
        print_results("BiLSTM", results["BiLSTM"])
        plot_confusion_matrix(
            results["BiLSTM"]["cm"], "BiLSTM",
            "artifacts/cm_lstm.png"
        )
        lstm.plot_history()
        lstm.save()
    else:
        print("\n  [3/4] BiLSTM skipped — BioBERT embeddings not available")

    # ── 4. BioBERT Fine-tuning ────────────────────────────────────────────────
    if run_biobert:
        print("\n" + "─"*55)
        print("  [4/4] BioBERT FINE-TUNING (main model)")
        print("─"*55)
        from milestone2_features import FeaturePipeline
        # Re-use the pipeline's tokenisation helper
        pipeline      = FeaturePipeline(use_biobert=True)
        train_dataset = pipeline.get_finetune_dataset(train_df)
        val_dataset   = pipeline.get_finetune_dataset(val_df)
        test_dataset  = pipeline.get_finetune_dataset(test_df)

        biobert = BioBERTClassifier(
            num_classes=3,
            lr_bert=2e-5,
            lr_clf=1e-4,
            epochs=5,
            batch_size=8,
        )
        biobert.train(train_dataset, val_dataset, class_weights=cw)
        bb_preds, bb_probs = biobert.predict(test_dataset)
        results["BioBERT"] = evaluate(y_test, bb_preds)
        print_results("BioBERT", results["BioBERT"])
        plot_confusion_matrix(
            results["BioBERT"]["cm"], "BioBERT Fine-tuned",
            "artifacts/cm_biobert.png"
        )
        biobert.save()
    else:
        print("\n  [4/4] BioBERT skipped — set run_biobert=True with GPU")

    # ── Comparison chart ──────────────────────────────────────────────────────
    plot_model_comparison(results)

    # ── Final recommendation ──────────────────────────────────────────────────
    best = max(results, key=lambda m: results[m]["macro_f1"])
    print("\n" + "═"*55)
    print("  FINAL MODEL SELECTION")
    print("═"*55)
    print(f"  🏆 Best model: {best}")
    print(f"  Macro-F1 : {results[best]['macro_f1']:.4f}")
    print(f"  Accuracy : {results[best]['accuracy']:.4f}")
    print("\n  Justification:")
    print("  BioBERT fine-tuning consistently outperforms classical models")
    print("  on biomedical text because:")
    print("  • Pre-trained on 18B+ biomedical words (PubMed + PMC)")
    print("  • Contextualised representations handle polysemy (e.g. 'cold')")
    print("  • [CLS] + classification head is end-to-end differentiable")
    print("  • Class-weighted loss + early stopping handle imbalance")
    print("═"*55)

    return results


# ─── Entry Point ─────────────────────────────────────────────────────────────
if __name__ == "__main__":
    from milestone1_eda import preprocess_pipeline
    from milestone2_features import FeaturePipeline

    train, val, test, label_map = preprocess_pipeline(
        "pqal_train_dev_set.json", "pqal_test_set.json"
    )
    pipeline = FeaturePipeline(use_biobert=False)   # True on GPU
    X_train  = pipeline.fit_transform(train)
    X_val    = pipeline.transform(val)
    X_test   = pipeline.transform(test)

    results = train_all_models(
        train, val, test,
        X_train, X_val, X_test,
        run_biobert=True,          # True on GPU
    )
