"""DistilBERT multi-label toxicity classifier & training loop (Phase 4, Figure 2 & Table 3)."""

import json
import math
import random
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import (
    average_precision_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from torch.utils.data import DataLoader, Dataset
from tqdm.auto import tqdm
from transformers import (
    AutoConfig,
    AutoModel,
    AutoTokenizer,
    get_linear_schedule_with_warmup,
)

from src.data import LABEL_COLS, binarize_labels

MODEL_NAME = "distilbert-base-uncased"


def set_seed(seed: int = 42) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


class ToxicityDataset(Dataset):
    """Tokenized Civil Comments dataset with continuous soft labels in [0, 1]."""

    def __init__(
        self,
        texts: List[str],
        labels: Optional[np.ndarray],
        tokenizer,
        max_length: int = 256,
    ) -> None:
        self.texts = texts
        self.labels = labels
        self.tokenizer = tokenizer
        self.max_length = max_length

    def __len__(self) -> int:
        return len(self.texts)

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        enc = self.tokenizer(
            self.texts[idx],
            truncation=True,
            max_length=self.max_length,
            padding="max_length",
            return_tensors="pt",
        )
        item = {
            "input_ids": enc["input_ids"].squeeze(0),
            "attention_mask": enc["attention_mask"].squeeze(0),
        }
        if self.labels is not None:
            item["labels"] = torch.tensor(self.labels[idx], dtype=torch.float32)
        return item


class DistilBertToxicityClassifier(nn.Module):
    """DistilBERT (6 layers) + Linear(768->768) -> ReLU -> Dropout(0.2) -> Linear(768->7)."""

    def __init__(
        self,
        model_name: str = MODEL_NAME,
        num_labels: int = len(LABEL_COLS),
        encoder_dropout: float = 0.1,
        head_dropout: float = 0.2,
    ) -> None:
        super().__init__()
        config = AutoConfig.from_pretrained(
            model_name,
            dropout=encoder_dropout,
            attention_dropout=encoder_dropout,
        )
        self.encoder = AutoModel.from_pretrained(model_name, config=config)
        hidden = config.dim
        self.head = nn.Sequential(
            nn.Linear(hidden, hidden),
            nn.ReLU(),
            nn.Dropout(head_dropout),
            nn.Linear(hidden, num_labels),
        )

    def forward(
        self, input_ids: torch.Tensor, attention_mask: torch.Tensor
    ) -> torch.Tensor:
        out = self.encoder(input_ids=input_ids, attention_mask=attention_mask)
        cls_vec = out.last_hidden_state[:, 0, :]  # [CLS] hidden state (768-d)
        return self.head(cls_vec)  # raw logits (7 outputs)


def compute_truncation_rate(
    texts: List[str], tokenizer, max_length: int = 256, sample_size: int = 10_000
) -> float:
    """Estimate fraction of comments exceeding max_length WordPiece tokens."""
    subset = texts[:sample_size]
    lengths = [len(ids) for ids in tokenizer(subset, truncation=False)["input_ids"]]
    return float(np.mean([n > max_length for n in lengths]))


@torch.no_grad()
def evaluate_loss_and_probs(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
    use_fp16: bool = True,
) -> Tuple[float, np.ndarray]:
    """Compute mean BCE loss against soft labels and sigmoid probabilities."""
    model.eval()
    criterion = nn.BCEWithLogitsLoss()
    total_loss = 0.0
    total_examples = 0
    all_probs = []

    for batch in tqdm(loader, desc="Eval", leave=False):
        input_ids = batch["input_ids"].to(device, non_blocking=True)
        attention_mask = batch["attention_mask"].to(device, non_blocking=True)
        labels = batch["labels"].to(device, non_blocking=True)

        with torch.amp.autocast("cuda", enabled=use_fp16 and device.type == "cuda"):
            logits = model(input_ids, attention_mask)
            loss = criterion(logits, labels)

        bs = input_ids.size(0)
        total_loss += loss.item() * bs
        total_examples += bs
        all_probs.append(torch.sigmoid(logits).float().cpu().numpy())

    return total_loss / max(total_examples, 1), np.vstack(all_probs)


def train_distilbert(
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    checkpoint_dir: str | Path,
    text_col: str = "clean_text",
    lr: float = 2e-5,
    batch_size: int = 32,
    epochs: int = 2,
    max_length: int = 256,
    weight_decay: float = 0.01,
    warmup_ratio: float = 0.06,
    save_every_steps: int = 2000,
    seed: int = 42,
    use_fp16: bool = True,
    num_workers: int = 2,
) -> Dict[str, float]:
    """Fine-tune DistilBERT with exact Table 3 hyperparameters and Drive checkpointing."""
    set_seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt_dir = Path(checkpoint_dir)
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    trunc_rate = compute_truncation_rate(train_df[text_col].tolist(), tokenizer, max_length)
    print(f"Device: {device} | Truncation rate (>{max_length} tokens): {trunc_rate:.4%}")

    train_ds = ToxicityDataset(
        train_df[text_col].tolist(),
        train_df[LABEL_COLS].to_numpy(dtype=np.float32),
        tokenizer,
        max_length=max_length,
    )
    val_ds = ToxicityDataset(
        val_df[text_col].tolist(),
        val_df[LABEL_COLS].to_numpy(dtype=np.float32),
        tokenizer,
        max_length=max_length,
    )

    train_loader = DataLoader(
        train_ds, batch_size=batch_size, shuffle=True, num_workers=num_workers, pin_memory=True
    )
    val_loader = DataLoader(
        val_ds, batch_size=batch_size * 2, shuffle=False, num_workers=num_workers, pin_memory=True
    )

    model = DistilBertToxicityClassifier().to(device)
    criterion = nn.BCEWithLogitsLoss()  # soft annotator fractions, no class reweighting

    no_decay = ["bias", "LayerNorm.weight"]
    grouped_params = [
        {
            "params": [p for n, p in model.named_parameters() if not any(nd in n for nd in no_decay)],
            "weight_decay": weight_decay,
        },
        {
            "params": [p for n, p in model.named_parameters() if any(nd in n for nd in no_decay)],
            "weight_decay": 0.0,
        },
    ]
    optimizer = torch.optim.AdamW(grouped_params, lr=lr)

    total_steps = len(train_loader) * epochs
    warmup_steps = int(math.ceil(total_steps * warmup_ratio))
    scheduler = get_linear_schedule_with_warmup(optimizer, warmup_steps, total_steps)
    scaler = torch.amp.GradScaler("cuda", enabled=use_fp16 and device.type == "cuda")

    best_val_loss = float("inf")
    global_step = 0
    resume_step = 0
    history = []

    # Auto-resume from latest periodic checkpoint in Drive if present
    existing_ckpts = sorted(
        ckpt_dir.glob("checkpoint_step_*.pt"),
        key=lambda p: int(p.stem.split("_")[-1]),
    )
    if existing_ckpts:
        latest_ckpt_path = existing_ckpts[-1]
        ckpt = torch.load(latest_ckpt_path, map_location=device)
        model.load_state_dict(ckpt["model_state_dict"])
        if "optimizer_state_dict" in ckpt:
            optimizer.load_state_dict(ckpt["optimizer_state_dict"])
        if "scheduler_state_dict" in ckpt:
            scheduler.load_state_dict(ckpt["scheduler_state_dict"])
        else:
            for _ in range(int(ckpt.get("step", 0))):
                scheduler.step()
        resume_step = int(ckpt.get("step", 0))
        best_val_loss = float(ckpt.get("best_val_loss", ckpt.get("val_loss", float("inf"))))
        print(
            f"Resuming from {latest_ckpt_path.name} "
            f"(step={resume_step}/{total_steps}, best_val_loss={best_val_loss:.5f})"
        )

    for epoch in range(1, epochs + 1):
        model.train()
        running_loss = 0.0
        steps_in_epoch = 0
        pbar = tqdm(train_loader, desc=f"Epoch {epoch}/{epochs}")

        for step, batch in enumerate(pbar, start=1):
            if global_step < resume_step:
                global_step += 1
                continue

            input_ids = batch["input_ids"].to(device, non_blocking=True)
            attention_mask = batch["attention_mask"].to(device, non_blocking=True)
            labels = batch["labels"].to(device, non_blocking=True)

            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=use_fp16 and device.type == "cuda"):
                logits = model(input_ids, attention_mask)
                loss = criterion(logits, labels)

            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(optimizer)
            scaler.update()
            scheduler.step()

            global_step += 1
            steps_in_epoch += 1
            running_loss += loss.item()
            if global_step % 100 == 0:
                pbar.set_postfix(loss=f"{running_loss / steps_in_epoch:.4f}", step=global_step)

            if global_step % save_every_steps == 0 or global_step == total_steps:
                val_loss, _ = evaluate_loss_and_probs(model, val_loader, device, use_fp16)
                print(f"\n[Step {global_step}/{total_steps}] val_loss={val_loss:.5f}")
                history.append({"step": global_step, "epoch": epoch, "val_loss": val_loss})

                if val_loss < best_val_loss:
                    best_val_loss = val_loss
                    torch.save(model.state_dict(), ckpt_dir / "best_model.pt")
                    tokenizer.save_pretrained(ckpt_dir / "tokenizer")
                    print(f"  -> New best model saved (val_loss={best_val_loss:.5f})")

                # Save periodic checkpoint to Drive
                torch.save(
                    {
                        "step": global_step,
                        "epoch": epoch,
                        "val_loss": val_loss,
                        "best_val_loss": best_val_loss,
                        "model_state_dict": model.state_dict(),
                        "optimizer_state_dict": optimizer.state_dict(),
                        "scheduler_state_dict": scheduler.state_dict(),
                    },
                    ckpt_dir / f"checkpoint_step_{global_step}.pt",
                )

                model.train()

    summary = {
        "best_val_loss": best_val_loss,
        "truncation_rate": trunc_rate,
        "total_steps": total_steps,
        "history": history,
    }
    (ckpt_dir / "train_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def tune_thresholds(y_true_bin: np.ndarray, probs: np.ndarray) -> Dict[str, float]:
    """Tune F1-maximizing threshold per attribute on validation data."""
    thresholds: Dict[str, float] = {}
    grid = np.linspace(0.05, 0.95, 19)
    for idx, label in enumerate(LABEL_COLS):
        best_t, best_f1 = 0.5, -1.0
        for t in grid:
            score = f1_score(y_true_bin[:, idx], (probs[:, idx] >= t).astype(int), zero_division=0)
            if score > best_f1:
                best_f1 = score
                best_t = float(t)
        thresholds[label] = round(best_t, 4)
    return thresholds


def severity_level(toxicity_score: float, toxicity_threshold: float) -> str:
    """Map predicted toxicity score to None / Mild / Moderate / Severe."""
    if toxicity_score < toxicity_threshold:
        return "None"
    if toxicity_score < 0.67:
        return "Mild"
    if toxicity_score < 0.83:
        return "Moderate"
    return "Severe"


def evaluate_classification(
    y_true_bin: np.ndarray, probs: np.ndarray, thresholds: Dict[str, float]
) -> pd.DataFrame:
    """Per-attribute PR-AUC (primary), ROC-AUC, Precision, Recall, and F1."""
    rows = []
    for idx, label in enumerate(LABEL_COLS):
        t = thresholds[label]
        y_pred = (probs[:, idx] >= t).astype(int)
        has_pos = y_true_bin[:, idx].sum() > 0
        rows.append(
            {
                "attribute": label,
                "threshold": t,
                "pr_auc": average_precision_score(y_true_bin[:, idx], probs[:, idx]) if has_pos else 0.0,
                "roc_auc": roc_auc_score(y_true_bin[:, idx], probs[:, idx]) if has_pos else float("nan"),
                "precision": precision_score(y_true_bin[:, idx], y_pred, zero_division=0),
                "recall": recall_score(y_true_bin[:, idx], y_pred, zero_division=0),
                "f1": f1_score(y_true_bin[:, idx], y_pred, zero_division=0),
            }
        )
    return pd.DataFrame(rows)
