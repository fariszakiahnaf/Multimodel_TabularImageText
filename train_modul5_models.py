"""Train and save all 3 REAL Module 5 models (aligned faithfully with Modul 5 notebooks).

1. Task 1 — Image Classification (LabAssignment_Modul5_Task1.ipynb):
   - Dataset: Full Rock-Paper-Scissors `rps.zip` (2,520 images = 840 per class)
   - Split: 70% train (1,764) / 15% val (378) / 15% test (378), stratified
   - Model: MobileNetV2 Transfer Learning (Network Surgery: frozen ImageNet backbone +
     GlobalAveragePooling + Dropout(0.3) + Linear(1280, 3)), 160x160 RGB + augmentation
   - Output: models_modul5/image/mobilenetv2_rps.pt, metadata.json, samples/*.png

2. Task 2 — Text Classification (LabAssignment_Modul5_Task2.ipynb):
   - Dataset: Real 3-class English product reviews (`teks_real.csv`, zero synthetic templates)
   - Split: 70% train / 15% val / 15% test, stratified
   - Augmentation: Random Swap + Random Deletion on minority negative class
   - Model: Fine-Tuned BERT (`AutoModelForSequenceClassification` + WordPiece Tokenizer,
     max_length=128, AdamW, 3 epochs)
   - Output: models_modul5/text/bert_sentiment/ (HuggingFace save_pretrained),
     metadata.json, sample_reviews.csv

3. Task 3 — Tabular Classification (LabAssignment_Modul5_Task3.ipynb):
   - Dataset: Adult Census Income (14 features, LabelEncoder with 'Unknown' + StandardScaler)
   - Split: 70% train / 15% val / 15% test, stratified
   - Model: 2-Stage Transfer Learning PyTorch TabNet (`TabNetPretrainer` self-supervised
     pretraining_ratio=0.8 -> `TabNetClassifier(from_unsupervised=pretrainer)` +
     ClassificationSMOTE(p=0.2), n_d=16, n_a=16, n_steps=4, gamma=1.5, mask_type='entmax')
   - Output: models_modul5/tabular/tabnet_adult_income.zip, tabular_preprocessors.pkl,
     metadata.json, sample_tabular.csv
"""

from __future__ import annotations

import copy
import json
import os
import random
import re
import shutil
import sys
from collections import Counter
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from PIL import Image
from pytorch_tabnet.augmentations import ClassificationSMOTE
from pytorch_tabnet.pretraining import TabNetPretrainer
from pytorch_tabnet.tab_model import TabNetClassifier
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from torch.utils.data import DataLoader, Dataset
from torchvision import models, transforms
from transformers import AutoModelForSequenceClassification, AutoTokenizer, get_linear_schedule_with_warmup

SEED = 42
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)
torch.set_num_threads(max(1, os.cpu_count() or 4))

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data_cache"
MODELS_ROOT = BASE_DIR / "models_modul5"


# =============================================================================
# TASK 1: IMAGE CLASSIFICATION — MobileNetV2 Transfer Learning (2,520 Images)
# =============================================================================
def train_image_model() -> None:
    print("\n=== [1/3] Training Real Modul 5 Task 1: MobileNetV2 (Full 2,520 RPS Images) ===", flush=True)
    out_dir = MODELS_ROOT / "image"
    samples_dir = out_dir / "samples"
    out_dir.mkdir(parents=True, exist_ok=True)
    samples_dir.mkdir(parents=True, exist_ok=True)

    rps_root = DATA_DIR / "rps_full" / "rps"
    assert rps_root.exists(), f"Missing full RPS dataset at {rps_root}. Run download_datasets.py first."

    class_names = sorted([d.name for d in rps_root.iterdir() if d.is_dir()])
    assert class_names == ["paper", "rock", "scissors"], f"Unexpected classes: {class_names}"

    # Exact Modul 5 Task 1 split: 70% train / 15% val / 15% test per class (588 / 126 / 126)
    X_train_p, y_train = [], []
    X_val_p, y_val = [], []
    X_test_p, y_test = [], []
    for idx, cname in enumerate(class_names):
        cls_files = sorted((rps_root / cname).glob("*.png"))
        tr, tmp = train_test_split(cls_files, test_size=0.30, random_state=SEED)
        va, te = train_test_split(tmp, test_size=0.50, random_state=SEED)
        X_train_p.extend(tr)
        y_train.extend([idx] * len(tr))
        X_val_p.extend(va)
        y_val.extend([idx] * len(va))
        X_test_p.extend(te)
        y_test.extend([idx] * len(te))

    print(
        f"Split counts -> train: {len(X_train_p)}, val: {len(X_val_p)}, test: {len(X_test_p)} "
        f"(total: {len(X_train_p) + len(X_val_p) + len(X_test_p)})",
        flush=True,
    )

    # Save 2 real test-set images per class for one-click Streamlit gallery
    for f in samples_dir.glob("*.png"):
        f.unlink()
    per_class_saved = {c: 0 for c in class_names}
    sample_manifest = []
    # Deterministic shuffle of test indices so gallery shows varied hand poses
    rng = random.Random(SEED)
    test_pairs = list(zip(X_test_p, y_test))
    rng.shuffle(test_pairs)
    for p, lbl in test_pairs:
        cname = class_names[lbl]
        if per_class_saved[cname] < 2:
            per_class_saved[cname] += 1
            dest_name = f"{cname}_{per_class_saved[cname]}.png"
            shutil.copy(p, samples_dir / dest_name)
            sample_manifest.append({"file": dest_name, "true_label": cname})

    img_size = 160
    imagenet_mean = [0.485, 0.456, 0.406]
    imagenet_std = [0.229, 0.224, 0.225]

    eval_tf = transforms.Compose(
        [
            transforms.Resize((img_size, img_size)),
            transforms.ToTensor(),
            transforms.Normalize(mean=imagenet_mean, std=imagenet_std),
        ]
    )
    # Matching Modul 5 Task 1 Cell 16 augmentations: Flip H+V, Rotation ±20%, Zoom ±20%, Contrast ±20%
    aug_tf = transforms.Compose(
        [
            transforms.RandomResizedCrop(img_size, scale=(0.80, 1.0)),
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.RandomVerticalFlip(p=0.5),
            transforms.RandomRotation(20),
            transforms.ColorJitter(contrast=0.20),
            transforms.ToTensor(),
            transforms.Normalize(mean=imagenet_mean, std=imagenet_std),
        ]
    )

    backbone = models.mobilenet_v2(weights=models.MobileNet_V2_Weights.IMAGENET1K_V1)
    for param in backbone.features.parameters():
        param.requires_grad = False
    backbone.eval()

    def extract_features(img_paths: list[Path], tf, repeats: int = 1, label: str = "") -> torch.Tensor:
        feats_list = []
        batch_tensors = []
        total = len(img_paths) * repeats
        done = 0
        with torch.no_grad():
            for _ in range(repeats):
                for p in img_paths:
                    img = Image.open(p).convert("RGB")
                    batch_tensors.append(tf(img))
                    if len(batch_tensors) == 64:
                        x = torch.stack(batch_tensors)
                        f = backbone.features(x)
                        f = nn.functional.adaptive_avg_pool2d(f, (1, 1)).flatten(1)
                        feats_list.append(f)
                        done += len(batch_tensors)
                        batch_tensors.clear()
            if batch_tensors:
                x = torch.stack(batch_tensors)
                f = backbone.features(x)
                f = nn.functional.adaptive_avg_pool2d(f, (1, 1)).flatten(1)
                feats_list.append(f)
                done += len(batch_tensors)
        print(f"  Extracted {label}: {done}/{total} feature vectors", flush=True)
        return torch.cat(feats_list, dim=0)

    f_train_clean = extract_features(X_train_p, eval_tf, repeats=1, label="train (clean)")
    f_train_aug = extract_features(X_train_p, aug_tf, repeats=1, label="train (augmented)")
    X_train_feat = torch.cat([f_train_clean, f_train_aug], dim=0)
    y_train_tensor = torch.tensor(y_train * 2, dtype=torch.long)

    X_val_feat = extract_features(X_val_p, eval_tf, repeats=1, label="val")
    y_val_tensor = torch.tensor(y_val, dtype=torch.long)

    X_test_feat = extract_features(X_test_p, eval_tf, repeats=1, label="test")
    y_test_arr = np.array(y_test)

    # Exact Modul 5 Task 1 head: Dropout(0.3) -> Linear(1280, 3) (3,843 trainable params)
    classifier = nn.Sequential(
        nn.Dropout(p=0.3),
        nn.Linear(1280, len(class_names)),
    )
    optimizer = torch.optim.Adam(classifier.parameters(), lr=1e-3)
    criterion = nn.CrossEntropyLoss()

    history = {"train_loss": [], "val_loss": [], "train_acc": [], "val_acc": []}
    best_val_loss = float("inf")
    best_head_state = None
    patience_ctr = 0
    patience = 3

    for epoch in range(1, 16):
        classifier.train()
        perm = torch.randperm(len(X_train_feat))
        tr_loss_sum = 0.0
        tr_correct = 0
        for start in range(0, len(X_train_feat), 32):
            idx = perm[start : start + 32]
            xb, yb = X_train_feat[idx], y_train_tensor[idx]
            optimizer.zero_grad()
            logits = classifier(xb)
            loss = criterion(logits, yb)
            loss.backward()
            optimizer.step()
            tr_loss_sum += float(loss.item()) * len(yb)
            tr_correct += int((logits.argmax(dim=1) == yb).sum().item())

        classifier.eval()
        with torch.no_grad():
            val_logits = classifier(X_val_feat)
            val_loss = float(criterion(val_logits, y_val_tensor).item())
            val_acc = float((val_logits.argmax(dim=1) == y_val_tensor).float().mean().item())

        tr_loss = tr_loss_sum / len(X_train_feat)
        tr_acc = tr_correct / len(X_train_feat)
        history["train_loss"].append(round(tr_loss, 4))
        history["val_loss"].append(round(val_loss, 4))
        history["train_acc"].append(round(tr_acc, 4))
        history["val_acc"].append(round(val_acc, 4))
        print(
            f"  Epoch {epoch:02d} | train_loss={tr_loss:.4f} train_acc={tr_acc:.4f} | "
            f"val_loss={val_loss:.4f} val_acc={val_acc:.4f}",
            flush=True,
        )

        if val_loss < best_val_loss - 1e-4:
            best_val_loss = val_loss
            best_head_state = copy.deepcopy(classifier.state_dict())
            patience_ctr = 0
        else:
            patience_ctr += 1
            if patience_ctr >= patience:
                print(f"  EarlyStopping triggered at epoch {epoch} (best val_loss={best_val_loss:.4f})", flush=True)
                break

    if best_head_state is not None:
        classifier.load_state_dict(best_head_state)

    backbone.classifier = classifier
    backbone.eval()

    with torch.no_grad():
        test_logits = classifier(X_test_feat)
        test_loss = float(criterion(test_logits, torch.tensor(y_test, dtype=torch.long)).item())
        test_preds = test_logits.argmax(dim=1).numpy()

    acc = float(accuracy_score(y_test_arr, test_preds))
    f1_mac = float(f1_score(y_test_arr, test_preds, average="macro"))
    cm = confusion_matrix(y_test_arr, test_preds).tolist()
    report = classification_report(y_test_arr, test_preds, target_names=class_names, output_dict=True)

    torch.save(
        {
            "state_dict": backbone.state_dict(),
            "class_names": class_names,
            "img_size": img_size,
            "dropout": 0.3,
            "mean": imagenet_mean,
            "std": imagenet_std,
        },
        out_dir / "mobilenetv2_rps.pt",
    )

    total_params = sum(p.numel() for p in backbone.parameters())
    trainable_params = sum(p.numel() for p in classifier.parameters())

    metadata = {
        "task_name": "Task 1 — Image Classification (Transfer Learning)",
        "model_name": "MobileNetV2 (Network Surgery: Frozen ImageNet + Dropout 0.3 + Dense 3)",
        "dataset_name": "Rock-Paper-Scissors Full Dataset (2,520 Images, 840/Class)",
        "class_names": class_names,
        "img_size": [img_size, img_size],
        "num_train_images": len(X_train_p),
        "num_val_images": len(X_val_p),
        "num_test_images": len(X_test_p),
        "total_params": int(total_params),
        "trainable_params": int(trainable_params),
        "accuracy": round(acc, 4),
        "test_loss": round(test_loss, 4),
        "f1_macro": round(f1_mac, 4),
        "confusion_matrix": cm,
        "classification_report": report,
        "history": history,
        "samples": sample_manifest,
    }
    with open(out_dir / "metadata.json", "w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2)

    print(f"Task 1 DONE! Test Acc={acc:.4f}, Test Loss={test_loss:.4f}, F1 Macro={f1_mac:.4f}", flush=True)


# =============================================================================
# TASK 2: TEXT CLASSIFICATION — Real Fine-Tuned BERT (3-Class Sentiment)
# =============================================================================
def random_swap(sentence: str, n: int = 2, rng: random.Random | None = None) -> str:
    r = rng or random
    words = sentence.split()
    if len(words) < 2:
        return sentence
    for _ in range(n):
        i, j = r.sample(range(len(words)), 2)
        words[i], words[j] = words[j], words[i]
    return " ".join(words)


def random_deletion(sentence: str, p: float = 0.1, rng: random.Random | None = None) -> str:
    r = rng or random
    words = sentence.split()
    if len(words) <= 1:
        return sentence
    kept = [w for w in words if r.random() > p]
    return " ".join(kept) if kept else r.choice(words)


class ReviewDataset(Dataset):
    def __init__(self, texts: list[str], labels: list[int]):
        self.texts = texts
        self.labels = labels

    def __len__(self) -> int:
        return len(self.texts)

    def __getitem__(self, idx: int):
        return self.texts[idx], self.labels[idx]


def train_text_model() -> None:
    print("\n=== [2/3] Training Real Modul 5 Task 2: Fine-Tuned BERT (Real 3-Class Reviews) ===", flush=True)
    out_dir = MODELS_ROOT / "text"
    bert_out_dir = out_dir / "bert_sentiment"
    out_dir.mkdir(parents=True, exist_ok=True)

    # Remove legacy synthetic TF-IDF artifacts if present
    for legacy in ("tfidf_vectorizer.pkl", "sentiment_model.pkl"):
        (out_dir / legacy).unlink(missing_ok=True)

    teks_csv = DATA_DIR / "teks_real.csv"
    assert teks_csv.exists(), f"Missing real 3-class review dataset at {teks_csv}. Run download_datasets.py first."
    bert_cache = DATA_DIR / "hf_bert_pretrained"
    assert (bert_cache / "config.json").exists(), f"Missing pretrained BERT cache at {bert_cache}."

    class_names = ["negative", "neutral", "positive"]
    label2id = {s: i for i, s in enumerate(class_names)}
    id2label = {i: s for i, s in enumerate(class_names)}

    df = pd.read_csv(teks_csv)
    df = df.dropna(subset=["cleaned_review", "sentiments"]).copy()
    df["cleaned_review"] = df["cleaned_review"].astype(str).str.strip()
    df["sentiments"] = df["sentiments"].astype(str).str.strip().str.lower()
    df = df[df["sentiments"].isin(class_names)]
    df = df[df["cleaned_review"].str.len() > 0]
    df = df.drop_duplicates(subset=["cleaned_review"]).reset_index(drop=True)
    df["label"] = df["sentiments"].map(label2id)

    # Keep Modul 5 realistic scale (~13,100 unique reviews max for fast CPU fine-tuning)
    if len(df) > 13_100:
        df, _ = train_test_split(df, train_size=13_100, stratify=df["label"], random_state=SEED)
        df = df.reset_index(drop=True)

    print(f"Cleaned real reviews: {len(df)} | counts: {df['sentiments'].value_counts().to_dict()}", flush=True)

    # Exact Modul 5 Task 2 split: 70% train / 15% val / 15% test stratified
    X_train, X_tmp, y_train, y_tmp = train_test_split(
        df["cleaned_review"].tolist(),
        df["label"].tolist(),
        test_size=0.30,
        stratify=df["label"],
        random_state=SEED,
    )
    X_val, X_test, y_val, y_test = train_test_split(
        X_tmp, y_tmp, test_size=0.50, stratify=y_tmp, random_state=SEED
    )

    # Exact Modul 5 Task 2 text augmentation (Random Swap + Random Deletion)
    rng = random.Random(SEED)
    train_counts = Counter(y_train)
    max_cls_count = max(train_counts.values())
    aug_texts, aug_labels = [], []
    if train_counts[0] < 0.65 * max_cls_count:
        # Imbalanced case (like teks.csv): 2x augmentation on minority negative class
        for t, l in zip(X_train, y_train):
            if l == 0:
                aug_texts.extend([random_swap(t, 2, rng), random_deletion(t, 0.1, rng)])
                aug_labels.extend([l, l])
    else:
        # Balanced case: apply light 15% Random Swap / Random Deletion augmentation on negative class
        neg_indices = [i for i, l in enumerate(y_train) if l == 0]
        rng.shuffle(neg_indices)
        for i in neg_indices[: max(200, len(neg_indices) // 6)]:
            t = X_train[i]
            aug_texts.append(random_swap(t, 2, rng) if i % 2 == 0 else random_deletion(t, 0.1, rng))
            aug_labels.append(0)

    X_train_aug = X_train + aug_texts
    y_train_aug = y_train + aug_labels
    print(
        f"Split -> train: {len(X_train)} (+{len(aug_texts)} aug = {len(X_train_aug)}), "
        f"val: {len(X_val)}, test: {len(X_test)}",
        flush=True,
    )

    max_len = 128
    tokenizer = AutoTokenizer.from_pretrained(str(bert_cache))
    model = AutoModelForSequenceClassification.from_pretrained(
        str(bert_cache),
        num_labels=3,
        id2label=id2label,
        label2id=label2id,
    )

    def build_length_bucketed_batches(texts_list: list[str], labels_list: list[int], batch_size: int, shuffle: bool, seed_val: int):
        order = sorted(range(len(texts_list)), key=lambda i: len(texts_list[i]))
        batches = [order[s : s + batch_size] for s in range(0, len(order), batch_size)]
        if shuffle:
            r_b = random.Random(seed_val)
            r_b.shuffle(batches)
        return batches

    def encode_batch(texts_list: list[str], labels_list: list[int], idxs: list[int]):
        enc = tokenizer(
            [texts_list[i] for i in idxs],
            truncation=True,
            padding=True,
            max_length=max_len,
            return_tensors="pt",
        )
        enc["labels"] = torch.tensor([labels_list[i] for i in idxs], dtype=torch.long)
        return enc

    val_batches = build_length_bucketed_batches(X_val, y_val, batch_size=64, shuffle=False, seed_val=SEED)
    test_batches = build_length_bucketed_batches(X_test, y_test, batch_size=64, shuffle=False, seed_val=SEED)

    epochs = 3
    steps_per_epoch = (len(X_train_aug) + 31) // 32
    optimizer = torch.optim.AdamW(model.parameters(), lr=5e-5, weight_decay=0.01)
    total_steps = steps_per_epoch * epochs
    scheduler = get_linear_schedule_with_warmup(
        optimizer, num_warmup_steps=int(0.1 * total_steps), num_training_steps=total_steps
    )

    def evaluate_split(texts_list: list[str], labels_list: list[int], batches: list[list[int]]):
        model.eval()
        loss_sum = 0.0
        n_items = len(texts_list)
        all_probs = np.zeros((n_items, 3), dtype=np.float32)
        with torch.no_grad():
            for idxs in batches:
                batch = encode_batch(texts_list, labels_list, idxs)
                out = model(**batch)
                loss_sum += float(out.loss.item()) * len(idxs)
                probs = torch.softmax(out.logits, dim=-1).numpy()
                for loc, orig_i in enumerate(idxs):
                    all_probs[orig_i] = probs[loc]
        y_true_a = np.array(labels_list)
        y_pred_a = all_probs.argmax(axis=1)
        avg_loss = loss_sum / n_items
        acc_val = float(accuracy_score(y_true_a, y_pred_a))
        return avg_loss, acc_val, y_true_a, y_pred_a, all_probs

    history = {"train_loss": [], "val_loss": [], "train_acc": [], "val_acc": []}
    best_val_acc = -1.0
    best_state = None

    for ep in range(1, epochs + 1):
        model.train()
        train_batches = build_length_bucketed_batches(X_train_aug, y_train_aug, batch_size=32, shuffle=True, seed_val=SEED + ep)
        tr_loss_sum = 0.0
        tr_correct = 0
        tr_total = 0
        for step, idxs in enumerate(train_batches, start=1):
            batch = encode_batch(X_train_aug, y_train_aug, idxs)
            optimizer.zero_grad()
            out = model(**batch)
            loss = out.loss
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            scheduler.step()

            bs = len(idxs)
            tr_loss_sum += float(loss.item()) * bs
            tr_correct += int((out.logits.argmax(dim=-1) == batch["labels"]).sum().item())
            tr_total += bs
            if step % 100 == 0 or step == len(train_batches):
                print(
                    f"  Epoch {ep}/{epochs} step {step}/{len(train_batches)} "
                    f"loss={tr_loss_sum / tr_total:.4f} acc={tr_correct / tr_total:.4f}",
                    flush=True,
                )

        tr_loss = tr_loss_sum / tr_total
        tr_acc = tr_correct / tr_total
        val_loss, val_acc, _, _, _ = evaluate_split(X_val, y_val, val_batches)
        history["train_loss"].append(round(tr_loss, 4))
        history["val_loss"].append(round(val_loss, 4))
        history["train_acc"].append(round(tr_acc, 4))
        history["val_acc"].append(round(val_acc, 4))
        print(
            f"  >> Epoch {ep}/{epochs} summary | train_loss={tr_loss:.4f} train_acc={tr_acc:.4f} | "
            f"val_loss={val_loss:.4f} val_acc={val_acc:.4f}",
            flush=True,
        )
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            best_state = copy.deepcopy(model.state_dict())

    if best_state is not None:
        model.load_state_dict(best_state)

    test_loss, test_acc, y_true_arr, y_pred_arr, test_probs = evaluate_split(X_test, y_test, test_batches)
    f1_mac = float(f1_score(y_true_arr, y_pred_arr, average="macro"))
    cm = confusion_matrix(y_true_arr, y_pred_arr).tolist()
    report = classification_report(y_true_arr, y_pred_arr, target_names=class_names, output_dict=True)

    # Save fine-tuned BERT + tokenizer in standard HuggingFace format
    if bert_out_dir.exists():
        shutil.rmtree(bert_out_dir)
    model.save_pretrained(str(bert_out_dir))
    tokenizer.save_pretrained(str(bert_out_dir))

    # Extract top informative words per class from real training data (for evaluation display)
    stop_words = set(
        "the a an and or but to of in on for it is was this that i my me with as at be have has had "
        "are so very they you we its im ive dont just would could one get got all can will from out "
        "up when if about than into more some only them there were been their what which who how".split()
    )
    class_word_counts = {c: Counter() for c in class_names}
    for txt, lbl in zip(X_train, y_train):
        cname = class_names[lbl]
        for w in re.findall(r"[a-z]{3,}", txt.lower()):
            if w not in stop_words:
                class_word_counts[cname][w] += 1
    top_keywords = {
        cname: [{"term": term, "count": int(cnt)} for term, cnt in class_word_counts[cname].most_common(12)]
        for cname in class_names
    }

    # Pick realistic high-confidence examples directly from real test set (zero fabricated strings!)
    sample_reviews = []
    label_titles = {"positive": "Positive Example", "neutral": "Neutral Example", "negative": "Negative Example"}
    for cls_idx, cname in [(2, "positive"), (1, "neutral"), (0, "negative")]:
        cands = [
            (float(test_probs[i, cls_idx]), X_test[i])
            for i in range(len(X_test))
            if y_true_arr[i] == cls_idx and y_pred_arr[i] == cls_idx and 45 <= len(X_test[i]) <= 220
        ]
        cands.sort(reverse=True)
        chosen_txt = cands[0][1] if cands else X_test[0]
        sample_reviews.append({"label": label_titles[cname], "text": chosen_txt})

    # Sample batch CSV from real held-out test set (2 per class)
    batch_rows = []
    for cls_idx in (2, 1, 0):
        picked = [X_test[i] for i in range(len(X_test)) if y_true_arr[i] == cls_idx and 35 <= len(X_test[i]) <= 180][:2]
        batch_rows.extend(picked)
    pd.DataFrame({"review": batch_rows}).to_csv(out_dir / "sample_reviews.csv", index=False)

    total_params = sum(p.numel() for p in model.parameters())
    metadata = {
        "task_name": "Task 2 — Text Classification (Fine-Tuned BERT)",
        "model_name": "Fine-Tuned BERT Transformer (BertForSequenceClassification, WordPiece)",
        "backbone_id": "google/bert_uncased_L-4_H-256_A-4",
        "dataset_name": "Real 3-Class Product Reviews (Zero Synthetic Templates)",
        "class_names": class_names,
        "vocab_size": int(tokenizer.vocab_size),
        "max_length": max_len,
        "total_params": int(total_params),
        "num_samples": int(len(df)),
        "num_train": int(len(X_train)),
        "num_train_aug": int(len(X_train_aug)),
        "num_val": int(len(X_val)),
        "num_test": int(len(X_test)),
        "accuracy": round(test_acc, 4),
        "test_loss": round(test_loss, 4),
        "f1_macro": round(f1_mac, 4),
        "confusion_matrix": cm,
        "classification_report": report,
        "history": history,
        "top_keywords": top_keywords,
        "sample_reviews": sample_reviews,
    }
    with open(out_dir / "metadata.json", "w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2)

    print(f"Task 2 DONE! Test Acc={test_acc:.4f}, Test Loss={test_loss:.4f}, F1 Macro={f1_mac:.4f}", flush=True)


# =============================================================================
# TASK 3: TABULAR CLASSIFICATION — Real 2-Stage PyTorch TabNet (Adult Income)
# =============================================================================
def train_tabular_model() -> None:
    print("\n=== [3/3] Training Real Modul 5 Task 3: PyTorch TabNet (Pretrainer + Classifier) ===", flush=True)
    out_dir = MODELS_ROOT / "tabular"
    out_dir.mkdir(parents=True, exist_ok=True)

    # Remove legacy GradientBoosting artifact if present
    (out_dir / "tabular_model.pkl").unlink(missing_ok=True)

    tab_path = DATA_DIR / "tabular.csv" if (DATA_DIR / "tabular.csv").exists() else DATA_DIR / "adult_income.csv"
    df = pd.read_csv(tab_path)
    df = df.rename(
        columns={
            "education-num": "educational-num",
            "sex": "gender",
            "class": "income_>50K",
        }
    )
    df = df.drop_duplicates().reset_index(drop=True)

    target_col = "income_>50K"
    if df[target_col].dtype == object or str(df[target_col].dtype) == "category":
        df[target_col] = (df[target_col].astype(str).str.strip() == ">50K").astype(int)
    else:
        df[target_col] = df[target_col].astype(int)

    num_cols = [
        "age",
        "fnlwgt",
        "educational-num",
        "capital-gain",
        "capital-loss",
        "hours-per-week",
    ]
    cat_cols = [
        "workclass",
        "education",
        "marital-status",
        "occupation",
        "relationship",
        "race",
        "gender",
        "native-country",
    ]
    features = num_cols + cat_cols

    for col in cat_cols:
        df[col] = df[col].fillna("Unknown").astype(str).str.strip()
        df.loc[df[col].isin(["", "?", "nan", "None"]), col] = "Unknown"
    for col in num_cols:
        df[col] = pd.to_numeric(df[col], errors="coerce").fillna(df[col].median())

    # Preserve raw DataFrame for presets/stats before encoding
    df_raw = df[features].copy()

    encoders: dict[str, LabelEncoder] = {}
    cat_options: dict[str, list[str]] = {}
    for col in cat_cols:
        le = LabelEncoder()
        vals = sorted(set(df[col].unique().tolist() + ["Unknown"]))
        le.fit(vals)
        encoders[col] = le
        cat_options[col] = le.classes_.tolist()
        df[col] = le.transform(df[col])

    cat_idxs = [features.index(c) for c in cat_cols]
    cat_dims = [len(encoders[c].classes_) for c in cat_cols]
    num_idx = [features.index(c) for c in num_cols]

    X_all = df[features].values.astype(np.float64)
    y_all = df[target_col].values.astype(int)
    indices = np.arange(len(df))

    # Exact Modul 5 Task 3 split: 70% train / 15% val / 15% test stratified
    idx_train, idx_tmp, y_train, y_tmp = train_test_split(
        indices, y_all, test_size=0.30, stratify=y_all, random_state=SEED
    )
    idx_val, idx_test, y_val, y_test = train_test_split(
        idx_tmp, y_tmp, test_size=0.50, stratify=y_tmp, random_state=SEED
    )

    X_train = X_all[idx_train].copy()
    X_val = X_all[idx_val].copy()
    X_test = X_all[idx_test].copy()

    scaler = StandardScaler().fit(X_train[:, num_idx])
    for part in (X_train, X_val, X_test):
        part[:, num_idx] = scaler.transform(part[:, num_idx])

    print(
        f"Split -> train: {len(y_train)}, val: {len(y_val)}, test: {len(y_test)} | >50K={y_all.mean():.1%}",
        flush=True,
    )

    aug = ClassificationSMOTE(p=0.2, seed=SEED)
    tabnet_params = dict(
        n_d=16,
        n_a=16,
        n_steps=4,
        gamma=1.5,
        cat_idxs=cat_idxs,
        cat_dims=cat_dims,
        cat_emb_dim=4,
        optimizer_fn=torch.optim.Adam,
        optimizer_params=dict(lr=2e-2),
        mask_type="entmax",
        seed=SEED,
        device_name="cpu",
        verbose=5,
    )

    print("  Stage 1: Self-Supervised TabNetPretrainer (pretraining_ratio=0.8)...", flush=True)
    pretrainer = TabNetPretrainer(**tabnet_params)
    pretrainer.fit(
        X_train=X_train,
        eval_set=[X_val],
        pretraining_ratio=0.8,
        max_epochs=30,
        patience=5,
        batch_size=1024,
        virtual_batch_size=128,
    )

    print("  Stage 2: Fine-Tuning TabNetClassifier (from_unsupervised=pretrainer + SMOTE)...", flush=True)
    clf = TabNetClassifier(
        **tabnet_params,
        scheduler_fn=torch.optim.lr_scheduler.StepLR,
        scheduler_params=dict(step_size=10, gamma=0.9),
    )
    clf.fit(
        X_train=X_train,
        y_train=y_train,
        eval_set=[(X_train, y_train), (X_val, y_val)],
        eval_name=["train", "valid"],
        eval_metric=["logloss", "accuracy"],
        max_epochs=50,
        patience=10,
        batch_size=1024,
        virtual_batch_size=128,
        augmentations=aug,
        from_unsupervised=pretrainer,
    )

    y_pred = clf.predict(X_test)
    y_prob = clf.predict_proba(X_test)[:, 1]

    acc = float(accuracy_score(y_test, y_pred))
    f1_mac = float(f1_score(y_test, y_pred, average="macro"))
    roc_auc = float(roc_auc_score(y_test, y_prob))
    cm = confusion_matrix(y_test, y_pred).tolist()
    class_names = ["<=50K", ">50K"]
    report = classification_report(y_test, y_pred, target_names=class_names, output_dict=True)

    feature_importance = sorted(
        [
            {"feature": col, "importance": round(float(imp), 5)}
            for col, imp in zip(features, clf.feature_importances_)
        ],
        key=lambda x: x["importance"],
        reverse=True,
    )

    num_stats = {}
    for col in num_cols:
        num_stats[col] = {
            "min": int(df_raw[col].min()),
            "max": int(df_raw[col].max()),
            "median": int(df_raw[col].median()),
            "mean": round(float(df_raw[col].mean()), 2),
        }

    edu_map = (
        df_raw.groupby("education")["educational-num"]
        .agg(lambda s: int(s.mode().iloc[0]))
        .to_dict()
    )

    X_test_raw = df_raw.iloc[idx_test].reset_index(drop=True)
    high_idx = int(np.argmax(y_prob))
    low_idx = int(np.argmin(y_prob))
    mid_idx = int(np.argmin(np.abs(y_prob - 0.5)))

    def row_to_dict(raw_row: pd.Series) -> dict:
        d = {}
        for col in features:
            val = raw_row[col]
            d[col] = int(val) if col in num_cols else str(val)
        return d

    presets = {
        "high_income": {
            "label": "Profil >50K (Executive / Doctorate)",
            "values": row_to_dict(X_test_raw.iloc[high_idx]),
        },
        "low_income": {
            "label": "Profil <=50K (Entry-Level / Part-Time)",
            "values": row_to_dict(X_test_raw.iloc[low_idx]),
        },
        "borderline": {
            "label": "Profil Borderline (~50% Probabilitas)",
            "values": row_to_dict(X_test_raw.iloc[mid_idx]),
        },
    }

    # Save real TabNet zip model & preprocessing bundle
    model_prefix = out_dir / "tabnet_adult_income"
    saved_zip = clf.save_model(str(model_prefix))
    print(f"  Saved TabNet checkpoint: {saved_zip}", flush=True)

    joblib.dump(
        {
            "scaler": scaler,
            "encoders": encoders,
            "num_cols": num_cols,
            "cat_cols": cat_cols,
            "feature_cols": features,
            "num_idx": num_idx,
            "cat_idxs": cat_idxs,
            "cat_dims": cat_dims,
        },
        out_dir / "tabular_preprocessors.pkl",
    )

    X_test_raw.head(12).to_csv(out_dir / "sample_tabular.csv", index=False)

    h = clf.history
    history = {
        "train_acc": [round(float(v), 4) for v in h["train_accuracy"]],
        "val_acc": [round(float(v), 4) for v in h["valid_accuracy"]],
        "train_loss": [round(float(v), 4) for v in h["train_logloss"]],
        "val_loss": [round(float(v), 4) for v in h["valid_logloss"]],
        "best_epoch": int(clf.best_epoch),
    }

    metadata = {
        "task_name": "Task 3 — Tabular Classification (TabNet Transfer Learning)",
        "model_name": "PyTorch TabNet (Self-Supervised Pretrainer + Fine-Tuned Classifier)",
        "dataset_name": f"UCI Adult Census Income ({len(df):,} rows, 14 features)",
        "class_names": class_names,
        "num_samples": int(len(df)),
        "num_train": int(len(y_train)),
        "num_val": int(len(y_val)),
        "num_test": int(len(y_test)),
        "num_cols": num_cols,
        "cat_cols": cat_cols,
        "feature_cols": features,
        "cat_options": cat_options,
        "num_stats": num_stats,
        "education_num_map": edu_map,
        "accuracy": round(acc, 4),
        "f1_macro": round(f1_mac, 4),
        "roc_auc": round(roc_auc, 4),
        "confusion_matrix": cm,
        "classification_report": report,
        "feature_importance": feature_importance,
        "history": history,
        "presets": presets,
    }
    with open(out_dir / "metadata.json", "w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2)

    print(f"Task 3 DONE! Test Acc={acc:.4f}, F1 Macro={f1_mac:.4f}, ROC-AUC={roc_auc:.4f}", flush=True)


def main() -> None:
    targets = set(sys.argv[1:]) if len(sys.argv) > 1 else {"image", "text", "tabular"}
    if "image" in targets:
        train_image_model()
    if "text" in targets:
        train_text_model()
    if "tabular" in targets:
        train_tabular_model()
    print("\nSelected real Module 5 models trained and saved successfully!", flush=True)


if __name__ == "__main__":
    main()
