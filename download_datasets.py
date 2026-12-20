"""Download real public datasets & pretrained weights matching Module 5 Tasks 1, 2, and 3.

1. Task 1 (Image): Official TensorFlow Rock-Paper-Scissors full dataset `rps.zip`
   (2,520 images = 840 per class: paper, rock, scissors — exact match for Modul 5 `citra.zip`).
2. Task 2 (Text): Real 3-class English product review sentiment dataset (`teks.csv` /
   `cleaned_reviews.csv` 17,340 rows, or official HuggingFace 3-class Amazon/Product reviews —
   100% genuine human reviews, zero synthetic templates) + Google pretrained BERT weights.
3. Task 3 (Tabular): UCI Adult Census Income dataset (`adult_income.csv`, 14 features + target).
"""

from __future__ import annotations

import json
import urllib.request
import zipfile
from pathlib import Path

import pandas as pd
from sklearn.datasets import fetch_openml

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data_cache"
DATA_DIR.mkdir(parents=True, exist_ok=True)

BERT_PRETRAINED_ID = "google/bert_uncased_L-4_H-256_A-4"


def download_file(url: str, dest: Path, min_bytes: int = 10_000) -> bool:
    if dest.exists() and dest.stat().st_size > min_bytes:
        print(f"Already exists: {dest.name} ({dest.stat().st_size / 1e6:.2f} MB)")
        return True
    print(f"Downloading {url} -> {dest.name} ...")
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    with urllib.request.urlopen(req, timeout=180) as resp, open(dest, "wb") as out:
        while True:
            chunk = resp.read(1024 * 256)
            if not chunk:
                break
            out.write(chunk)
    print(f"Downloaded {dest.name} ({dest.stat().st_size / 1e6:.2f} MB)")
    return True


def fetch_real_3class_reviews() -> Path:
    """Download genuine 3-class English product reviews (exact teks.csv if mirrored, else real HF Amazon reviews)."""
    teks_csv = DATA_DIR / "teks_real.csv"
    if teks_csv.exists() and teks_csv.stat().st_size > 100_000:
        print(f"Already exists: {teks_csv.name} ({teks_csv.stat().st_size / 1e6:.2f} MB)")
        return teks_csv

    # 1. Try finding exact 17,340-row `cleaned_reviews.csv` on known GitHub repositories
    github_repos = [
        "ahmedm-sallam/Text-Classification-using-RNN-and-Word-Embeddings",
        "ahmedm-sallam/Sentiment-Analysis-ML-Models",
    ]
    for repo in github_repos:
        for branch in ("main", "master"):
            api_url = f"https://api.github.com/repos/{repo}/git/trees/{branch}?recursive=1"
            try:
                req = urllib.request.Request(api_url, headers={"User-Agent": "Mozilla/5.0"})
                with urllib.request.urlopen(req, timeout=20) as resp:
                    tree = json.loads(resp.read().decode("utf-8"))
                for item in tree.get("tree", []):
                    p = item.get("path", "")
                    if p.lower().endswith(".csv") and ("review" in p.lower() or "clean" in p.lower() or "teks" in p.lower() or "sentiment" in p.lower()):
                        raw_url = f"https://raw.githubusercontent.com/{repo}/{branch}/{urllib.request.quote(p)}"
                        tmp_path = DATA_DIR / "_candidate_reviews.csv"
                        download_file(raw_url, tmp_path, min_bytes=50_000)
                        df_cand = pd.read_csv(tmp_path)
                        cols = {c.lower().strip() for c in df_cand.columns}
                        if {"sentiments", "cleaned_review"}.issubset(cols) and len(df_cand) >= 5000:
                            df_cand.to_csv(teks_csv, index=False)
                            tmp_path.unlink(missing_ok=True)
                            print(f"Found exact Modul 5 teks.csv mirror from {repo}/{p}: shape={df_cand.shape}")
                            return teks_csv
                        tmp_path.unlink(missing_ok=True)
            except Exception as exc:
                print(f"GitHub check skipped for {repo} ({branch}): {exc}")

    # 2. Fallback: Genuine 3-class English Amazon product reviews via HuggingFace Hub
    #    (SetFit/amazon_reviews_multi_en: stars 0,1 -> negative, 2 -> neutral, 3,4 -> positive)
    try:
        ds_name = "SetFit/amazon_reviews_multi_en"
        rows = []
        for split_file in ("train.jsonl", "validation.jsonl", "test.jsonl"):
            url = f"https://huggingface.co/datasets/{ds_name}/resolve/main/{split_file}"
            dest = DATA_DIR / f"_hf_{split_file}"
            download_file(url, dest, min_bytes=10_000)
            with open(dest, "r", encoding="utf-8") as f:
                for line in f:
                    obj = json.loads(line)
                    txt = str(obj.get("text", "")).strip()
                    lbl = obj.get("label")
                    if not txt or lbl is None:
                        continue
                    lbl_int = int(lbl)
                    if lbl_int in (0, 1):
                        sent = "negative"
                    elif lbl_int == 2:
                        sent = "neutral"
                    elif lbl_int in (3, 4):
                        sent = "positive"
                    else:
                        continue
                    rows.append({"sentiments": sent, "cleaned_review": txt, "review_score": float(lbl_int + 1)})
            dest.unlink(missing_ok=True)
        if len(rows) >= 5000:
            df_real = pd.DataFrame(rows)
            df_real = (
                df_real.groupby("sentiments", group_keys=False)
                .apply(lambda g: g.sample(min(len(g), 6000), random_state=42))
                .reset_index(drop=True)
            )
            df_real["cleaned_review_length"] = df_real["cleaned_review"].str.split().str.len()
            df_real.to_csv(teks_csv, index=False)
            print(f"Downloaded real 3-class Amazon product reviews ({ds_name}): shape={df_real.shape}")
            print(df_real["sentiments"].value_counts().to_dict())
            return teks_csv
    except Exception as exc:
        print(f"HF SetFit/amazon_reviews_multi_en skipped: {exc}")

    # 3. Secondary Fallback: HuggingFace datasets-server parquet for real 3-class sentiment (`cardiffnlp/tweet_eval`)
    try:
        api_url = "https://datasets-server.huggingface.co/parquet?dataset=cardiffnlp/tweet_eval&config=sentiment"
        req = urllib.request.Request(api_url, headers={"User-Agent": "Mozilla/5.0"})
        with urllib.request.urlopen(req, timeout=30) as resp:
            info = json.loads(resp.read().decode("utf-8"))
        lbl_map = {0: "negative", 1: "neutral", 2: "positive"}
        dfs = []
        for pf in info.get("parquet_files", []):
            p_url = pf["url"]
            p_dest = DATA_DIR / f"_hf_te_{pf['split']}_{pf['filename']}"
            download_file(p_url, p_dest, min_bytes=1000)
            part = pd.read_parquet(p_dest)
            part = part.rename(columns={"text": "cleaned_review"})
            part["sentiments"] = part["label"].map(lbl_map)
            part["review_score"] = part["label"].map({0: 1.0, 1: 3.0, 2: 5.0})
            dfs.append(part[["sentiments", "cleaned_review", "review_score"]])
            p_dest.unlink(missing_ok=True)
        if dfs:
            df_real = pd.concat(dfs, ignore_index=True).dropna(subset=["sentiments", "cleaned_review"])
            df_real = (
                df_real.groupby("sentiments", group_keys=False)
                .apply(lambda g: g.sample(min(len(g), 5000), random_state=42))
                .reset_index(drop=True)
            )
            df_real["cleaned_review_length"] = df_real["cleaned_review"].str.split().str.len()
            df_real.to_csv(teks_csv, index=False)
            print(f"Downloaded real 3-class sentiment (cardiffnlp/tweet_eval): shape={df_real.shape}")
            return teks_csv
    except Exception as exc:
        print(f"HF tweet_eval fallback skipped: {exc}")

    raise RuntimeError("Could not download a real 3-class English review dataset.")


def main() -> None:
    # 1. Task 1 Image Dataset: Official full TensorFlow Rock-Paper-Scissors `rps.zip` (2,520 images = 840/class)
    rps_full_zip = DATA_DIR / "rps.zip"
    download_file(
        "https://storage.googleapis.com/download.tensorflow.org/data/rps.zip",
        rps_full_zip,
        min_bytes=100_000_000,
    )
    rps_full_dir = DATA_DIR / "rps_full"
    if not (rps_full_dir / "rps" / "paper").exists():
        print("Extracting rps.zip (2,520 images)...")
        with zipfile.ZipFile(rps_full_zip, "r") as zf:
            zf.extractall(rps_full_dir)
        print("Extracted rps.zip successfully.")
    else:
        print("rps_full already extracted.")

    # Pre-download MobileNetV2 ImageNet weights into local torch cache
    import torchvision.models as tv_models

    print("Ensuring MobileNetV2 ImageNet weights are cached...")
    _ = tv_models.mobilenet_v2(weights=tv_models.MobileNet_V2_Weights.IMAGENET1K_V1)
    print("MobileNetV2 weights ready.")

    # 2. Task 2 Text Dataset + Pretrained BERT weights
    fetch_real_3class_reviews()

    bert_cache = DATA_DIR / "hf_bert_pretrained"
    if not (bert_cache / "config.json").exists():
        from transformers import AutoModelForSequenceClassification, AutoTokenizer

        print(f"Downloading pretrained BERT ({BERT_PRETRAINED_ID}) into local cache...")
        tok = AutoTokenizer.from_pretrained(BERT_PRETRAINED_ID)
        tok.save_pretrained(bert_cache)
        mdl = AutoModelForSequenceClassification.from_pretrained(BERT_PRETRAINED_ID, num_labels=3)
        mdl.save_pretrained(bert_cache)
        print(f"Saved pretrained BERT to {bert_cache}")
    else:
        print("Pretrained BERT cache already exists.")

    # 3. Task 3 Tabular Dataset: UCI Adult Census Income
    adult_csv = DATA_DIR / "adult_income.csv"
    if not adult_csv.exists():
        print("Fetching UCI Adult Income dataset from OpenML...")
        adult = fetch_openml("adult", version=2, as_frame=True, parser="auto")
        adult.frame.to_csv(adult_csv, index=False)
        print(f"Saved adult_income.csv: {adult.frame.shape}")
    else:
        print(f"Already exists: {adult_csv.name}")


if __name__ == "__main__":
    main()
