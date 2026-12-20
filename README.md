# Modul 6 - Lab Assignment: Multi-Modal ML Studio (Streamlit)

Project Lab Assignment Modul 6 (Web Model Deployment) ini mengintegrasikan **3 model asli Modul 5** (*MobileNetV2 Transfer Learning*, *Fine-Tuned BERT*, dan *PyTorch TabNet 2-Tahap*) serta **1 Extra Model** (*Breast Cancer Wisconsin Diagnostic*) ke dalam satu aplikasi web interaktif **100% Streamlit** dengan antarmuka **Carousel Card** matte bebas neon, efek transisi **Card Retak & Pecah (Crack & Shatter)**, dan ruang uji model yang nyaman.

## Struktur Project

```text
lab_assignment/
├── streamlit_app/
│   └── app.py                          # Dashboard Streamlit (Carousel Card + Crack & Shatter + 4 Model Workspace)
├── modul5_notebooks/                   # Arsip 3 notebook asli Modul 5 (Task 1, Task 2, Task 3)
├── models_modul5/
│   ├── image/                          # mobilenetv2_rps.pt, metadata.json, samples/*.png
│   ├── text/                           # bert_sentiment/ (Fine-Tuned BERT + WordPiece Tokenizer), metadata.json, sample_reviews.csv
│   └── tabular/                        # tabnet_adult_income.zip, tabular_preprocessors.pkl, metadata.json, sample_tabular.csv
├── models_extra/
│   ├── scaler.pkl                      # StandardScaler (30 fitur klinis)
│   ├── extra_model.pkl                 # Model terbaik (Logistic Regression)
│   ├── metadata.json                   # Benchmark 3 model, feature stats, & preset klinis
│   └── sample_batch.csv                # Contoh CSV untuk uji Batch Prediction
├── download_datasets.py                # Pengunduh dataset asli Modul 5 (rps.zip 2.520 gambar, teks.csv 17.340 ulasan, Adult Income, BERT)
├── train_modul5_models.py              # Script training 3 model asli Modul 5 (MobileNetV2, BERT, TabNet)
├── train_extra_model.py                # Script training & benchmark 3 model Extra Experiment
└── pyproject.toml                      # Konfigurasi & script PDM
```

## Ringkasan Model Asli & Hasil Evaluasi

| Kategori | Dataset Riil | Preprocessing Tersimpan | Arsitektur Model (Asli Modul 5) | Test Accuracy |
|---|---|---|---|---|
| **Task 1 — Image** | Rock-Paper-Scissors Full (`2.520` gambar: 840/kelas, split 70/15/15) | RGB + Resize `160×160` + ImageNet Norm | **MobileNetV2 Network Surgery** (Frozen Backbone + `Dropout(0.3)` + Dense 3) | **100.00%** (Loss 0.0064) |
| **Task 2 — Text** | Amazon Product Reviews (`teks.csv`: 17.340 baris → `13.100` unik, 3 kelas riil) | WordPiece Tokenizer (`max_length=128`) + Random Swap & Deletion | **Fine-Tuned BERT** (`BertForSequenceClassification`, 3 epoch) | **84.27%** (F1 Macro 0.7748) |
| **Task 3 — Tabular** | UCI Adult Census Income (`48.790` baris, 14 fitur, split 70/15/15) | `LabelEncoder` (`Unknown`) + `StandardScaler` (`.pkl`) | **PyTorch TabNet 2-Tahap** (`TabNetPretrainer` → `TabNetClassifier` + SMOTE) | **85.93%** (ROC-AUC 0.9147) |
| **Extra Model** | Breast Cancer Wisconsin Diagnostic (`569` pasien, 30 fitur klinis) | `StandardScaler` 30 Fitur (`.pkl`) | **Logistic Regression** (terbaik vs RF & GB) | **98.25%** (ROC-AUC 0.9954) |

## Cara Menjalankan

Dari folder `lab_assignment/`:

```powershell
pdm run streamlit-app
```
*(Atau `pdm run start`)* — kemudian buka browser ke `http://localhost:8501`.

### Melatih Ulang Model (Opsional)
```powershell
python download_datasets.py
pdm run train-modul5
pdm run train-extra
```
