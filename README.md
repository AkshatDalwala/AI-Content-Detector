# AI Content Detector

Detects AI-generated **images** and **text** using models built and trained **from scratch** in PyTorch. No pretrained weights or pretrained tokenizers are used anywhere.

| Detector | Model | Dataset | Test accuracy |
|---|---|---|---|
| Image (real vs. AI-generated) | Custom 4-block CNN (~390K params) | CIFAKE | **95.46%** |
| Text (human vs. ChatGPT) | Custom Transformer encoder (~7.35M params) | HC3 | **98.33%** |
| Text (human vs. 11 LLMs, 8 domains) | Same Transformer architecture | RAID | **93.79%** |
| Text, cross-dataset | RAID-trained model, no retraining | HC3 test set | 58.78% |

> **Note:** The cross-dataset result shows that a model that scores well on its own benchmark does not automatically generalise to text from a different source. See [Limitations](#limitations).

---

## Results

All numbers below come from the held-out **test** splits and are reproduced from the files in [`logs/`](logs/).

### 1. Image detector: CIFAKE

`CustomImageCNN` trained on 32×32 CIFAKE images (real CIFAR-10 photos vs. Stable Diffusion images). Best checkpoint: epoch 7.

| Class | Precision | Recall | F1 | Support |
|---|---|---|---|---|
| FAKE (AI-generated) | 0.9449 | 0.9655 | 0.9551 | 10,000 |
| REAL | 0.9647 | 0.9437 | 0.9541 | 10,000 |
| **Accuracy** | | | **0.9546** | 20,000 |
| Macro avg | 0.9548 | 0.9546 | 0.9546 | 20,000 |

Confusion matrix (rows = true, columns = predicted):

|  | Pred FAKE | Pred REAL |
|---|---|---|
| **FAKE** | 9,655 | 345 |
| **REAL** | 563 | 9,437 |

Source: [`logs/cnn_test_report.txt`](logs/cnn_test_report.txt)

### 2. Text detector: HC3 (human vs. ChatGPT)

`CustomTextTransformer` trained on HC3 answers. The split is done **by question**, so answers to the same question never appear in both train and test. Best checkpoint: epoch 6 (validation accuracy 98.53%).

| Class | Precision | Recall | F1 | Support |
|---|---|---|---|---|
| Human | 0.9786 | 0.9882 | 0.9834 | 2,637 |
| AI-generated | 0.9881 | 0.9784 | 0.9832 | 2,637 |
| **Accuracy** | | | **0.9833** | 5,274 |
| Macro avg | 0.9834 | 0.9833 | 0.9833 | 5,274 |

Confusion matrix:

|  | Pred Human | Pred AI |
|---|---|---|
| **Human** | 2,606 | 31 |
| **AI** | 57 | 2,580 |

Source: [`logs/text_test_report.txt`](logs/text_test_report.txt)

### 3. Text detector: RAID (multi-model, multi-domain)

The same Transformer architecture trained on a cleaned, deduplicated, **domain-balanced** subset of RAID, covering 8 domains (abstracts, books, news, reddit, wiki, recipes, poetry, reviews) and 11 generator models (GPT-2/3/4, ChatGPT, Llama-chat, Mistral, MPT, Cohere and others). Best checkpoint (lowest validation loss): epoch 1.

| Class | Precision | Recall | F1 | Support |
|---|---|---|---|---|
| Human | 0.9154 | 0.9649 | 0.9395 | 2,366 |
| AI-generated | 0.9629 | 0.9108 | 0.9361 | 2,366 |
| **Accuracy** | | | **0.9379** | 4,732 |
| Macro avg | 0.9392 | 0.9379 | 0.9378 | 4,732 |

Confusion matrix:

|  | Pred Human | Pred AI |
|---|---|---|
| **Human** | 2,283 | 83 |
| **AI** | 211 | 2,155 |

**Accuracy by text length (RAID test):**

| Length | Count | Accuracy |
|---|---|---|
| 1–50 words | 27 | 81.48% |
| 51–100 words | 268 | 96.27% |
| 101–200 words | 1,965 | 92.72% |
| 201–500 words | 2,364 | 94.54% |
| 501+ words | 108 | 93.52% |

Sources: [`logs/raid_text_test_report.txt`](logs/raid_text_test_report.txt), [`logs/raid_length_group_evaluation.csv`](logs/raid_length_group_evaluation.csv)

#### Probability calibration

Temperature scaling (T = **1.3246**) was fitted on the validation set and then evaluated on the test set. Accuracy is unchanged, but the confidence scores are much better calibrated:

| Metric | Before | After |
|---|---|---|
| Accuracy | 93.79% | 93.79% |
| Log loss | 0.1719 | 0.1652 |
| Brier score | 0.0979 | 0.0956 |
| Expected Calibration Error (ECE) | 0.0220 | **0.0095** |
| Mean confidence | 95.81% | 93.71% |

Source: [`logs/raid_calibration_test_report.json`](logs/raid_calibration_test_report.json)

#### Formatting-controlled variant

A second RAID model was trained on text with HTML and Markdown formatting cues stripped out ([`prepare_raid_controlled_dataset.py`](prepare_raid_controlled_dataset.py)), to check whether the model was relying on formatting rather than writing style. It reached a best **validation** accuracy of **94.21%** (epoch 2). It has not yet been evaluated on the test set.

Source: [`logs/raid_controlled_text_training_history.csv`](logs/raid_controlled_text_training_history.csv)

### 4. Cross-dataset generalisation: RAID model on HC3

The RAID-trained model was evaluated on the HC3 test set **without any retraining or HC3-specific calibration**.

| Metric | Value |
|---|---|
| Accuracy | 58.78% |
| Macro F1 | 58.74% |
| Human recall | 61.77% |
| AI recall | 55.78% |
| Unknown-token rate | 4.82% |

Raising the decision threshold to 0.70 increases accuracy only to 61.22% ([`logs/raid_hc3_threshold_comparison.csv`](logs/raid_hc3_threshold_comparison.csv)), so the gap is a **distribution shift** problem, not a threshold problem. The model does best on long HC3 answers (201–500 words: 71.55%) and worst on short ones (1–50 words: 42.00%).

Source: [`logs/raid_on_hc3_report.txt`](logs/raid_on_hc3_report.txt), [`logs/raid_on_hc3_length_groups.csv`](logs/raid_on_hc3_length_groups.csv)

---

## Model architectures

### `CustomImageCNN` ([`src/image_detector/cnn.py`](src/image_detector/cnn.py))

- 4 convolutional blocks (3→32→64→128→256 channels), each `Conv3×3 → BatchNorm → ReLU`, with max-pooling after the first three
- Global average pooling → Dropout(0.3) → Linear(256, 2)
- **389,890 parameters**
- Input: 32×32 RGB, normalised to [-1, 1]

### `CustomTextTransformer` ([`src/text_detector/model.py`](src/text_detector/model.py))

- Learned token and positional embeddings (dim 256, max length 256 tokens)
- 4 pre-norm Transformer encoder layers, 4 attention heads, feed-forward dim 1024, GELU, dropout 0.2
- `[CLS]` token representation → MLP head (256 → 128 → 2)
- **7,354,242 parameters**

### `CustomTokenizer` ([`src/text_detector/tokenizer.py`](src/text_detector/tokenizer.py))

- Word-level, regex-based tokenizer (lower-cased words and punctuation)
- Vocabulary of 16,000 tokens (minimum frequency 2), built **only from the training split**
- Special tokens: `[PAD]`, `[UNK]`, `[CLS]`

### Training settings

| | CNN (CIFAKE) | Transformer (HC3) | Transformer (RAID) |
|---|---|---|---|
| Optimizer | AdamW | AdamW | AdamW |
| Learning rate | 1e-3 | 2e-4 | 1e-4 (ReduceLROnPlateau) |
| Weight decay | default | 0.01 | 0.05 |
| Batch size | 128 | 16 | 32 |
| Max epochs | 10 | 10 | 15 |
| Early stopping patience | 3 | 3 | 3 |
| Checkpoint selected by | val accuracy | val accuracy | val loss |
| Gradient clipping | — | 1.0 | 1.0 |
| Seed | 42 | 42 | 42 |

---

## Datasets

The datasets are **not included in this repository** because of their size. Download them and place them as shown below.

| Dataset | Source | Expected location | Split used (train / val / test) |
|---|---|---|---|
| CIFAKE | [Kaggle: CIFAKE: Real and AI-Generated Synthetic Images](https://www.kaggle.com/datasets/birdy654/cifake-real-and-ai-generated-synthetic-images) | `data/cifake/{train,test}/{REAL,FAKE}/` | 90,000 / 10,000 / 20,000 |
| HC3 | [Hugging Face: `Hello-SimpleAI/HC3`](https://huggingface.co/datasets/Hello-SimpleAI/HC3) (`all` subset) | `data/text/raw/hc3_all.jsonl` | 42,184 / 5,246 / 5,274 |
| RAID | [Hugging Face: `liamdugan/raid`](https://huggingface.co/datasets/liamdugan/raid) | downloaded by `download_raid_full.py` | 37,752 / 4,714 / 4,732 |

All text splits are balanced 50/50 between human and AI text. RAID is heavily imbalanced in its raw form (31,030 human vs. 468,216 AI texts out of 499,246), so it is deduplicated, records with conflicting labels are removed, and it is balanced **within each domain** before an 80/10/10 split.

---

## Project structure

```
AI Content Detector/
├── src/
│   ├── image_detector/cnn.py          # CustomImageCNN
│   └── text_detector/
│       ├── model.py                   # CustomTextTransformer
│       ├── tokenizer.py               # CustomTokenizer
│       ├── predict.py                 # Interactive HC3 text detector
│       └── predict_raid.py            # Interactive RAID text detector (calibrated)
├── models/                            # Saved tokenizer vocabularies (*.json)
├── logs/                              # Training histories, test reports, analyses
├── checkpoints/                       # Model weights (not tracked in git)
├── data/                              # Datasets (not tracked in git)
├── prepare_*.py                       # Dataset / tokenizer preparation
├── train_*.py                         # Training scripts
├── evaluate_*.py                      # Test-set evaluation
├── calibrate_raid_model.py            # Temperature scaling
└── analyze_* / audit_* / inspect_* / compare_*.py   # Error and robustness analysis
```

---

## Setup

Requires **Python 3.11**. An NVIDIA GPU is recommended for training; CPU works for inference.

```bash
python -m venv .venv
# Windows
.venv\Scripts\activate
# Linux / macOS
source .venv/bin/activate

# PyTorch with CUDA 12.6 (see https://pytorch.org for other versions or CPU-only builds)
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu126
pip install -r requirements.txt
```

---

## Usage

Run all commands from the project root.

### Image detector (CIFAKE)

```bash
python prepare_dataset.py        # moves 10% of train into data/cifake/val
python train_cnn.py              # -> checkpoints/best_cnn.pth
python evaluate_cnn.py           # -> logs/cnn_test_report.txt
```

### Text detector (HC3)

```bash
python prepare_text_dataset.py   # -> data/text/processed/{train,val,test}.csv
python train_text_model.py       # -> checkpoints/best_text_transformer.pth
python evaluate_text_model.py    # -> logs/text_test_report.txt

python -m src.text_detector.predict   # interactive: paste text, get Human/AI scores
```

### Text detector (RAID)

```bash
python download_raid_full.py
python prepare_raid_dataset.py
python prepare_raid_tokenizer.py
python train_raid_text_model.py       # -> checkpoints/best_raid_text_transformer.pth
python evaluate_raid_text_model.py    # -> logs/raid_text_test_report.txt
python calibrate_raid_model.py        # -> checkpoints/raid_temperature.json
python evaluate_raid_calibration.py
python evaluate_raid_on_hc3.py        # cross-dataset test

python -m src.text_detector.predict_raid   # interactive, calibrated scores
```

The interactive RAID detector prints the predicted label, the Human and AI probabilities, how many tokens were used, and whether the input was truncated.

---

## Limitations

- **Poor cross-dataset generalisation.** The RAID model reaches 93.79% on RAID but only 58.78% on HC3. In-distribution accuracy overstates real-world reliability.
- **Short texts are hard.** Accuracy drops noticeably below about 50 words, especially on unseen data.
- **Input is truncated to 256 tokens.** Only the beginning of long documents is analysed.
- **Low-resolution images only.** The CNN is trained on 32×32 CIFAKE images and has not been tested on high-resolution or modern diffusion-model outputs.
- **Scores are estimates, not proof.** No detector should be used as the sole basis for decisions about whether someone used AI.

---

## License

No license has been chosen yet. Until one is added, all rights are reserved by the author.
