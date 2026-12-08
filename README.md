# News Topic Classification with a Small Transformer Encoder

CSC413 — Neural Networks and Deep Learning, University of Toronto Mississauga (Fall 2026).

## Introduction

We classify English news titles and descriptions from AG News into four topics: World, Sports, Business, and Sci/Tech. The input is a variable-length token sequence, and the output is a single class label. This task supports topic-based retrieval and news organization. We compare a small Transformer encoder trained from scratch with a TF-IDF logistic regression baseline.

## How to Run

Run the following commands from the repository root with Python 3.12. A CUDA-capable GPU is recommended for Transformer training. The experiment environment used CUDA PyTorch; the code falls back to CPU when CUDA is unavailable.

```bash
conda create -n csc413 python=3.12
conda activate csc413
```

For a compatible NVIDIA CUDA 12.8 environment, install the CUDA PyTorch build first (or use the appropriate installation command from [PyTorch](https://pytorch.org/get-started/locally/)):

```bash
python -m pip install torch==2.11.0 --index-url https://download.pytorch.org/whl/cu128
python -m pip install -r requirements.txt
```

For CPU-only use, install the appropriate CPU build of PyTorch instead. Check the installed build with `python -c "import torch; print(torch.__version__, torch.cuda.is_available())"`. AG News is downloaded/cached by Hugging Face Datasets when training or evaluation starts. Raw data are not included in the repository.

### Train

```bash
python train.py --model transformer --seed 0
python train.py --model transformer --seed 1
python train.py --model transformer --seed 2
python train.py --model baseline
```

Each run prints a timestamp identifying its saved model and (for Transformer) configuration and metrics. The included `results/` directory must exist before training the Transformer; create it if starting without the saved artifacts.

### Evaluate

The three saved Transformer runs and the [saved baseline](results/baseline_20261208_151842_557138.joblib) can be evaluated directly.

```bash
python evaluate.py --model transformer --timestamp 20261203_014253
python evaluate.py --model transformer --timestamp 20261203_015213
python evaluate.py --model transformer --timestamp 20261203_020103
python evaluate.py --model baseline --timestamp 20261208_151842_557138
```

### Generate figures

```bash
python visualize.py
```

This script uses the recorded three Transformer runs, prints test accuracy and macro-F1, and saves the learning curves and confusion matrices in `figures/`.

## Data

We use [AG News](https://huggingface.co/datasets/fancyzhx/ag_news) (`fancyzhx/ag_news`). The original dataset has 120,000 training examples and 7,600 test examples. Each example contains a title and description rather than the full article.

For exact duplicate detection, we decode HTML entities, lowercase the text, and collapse whitespace. We remove 10 training rows overlapping the official test set, 44 rows with conflicting labels, and 129 additional same-label duplicates. The remaining 119,817 rows are split into training and validation sets (90/10, stratified by label, seed 42). The official test set is unchanged.

| Class | Training | Validation | Test |
| --- | ---: | ---: | ---: |
| World | 26,981 | 2,998 | 1,900 |
| Sports | 26,977 | 2,997 | 1,900 |
| Business | 26,952 | 2,995 | 1,900 |
| Sci/Tech | 26,925 | 2,992 | 1,900 |
| **Total** | **107,835** | **11,982** | **7,600** |

The regex tokenizer extracts words, numbers and punctuation after HTML decoding and lowercasing. Both models use at most 128 tokens per example. The Transformer uses a training-only vocabulary of 20,000 entries, including `<PAD>` (0) and `<UNK>` (1). The remaining tokens are ranked by descending frequency, breaking ties lexicographically. Batches are dynamically padded.

![Token length distribution before truncation](figures/token_lengths.png)

*Training-set length distribution. Mean: 46.44 tokens; median: 45; 95th percentile: 71. Only 483 examples (0.45%) exceed 128 tokens.*

## Model

### Transformer

![Transformer architecture](figures/transformer_architecture.png)

Token IDs are mapped to 128-dimensional embeddings. Fixed sinusoidal positional encodings and dropout (0.1) are applied before two bidirectional encoder blocks. Each block uses four attention heads (32 dimensions per head), a position-wise feed-forward network (128 → 512 → 128) with ReLU, and post-normalization residual connections. The padding mask excludes PAD keys from attention; masked mean pooling averages valid token outputs only. A linear layer maps the resulting 128-dimensional document vector to four logits. The training loss operates on logits directly.

| Component | Parameters |
| --- | ---: |
| Token embedding (20,000 × 128) | 2,560,000 |
| Encoder block 1 | 198,272 |
| Encoder block 2 | 198,272 |
| Classification head (128 × 4 + 4) | 516 |
| **Total** | **2,957,060** |

Each encoder block has 66,048 attention parameters, 131,712 feed-forward parameters, and 512 LayerNorm parameters. Fixed positional encodings, pooling, and dropout introduce no trainable parameters. The parameter count includes the embedding table's PAD row, which is kept fixed by `padding_idx=0`.

### Baseline

The baseline uses unigram and bigram TF-IDF features (at most 50,000 features) and multinomial logistic regression with L2 regularization. TF-IDF is fitted on training data only. It uses the same splits, tokenizer and token limit as the Transformer.

## Training

| Setting | Transformer |
| --- | --- |
| Optimizer | Adam |
| Learning rate | 0.001 |
| Batch size | 256 |
| Dropout | 0.1 |
| Loss | Cross-entropy |
| Maximum epochs | 500 |
| Early stopping | 10 epochs without improved validation accuracy |
| Training seeds | 0, 1, 2 |
| Model selection | Best validation accuracy |

![Training and validation curves for seed 0](figures/training_curves.png)

*The seed 0 run selects epoch 11 and stops at epoch 21 (zero-based). Its best validation accuracy is 92.18%. The training loss continues to decrease while the validation loss rises later in training.*

The final batch size of 256 was chosen with GPU memory constraints in mind. The seed-0 runs with batch sizes 256 and 2048 have very similar validation performance. The learning rate was changed from 0.1 to 0.001 after preliminary experiments.

| Batch size (seed 0) | Best validation accuracy | Best epoch | Stop epoch |
| ---: | ---: | ---: | ---: |
| 2048 | 92.15% | 27 | 37 |
| 256 | 92.18% | 11 | 21 |

For logistic regression, we tested `C` values of 0.1, 0.3, 1, 3 and 10 on the validation set. The recorded best setting was `C=3`, with validation accuracy of 92.45%.

## Results

We report accuracy (fraction of correct predictions) and macro-F1 (the mean of the four class-specific F1 scores). Accuracy is useful because the test classes are balanced, and macro-F1 gives each class equal weight.

| Model | Seed | Test Accuracy | Test Macro-F1 |
| --- | ---: | ---: | ---: |
| TF-IDF + Logistic Regression | 42 | 92.34% | 92.33% |
| Transformer | 0 | 91.88% | 91.86% |
| Transformer | 1 | 91.91% | 91.91% |
| Transformer | 2 | 91.71% | 91.68% |
| **Transformer mean** | — | **91.83%** | **91.82%** |

Test scores are computed from the three Transformer prediction CSVs and the [baseline prediction CSV](results/test_predictions_baseline_20261208_151842_557138.csv) in `results/`. All runs use the same split (seed 42). The Transformer training seeds change model initialization and batch shuffling.

![Confusion matrices for baseline and Transformer](figures/confusion_matrices.png)

*Rows show true labels; columns show predictions. The Transformer matrix is the element-wise mean of three runs, not an ensemble prediction.*

The Transformer obtains approximately 92% test accuracy, but the TF-IDF baseline is about 0.51 percentage points higher than the three-seed mean. Topic-specific vocabulary and short inputs may explain why the lexical baseline is competitive with an encoder trained from scratch. The matrices show that Sports is comparatively easy to classify, whereas Business and Sci/Tech are often confused. The growing training–validation gap also suggests overfitting.

### Test examples

The following examples use zero-based row IDs in the official test split.

| Test row | News summary | True label | Prediction (seeds 0, 1, 2) |
| ---: | --- | --- | --- |
| 1111 | First Albany lowers its price target for Intel after the company reduces its revenue and margin outlook. | Business | Business (correct) |
| 83 | Intel delays a video-display chip intended for high-definition televisions, affecting competition in that market. | Business | Sci/Tech (incorrect) |

The first item contains clear financial cues, including stock valuation and revenue expectations. The second combines business competition with technical product details, so its Sci/Tech prediction is understandable despite the dataset's Business label. 

## Ethics and Limitations

Incorrect predictions could place news in the wrong search or archive category and reduce its visibility. The dataset contains English news and only four single-label topics; real articles can span multiple topics. Exact deduplication does not eliminate all near-duplicate stories. The simple tokenizer and limited vocabulary can also lose information, particularly for unusual names and long articles. Results on AG News should not be taken as evidence of accuracy on current events, other languages, or other news sources.

## Repository layout

| Path | Purpose |
| --- | --- |
| `data/data.py` | Load AG News, remove duplicates and split the data |
| `data/agnews_tokenizer.py` | Tokenization, vocabulary and dynamic padding |
| `models/transformer.py` | Transformer encoder classifier |
| `models/baseline.py` | TF-IDF logistic regression |
| `train.py`, `evaluate.py` | Train and evaluate saved models |
| `visualize.py` | Reproduce training curves and confusion matrices |
| `results/` | Saved weights, configs, training logs and test predictions |
| `figures/` | Architecture, token lengths and experimental figures |

The final Transformer run IDs are `20261203_014253` (seed 0), `20261203_015213` (seed 1), and `20261203_020103` (seed 2). Each ID corresponds to `config_<timestamp>.json`, `metrics_<timestamp>.csv`, `model_<timestamp>` and `test_predictions_transformer_<timestamp>.csv` in `results/`.

The TF-IDF logistic regression baseline (run `20261208_151842_557138`) has a [saved model](results/baseline_20261208_151842_557138.joblib) and [test predictions](results/test_predictions_baseline_20261208_151842_557138.csv).

## Authors

- **Kairui Zhu:** data preprocessing and stratified splitting, initial Transformer encoder, training and evaluation integration, repeated experiments.
- **Qianhe Shen:** positional encoding and classifier forward pass, vocabulary and token ID encoding, data-loading fixes, training and early-stopping updates, visualization and result organization.
- **Morrision Xu:** TF-IDF and logistic regression baseline, validation-based regularization selection, baseline evaluation and error analysis.
