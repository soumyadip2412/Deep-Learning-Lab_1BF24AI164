# Deep Learning Lab

Lab programs for the **Deep Learning Lab** course (Self-Learning, Continuous Evaluation), built with **PyTorch** and **NumPy**.

**USN:** 1BF24AI164

---

## Repository Structure

Each lab folder has its notebook and an `output/` folder of result screenshots (`figNN_<description>.png`) from a Google Colab run.

```
DEL LAB/
├── lab 01/
│   ├── DEL_Lab01.ipynb                                 # Optimization, regularization & architecture on Fashion-MNIST
│   └── output/                                         # 9 figures
├── lab 02/
│   ├── Lab2_HF_Conv_CNN.ipynb                          # Hugging Face Hub, NumPy conv/pooling, CNN on CIFAR-10
│   └── output/                                         # 8 figures
├── lab 03/
│   ├── Lab3_ResNet_TransferLearning_GradCAM.ipynb      # Residual CNNs, BN & augmentation, transfer learning, Grad-CAM
│   └── output/                                         # 8 figures
├── lab 04/
│   ├── Lab4_AGNews_MultiKernel_CNN.ipynb               # Multi-kernel 1D CNN + char-word fusion on AG News
│   └── output/                                         # 11 figures
├── lab 05/
│   ├── Lab5_NumPy_RNN_BPTT.ipynb                       # RNN and BPTT from scratch in NumPy on spoken digits
│   └── output/                                         # 5 figures
├── lab 06/
│   ├── Lab6_RNN_LSTM_GRU.ipynb                         # SimpleRNN vs LSTM vs GRU, gradient clipping, IMDB sentiment
│   └── output/                                         # 5 figures
├── requirements.txt
└── README.md
```

---

## Lab 1 — Optimization, Regularization & Architecture Experiments (Fashion-MNIST)

An MLP classifier on Fashion-MNIST, used to study how training choices change the results.

| # | Experiment | What is compared |
|---|-----------|------------------|
| 1 | Gradient-descent variants | Batch GD vs Stochastic GD vs Mini-batch GD (1,000-sample subset) |
| 2 | Optimizers × LR schedule | SGD + Momentum, Nesterov, Adam, RMSprop, each with a constant LR and StepLR |
| 3 | Overfitting | Large MLP trained for 40 epochs on a small subset (train 99.0 % vs val 82.4 %) |
| 4 | Regularization | Dropout (p = 0.3), L2 weight decay, data augmentation |
| 5 | Early stopping | Patience-based stopping with the best weights restored |
| 6 | Architecture | Plain deep MLP vs Residual MLP with the same parameter count (test 78.6 % vs 84.5 %) |

Each experiment produces loss and accuracy plots and a summary comparison table.

---

## Lab 2 — Hugging Face Hub, NumPy Convolution & Pooling, CNN on CIFAR-10

**Part A — Hugging Face Hub**
- Searching models and datasets with `HfApi`
- Loading CIFAR-10 with `datasets.load_dataset`
- Reading a **model card** with `ModelCard`

**Part B — Convolution & Max-Pooling from scratch (NumPy)**
- Output-size formula: `O = floor((N − K + 2P) / S) + 1`
- Single-channel 2-D convolution and max-pooling, checked against PyTorch on a small example
- Classic kernels (box blur, Sobel X/Y, sharpen) and max-pooling applied to a real CIFAR-10 image

**Part C — Effect of kernel size, stride and padding** on the output size and on the image

**Part D — Basic CNN on CIFAR-10 (PyTorch)**
- Three Conv → ReLU → MaxPool blocks and a two-layer classifier (620,362 parameters)
- Adam, 10 epochs: **75.9 %** test accuracy, with loss and accuracy curves

---

## Lab 3 — Residual CNNs, Augmentation & BatchNorm, Transfer Learning, Feature Maps & Grad-CAM

**Part A — Data augmentation (on GPU tensors)**
- Random horizontal flip and a random 32×32 crop from the image reflect-padded by 4 px

**Part B — Plain vs Residual CNN, with and without BatchNorm and augmentation**
- Residual block: `y = ReLU(F(x) + x)`; the plain block is the same without the shortcut
- 32 layers (stem + 3 stages × 5 blocks × 2 convs + linear head), AdamW + One-Cycle LR, 12 epochs

| Run | Shortcut | BatchNorm | Augmentation | Train acc | Test acc | Gap |
|-----|:--------:|:---------:|:------------:|:---------:|:--------:|:---:|
| Plain CNN | ✗ | ✓ | ✓ | 81.55 % | 79.85 % | 0.017 |
| **Residual CNN** | ✓ | ✓ | ✓ | 92.04 % | **89.33 %** | 0.027 |
| Residual, no BN | ✓ | ✗ | ✓ | 83.17 % | 82.33 % | 0.008 |
| Residual, no augmentation | ✓ | ✓ | ✗ | 99.85 % | 86.86 % | 0.130 |

**Part C — Transfer learning with MobileNetV3-Small (ImageNet-pretrained)**
- CIFAR-10 subset: 5,000 train / 2,000 test images, up-scaled to 128×128, 8 epochs

| Strategy | What is trained | Trainable params | Test accuracy |
|----------|-----------------|-----------------:|:-------------:|
| Frozen feature extraction | Classifier head only | 601,098 | 81.50 % |
| **Partial fine-tuning** | Head + last 4 feature blocks (smaller LR) | 1,337,586 | **85.40 %** |

**Part D — Feature-map visualization** using forward hooks on each stage of the residual CNN

**Part E — Grad-CAM** heatmaps for the residual CNN and the fine-tuned MobileNetV3, showing where each network looks when it makes a prediction

> Recommended: run on Google Colab with a **T4 GPU** (about 25 min for the full notebook).

---

## Lab 4 — Multi-kernel 1D CNN for AG News, with a Character–Word Fusion Extension

Topic classification of news articles (4 classes, 120,000 train / 7,600 test, from `fancyzhx/ag_news`).

- **Pre-processing:** 30,000-word vocabulary with sequences of 64 tokens; 70-symbol character alphabet with sequences of 300 characters
- **Robustness test sets:** words randomly misspelled (swap / delete / insert / substitute) with probability p = 0.1, 0.2, 0.3
- **Extension (student-designed):** a character-level CNN branch fused with the word CNN, so misspelled words that become `<unk>` still contribute
- Ablation, confusion matrix, error analysis, and the n-grams that each learned filter detects

| Model | Params | Clean acc | Acc at p = 0.3 |
|-------|-------:|:---------:|:--------------:|
| Mean-embedding baseline | 3.84 M | **91.53 %** | 89.03 % |
| Word CNN (k = 3, 4, 5) | 4.00 M | 91.07 % | 88.42 % |
| Word CNN, single kernel k = 3 | 3.96 M | 91.33 % | 89.07 % |
| Char CNN only | 0.05 M | 89.25 % | 87.71 % |
| **Char–Word Fusion (extension)** | 4.05 M | **91.53 %** | **89.16 %** |

> Recommended: run on Google Colab with a **T4 GPU** (about 10 min). Set `QUICK = True` for a 1-minute dry run.

---

## Lab 5 — A Basic RNN and Backpropagation Through Time in NumPy

A many-to-one RNN written from scratch in NumPy, classifying spoken digits.

- **Data:** Free Spoken Digit Dataset (3,000 recordings, digits 0–9), converted with `librosa` to sequences of 13 MFCCs (at most 60 frames). 2,700 train / 300 test.
- **Forward pass and BPTT** with masking, so padding frames keep the previous hidden state
- **Numerical gradient check** against BPTT for every parameter (relative error ≈ 1e-11)
- **Training:** hidden size 64, Adam implemented in NumPy, gradient clipping at norm 5, 40 epochs: **88.7 %** final test accuracy (peak 92.7 %)
- **Hidden-state evolution:** heatmap of the 64 hidden units over time and a PCA projection of the trajectories

---

## Lab 6 — SimpleRNN vs LSTM vs GRU, Vanishing/Exploding Gradients, Stacked & Bidirectional LSTMs

**Part A — Synthetic memory task:** recall the first of 8 symbols after a sequence of length T (chance = 12.5 %)

| Model | Params | T = 10 | T = 30 | T = 60 | T = 100 |
|-------|-------:|:------:|:------:|:------:|:-------:|
| SimpleRNN | 5,768 | 100 % | 100 % | 100 % | 12.7 % |
| GRU | 16,264 | 100 % | 100 % | 100 % | 100 % |
| LSTM | 21,512 | 100 % | 100 % | 100 % | 100 % |

**Part B — Vanishing / exploding gradients**
- Gradient of the final loss with respect to each input step at initialization (T = 100): it vanishes for tanh RNN, GRU and LSTM, and explodes for a ReLU RNN with `W_hh = 1.1·I`
- Gradient clipping: without clipping the exploding RNN diverges (NaN) at step 1; with the global norm clipped to 1 it reaches 100 % test accuracy

**Part C — IMDB sentiment with masking** (`pack_padded_sequence`, 20,000-word vocabulary, reviews padded to 256 tokens)

| Model | Params | Test accuracy | Training time |
|-------|-------:|:-------------:|:-------------:|
| **LSTM (1 layer)** | 2,692,354 | **86.39 %** | 25 s |
| Stacked LSTM (2 layers) | 2,824,450 | 85.81 % | 41 s |
| Bidirectional LSTM | 2,824,706 | 83.55 % | 40 s |

---

## Setup

```bash
# 1. Clone the repository
git clone <repo-url>
cd "DEL LAB"

# 2. (Optional) Create a virtual environment
python -m venv venv
# Windows
venv\Scripts\activate
# Linux / macOS
source venv/bin/activate

# 3. Install dependencies
pip install -r requirements.txt

# 4. Launch Jupyter
jupyter notebook
```

> **Google Colab (recommended):** all six notebooks run on Colab, where PyTorch, `datasets`, `huggingface_hub` and `librosa` are already installed (Lab 4 also runs `pip install -q datasets` in its first cell). Use a GPU runtime for Labs 3, 4 and 6.

Datasets (Fashion-MNIST, CIFAR-10, AG News, Free Spoken Digit Dataset, IMDB) and the pretrained MobileNetV3-Small weights download automatically on the first run, into `./data`, the Hugging Face cache, or the torch hub cache.

---

## Tech Stack

Python · PyTorch · torchvision · NumPy · pandas · Matplotlib · librosa · Hugging Face `datasets` & `huggingface_hub` · Jupyter

---

## Author

**Soumyadip Chakraborty** — USN 1BF24AI164
