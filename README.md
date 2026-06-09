# Adversarial Attack and Defence for Image Classification
## Mixed Adversarial Training with Confidence Regularisation (MAT‑CR)

This repository contains the code for my AISG final project on adversarial robustness for image classification on MNIST and CIFAR‑10.  
I compare four training methods:

- `standard` – normal empirical risk minimisation (no adversarial training).
- `fgsm_at` – adversarial training using FGSM examples.
- `pgd_at` – adversarial training using multi‑step PGD examples.
- `mat_cr` – **Mixed Adversarial Training with Confidence Regularisation**, my proposed method that mixes clean, FGSM, and short‑step PGD examples plus a confidence penalty.

Experiments are run on MNIST (10 epochs) and CIFAR‑10 (20 epochs), with evaluation under clean, FGSM, and PGD attacks, plus ε‑sensitivity analysis.
---

## 1. Quick start

### 1.1. Environment setup

```bash
# Create and activate virtual environment (Python >= 3.10 recommended)
python -m venv .venv
source .venv/bin/activate        # On macOS/Linux
# .venv\Scripts\activate        # On Windows

# Install dependencies
pip install -r requirements.txt
```

If you are on macOS with Apple Silicon and want to use the GPU, make sure PyTorch is installed with `mps` support.

### 1.2. One‑command full run

To train all models, run cross‑attack evaluation, ε‑sensitivity, and generate final plots and tables:

```bash
./scripts/run_full_analysis.sh
```

This script will:

1. Activate the virtualenv.  
2. Train all four methods (`standard`, `fgsm_at`, `pgd_at`, `mat_cr`) on MNIST and CIFAR‑10 if results are missing.  
3. Run cross‑attack evaluation and save `results/cross_attack.csv`.
4. Run ε‑sensitivity evaluation and save `results/epsilon_sensitivity.csv`.
5. Generate plots in the `plots/` directory. 
6. Print summary tables for direct inclusion in the report / slides.

---

## 2. Repository structure
```bash
The repo is organised as follows
.
├── scripts/
│   ├── run_full_analysis.sh        # End‑to‑end pipeline (train + eval + plots)
│   ├── train_all.sh                # Train all methods on both datasets
│   ├── eval_cross_attacks.sh       # Run cross‑attack evaluation
│   └── eval_epsilon_sensitivity.sh # Run ε‑sensitivity evaluation
│
├── src/
│   ├── models.py                   # CNN architectures for MNIST and CIFAR‑10
│   ├── data.py                     # Dataset loaders and preprocessing
│   ├── attacks.py                  # FGSM and PGD attack implementations
│   ├── train.py                    # Training loop for a single method/dataset
│   ├── eval_cross_attacks.py       # Evaluate trained models under FGSM/PGD
│   ├── eval_epsilon_sensitivity.py # Evaluate PGD robustness for varying ε
│   ├── plot_training_curves.py     # Plot train/clean accuracy vs epoch
│   ├── plot_results.py             # Plot final bar charts for report/slides
│   └── analyze_results.py          # Print nice tables from CSV results
│
│
├── results/
│   ├── metrics/                  # Per‑epoch metrics for each run
│   ├── cross_attack.csv          # Final clean/FGSM/PGD accuracy table
│   └── epsilon_sensitivity.csv   # PGD accuracy vs ε table
│
├── plots/
│   ├── mnist_clean_acc.jpg       # MNIST clean accuracy vs epoch
│   ├── mnist_train_acc.jpg       # MNIST train accuracy vs epoch
│   ├── cifar10_clean_acc.jpg     # CIFAR‑10 clean accuracy vs epoch
│   ├── cifar10_train_acc.jpg     # CIFAR‑10 train accuracy vs epoch
│   ├── final_clean_acc.jpg       # Final clean accuracy (bar plot)
│   └── final_train_acc.jpg       # Final train accuracy (bar plot)
│
├── requirements.txt
└── README.md                     # This file
```


## 3. Training

You can train everything at once or one configuration at a time.

### 3.1. Train all methods on both datasets

```bash
./scripts/train_all.sh
```

This will train:

- MNIST: `standard`, `fgsm_at`, `pgd_at`, `mat_cr`, 10 epochs each.
- CIFAR‑10: `standard`, `fgsm_at`, `pgd_at`, `mat_cr`, 20 epochs each.


### 3.2. Train a single configuration

Alternatively, you can call `train.py` directly:

```bash
# Example: train MAT‑CR on CIFAR‑10
python src/train.py \
  --dataset cifar10 \
  --method mat_cr \
  --epochs 20 \
  --batch-size 256 \
  --lr 1e-3 \
  --weight-decay 5e-4
```

Common arguments:

- `--dataset {mnist, cifar10}`  
- `--method {standard, fgsm_at, pgd_at, mat_cr}`  
- `--epochs` (default: 10 for MNIST, 20 for CIFAR‑10)  
- `--device {cpu, cuda, mps}` – leave blank to auto‑detect GPU.

---

## 4. Evaluation

### 4.1. Cross‑attack evaluation

To evaluate all trained models under clean, FGSM, and PGD attacks and save a single CSV:

```bash
./scripts/eval_cross_attacks.sh
# or
python src/eval_cross_attacks.py
```

Output:

- `results/cross_attack.csv` – table with columns  
  `dataset, method, clean_acc, fgsm_acc, pgd_acc`.

Example row (CIFAR‑10 MAT‑CR)

```text
cifar10, mat_cr, 0.7626, 0.4117, 0.3387
```

### 4.2. ε‑sensitivity (PGD robustness vs attack strength)

To measure how PGD accuracy changes with ε:

```bash
./scripts/eval_epsilon_sensitivity.sh
# or
python src/eval_epsilon_sensitivity.py
```

Output:

- `results/epsilon_sensitivity.csv` – table with columns  
  `dataset, method, eps, pgd_acc`.

Example CIFAR‑10 entries for MAT‑CR

```text
cifar10, mat_cr, 0.007843..., 0.6722
cifar10, mat_cr, 0.015686..., 0.5630
cifar10, mat_cr, 0.031372..., 0.3389
```

---

## 5. Plotting and analysis

### 5.1. Training curves

To generate train / clean accuracy vs epoch plots for each dataset and method:

```bash
python src/plot_training_curves.py
```

This will read `results/metrics/*.csv` and generate:

- `plots/mnist_clean_acc.jpg`  
- `plots/mnist_train_acc.jpg`  
- `plots/cifar10_clean_acc.jpg`  
- `plots/cifar10_train_acc.jpg`.

These are useful for the report discussion about convergence and clean‑accuracy trade‑offs.

### 5.2. Final accuracy bar plots

To compare final train and clean accuracy across methods:

```bash
python src/plot_results.py
```

This will generate:

- `plots/final_clean_acc.jpg` – bar plot of clean accuracy (MNIST + CIFAR‑10).
- `plots/final_train_acc.jpg` – bar plot of train accuracy (MNIST + CIFAR‑10).

### 5.3. Printable tables for the report

To print human‑readable tables from the CSVs:

```bash
python src/analyze_results.py \
  --cross_attack_csv results/cross_attack.csv \
  --eps_csv results/epsilon_sensitivity.csv
```

This prints:

- A cross‑attack summary per dataset (clean / FGSM / PGD).  
- ε‑sensitivity tables grouped by dataset and method.

---

## 6. Methods implemented

### 6.1. Standard training (`standard`)

- Objective: minimise cross‑entropy on clean samples only.  
- No adversarial examples during training.  
- Expected outcome: highest clean accuracy, very low adversarial robustness.

### 6.2. FGSM adversarial training (`fgsm_at`)

- For each batch, generates FGSM adversarial examples and trains on them.  
- Objective: cross‑entropy on FGSM‑perturbed inputs.  
- Cheaper than PGD‑AT, improves robustness but can still be vulnerable to multi‑step attacks.

### 6.3. PGD adversarial training (`pgd_at`)

- For each batch, runs multi‑step PGD inside an ℓ∞ ball around each input.  
- Objective: cross‑entropy on the final PGD adversarial examples.  
- Strong defence but reduces clean accuracy and increases compute.

### 6.4. Mixed Adversarial Training with Confidence Regularisation (`mat_cr`)

- For each batch, constructs three sets of examples:
  - clean \( x \)  
  - FGSM adversarial \( x^f \)  
  - short‑step PGD adversarial \( x^p \)
- Loss is a weighted sum of cross‑entropy on all three, plus a small confidence penalty on adversarial logits.  
- Aim: balance clean accuracy and robustness without paying full PGD‑AT cost.
