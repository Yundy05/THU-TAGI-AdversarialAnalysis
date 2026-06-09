#!/usr/bin/env bash
set -e
python src/train.py --dataset mnist --method standard
python src/train.py --dataset mnist --method fgsm_at
python src/train.py --dataset mnist --method pgd_at
python src/train.py --dataset mnist --method mat_cr
