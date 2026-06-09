#!/usr/bin/env bash
set -e
python src/train.py --dataset cifar10 --method standard
python src/train.py --dataset cifar10 --method fgsm_at
python src/train.py --dataset cifar10 --method pgd_at
python src/train.py --dataset cifar10 --method mat_cr
