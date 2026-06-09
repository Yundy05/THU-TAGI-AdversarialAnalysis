import argparse
import torch
import pandas as pd

from data import get_dataloaders
from models import build_model
from attacks import fgsm_attack, pgd_attack
from utils import accuracy


def evaluate_under_attack(model, loader, device, mode='clean', eps=0.0313725, alpha=0.0078431, steps=10):
    model.eval()
    total_acc, total_n = 0.0, 0

    for x, y in loader:
        x, y = x.to(device), y.to(device)
        if mode == 'fgsm':
            x = fgsm_attack(model, x, y, eps)
        elif mode == 'pgd':
            x = pgd_attack(model, x, y, eps, alpha, steps)

        with torch.no_grad():
            logits = model(x)
        total_acc += accuracy(logits, y) * x.size(0)
        total_n += x.size(0)

    return total_acc / total_n


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--dataset', type=str, required=True, choices=['mnist', 'cifar10'])
    parser.add_argument('--checkpoint', type=str, required=True)
    args = parser.parse_args()

    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    _, test_loader = get_dataloaders(args.dataset)
    model = build_model(args.dataset).to(device)
    model.load_state_dict(torch.load(args.checkpoint, map_location=device))

    if args.dataset == 'mnist':
        eps, alpha, steps = 0.2, 0.05, 10
    else:
        eps, alpha, steps = 8/255, 2/255, 10

    results = {
        'clean': evaluate_under_attack(model, test_loader, device, 'clean', eps, alpha, steps),
        'fgsm': evaluate_under_attack(model, test_loader, device, 'fgsm', eps, alpha, steps),
        'pgd': evaluate_under_attack(model, test_loader, device, 'pgd', eps, alpha, steps),
    }

    df = pd.DataFrame([results])
    print(df.to_string(index=False))


if __name__ == '__main__':
    main()
