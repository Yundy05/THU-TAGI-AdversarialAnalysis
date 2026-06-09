import os
import argparse
import torch
import pandas as pd

from data import get_dataloaders
from models import build_model
from attacks import fgsm_attack, pgd_attack
from utils import accuracy, ensure_dir


def get_device():
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return 'mps'
    elif torch.cuda.is_available():
        return 'cuda'
    else:
        return 'cpu'


def evaluate_under_attack(model, loader, device,
                          mode='clean', eps=0.0313725,
                          alpha=0.0078431, steps=10):
    model.eval()
    total_acc, total_n = 0.0, 0

    for x, y in loader:
        x, y = x.to(device), y.to(device)

        if mode == 'fgsm':
            x_adv = fgsm_attack(model, x, y, eps)
        elif mode == 'pgd':
            x_adv = pgd_attack(model, x, y, eps, alpha, steps)
        else:
            x_adv = x  # clean

        with torch.no_grad():
            logits = model(x_adv)

        total_acc += accuracy(logits, y) * x.size(0)
        total_n += x.size(0)

    return total_acc / total_n


def get_attack_params(dataset):
    if dataset == 'mnist':
        # tune if you used different values in training
        return dict(eps=0.2, alpha=0.05, steps=10)
    else:
        return dict(eps=8/255, alpha=2/255, steps=10)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--datasets', nargs='+',
                        default=['mnist', 'cifar10'])
    parser.add_argument('--methods', nargs='+',
                        default=['standard', 'fgsm_at', 'pgd_at', 'mat_cr'])
    parser.add_argument('--batch_size', type=int, default=256)
    parser.add_argument('--num_workers', type=int, default=4)
    parser.add_argument('--results_root', type=str, default='results')
    parser.add_argument('--out_csv', type=str, default='results/cross_attack.csv')
    args = parser.parse_args()

    device = get_device()
    print("Using device:", device)

    rows = []

    for dataset in args.datasets:
        _, test_loader = get_dataloaders(dataset,
                                         batch_size=args.batch_size,
                                         num_workers=args.num_workers)
        attack_params = get_attack_params(dataset)

        for method in args.methods:
            ckpt_path = os.path.join(
                args.results_root, dataset, method, 'best.pt'
            )
            if not os.path.isfile(ckpt_path):
                print(f"[WARN] checkpoint not found: {ckpt_path}")
                continue

            print(f"Evaluating dataset={dataset}, method={method}")
            model = build_model(dataset).to(device)
            model.load_state_dict(torch.load(ckpt_path, map_location=device))

            clean_acc = evaluate_under_attack(
                model, test_loader, device,
                mode='clean', **attack_params
            )
            fgsm_acc = evaluate_under_attack(
                model, test_loader, device,
                mode='fgsm', **attack_params
            )
            pgd_acc = evaluate_under_attack(
                model, test_loader, device,
                mode='pgd', **attack_params
            )

            rows.append({
                'dataset': dataset,
                'method': method,
                'clean_acc': float(clean_acc),
                'fgsm_acc': float(fgsm_acc),
                'pgd_acc': float(pgd_acc),
            })

    if not rows:
        print("No results collected.")
        return

    df = pd.DataFrame(rows)
    ensure_dir(os.path.dirname(args.out_csv))
    df.to_csv(args.out_csv, index=False)
    print("Saved cross-attack results to", args.out_csv)
    print(df.sort_values(['dataset', 'method']).to_string(index=False))


if __name__ == '__main__':
    main()