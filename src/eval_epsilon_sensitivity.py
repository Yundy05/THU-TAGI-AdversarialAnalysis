import os
import argparse
import torch
import pandas as pd

from data import get_dataloaders
from models import build_model
from attacks import pgd_attack
from utils import accuracy, ensure_dir


def get_device():
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return 'mps'
    elif torch.cuda.is_available():
        return 'cuda'
    else:
        return 'cpu'


def eval_pgd_with_eps(model, loader, device, eps, alpha, steps):
    model.eval()
    total_acc, total_n = 0.0, 0

    for x, y in loader:
        x, y = x.to(device), y.to(device)
        x_adv = pgd_attack(model, x, y, eps, alpha, steps)
        with torch.no_grad():
            logits = model(x_adv)
        total_acc += accuracy(logits, y) * x.size(0)
        total_n += x.size(0)

    return total_acc / total_n


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--datasets', nargs='+',
                        default=['mnist', 'cifar10'])
    parser.add_argument('--methods', nargs='+',
                        default=['standard', 'fgsm_at', 'pgd_at', 'mat_cr'])
    parser.add_argument('--eps_values', nargs='+', type=float,
                        default=[2/255, 4/255, 8/255])
    parser.add_argument('--steps', type=int, default=10)
    parser.add_argument('--batch_size', type=int, default=256)
    parser.add_argument('--num_workers', type=int, default=4)
    parser.add_argument('--results_root', type=str, default='results')
    parser.add_argument('--out_csv', type=str, default='results/epsilon_sensitivity.csv')
    args = parser.parse_args()

    device = get_device()
    print("Using device:", device)

    rows = []

    for dataset in args.datasets:
        _, test_loader = get_dataloaders(dataset,
                                         batch_size=args.batch_size,
                                         num_workers=args.num_workers)

        # choose alpha proportional to eps
        for method in args.methods:
            ckpt_path = os.path.join(
                args.results_root, dataset, method, 'best.pt'
            )
            if not os.path.isfile(ckpt_path):
                print(f"[WARN] checkpoint not found: {ckpt_path}")
                continue

            print(f"Evaluating ε-sensitivity for dataset={dataset}, method={method}")
            model = build_model(dataset).to(device)
            model.load_state_dict(torch.load(ckpt_path, map_location=device))

            for eps in args.eps_values:
                if dataset == 'mnist':
                    alpha = eps / 4  # heuristic
                else:
                    alpha = eps / 4

                pgd_acc = eval_pgd_with_eps(
                    model, test_loader, device,
                    eps=eps, alpha=alpha, steps=args.steps
                )
                rows.append({
                    'dataset': dataset,
                    'method': method,
                    'eps': float(eps),
                    'pgd_acc': float(pgd_acc),
                })

    if not rows:
        print("No results collected.")
        return

    df = pd.DataFrame(rows)
    ensure_dir(os.path.dirname(args.out_csv))
    df.to_csv(args.out_csv, index=False)
    print("Saved epsilon sensitivity results to", args.out_csv)
    print(df.sort_values(['dataset', 'method', 'eps']).to_string(index=False))


if __name__ == '__main__':
    main()