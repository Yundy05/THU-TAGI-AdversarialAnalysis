import os
import time
import argparse
import yaml
import torch
import torch.nn.functional as F
from torch import optim
import csv
import pandas as pd

from data import get_dataloaders
from models import build_model
from attacks import fgsm_attack, pgd_attack
from losses import confidence_regularization
from utils import set_seed, ensure_dir, accuracy


def load_config(path='configs/default.yaml'):
    with open(path, 'r') as f:
        return yaml.safe_load(f)

def log_metrics_csv(path, row_dict):
    file_exists = os.path.isfile(path)
    with open(path, mode='a', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=row_dict.keys())
        if not file_exists:
            writer.writeheader()
        writer.writerow(row_dict)

def train_one_epoch(model, loader, optimizer, device, method, attack_cfg, mat_cfg):
    model.train()
    total_loss, total_acc, total_n = 0.0, 0.0, 0
    pgd_steps = attack_cfg.get('steps', 10)
    
    for x, y in loader:
        x, y = x.to(device), y.to(device)
        optimizer.zero_grad()

        if method == 'standard':
            logits = model(x)
            loss = F.cross_entropy(logits, y)
            batch_acc = accuracy(logits, y)

        elif method == 'fgsm_at':
            x_adv = fgsm_attack(model, x, y, attack_cfg['eps_fgsm'])
            logits = model(x_adv)
            loss = F.cross_entropy(logits, y)
            batch_acc = accuracy(logits, y)

        elif method == 'pgd_at':
            x_adv = pgd_attack(model, x, y, attack_cfg['eps_pgd'], attack_cfg['alpha'], pgd_steps)
            logits = model(x_adv)
            loss = F.cross_entropy(logits, y)
            batch_acc = accuracy(logits, y)

        elif method == 'mat_cr':
            x_fgsm = fgsm_attack(model, x, y, attack_cfg['eps_fgsm'])
            x_pgd = pgd_attack(model, x, y, attack_cfg['eps_pgd'], attack_cfg['alpha'], max(3, pgd_steps // 2))

            logits_clean = model(x)
            logits_fgsm = model(x_fgsm)
            logits_pgd = model(x_pgd)

            loss_clean = F.cross_entropy(logits_clean, y)
            loss_fgsm = F.cross_entropy(logits_fgsm, y)
            loss_pgd = F.cross_entropy(logits_pgd, y)
            loss_conf = confidence_regularization(logits_fgsm, logits_pgd)

            loss = (
                mat_cfg['lambda_clean'] * loss_clean +
                mat_cfg['lambda_fgsm'] * loss_fgsm +
                mat_cfg['lambda_pgd'] * loss_pgd +
                mat_cfg['beta_conf'] * loss_conf
            )
            batch_acc = accuracy(logits_clean, y)
        else:
            raise ValueError(f'Unsupported method: {method}')

        loss.backward()
        optimizer.step()

        bsz = x.size(0)
        total_loss += loss.item() * bsz
        total_acc += batch_acc * bsz
        total_n += bsz

    return total_loss / total_n, total_acc / total_n


@torch.no_grad()
def evaluate_clean(model, loader, device):
    model.eval()
    total_acc, total_n = 0.0, 0
    for x, y in loader:
        x, y = x.to(device), y.to(device)
        logits = model(x)
        total_acc += accuracy(logits, y) * x.size(0)
        total_n += x.size(0)
    return total_acc / total_n


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--dataset', type=str, required=True, choices=['mnist', 'cifar10'])
    parser.add_argument('--method', type=str, required=True, choices=['standard', 'fgsm_at', 'pgd_at', 'mat_cr'])
    parser.add_argument('--config', type=str, default='configs/default.yaml')
    args = parser.parse_args()
    print(f"Training dataset={args.dataset} with method={args.method}")

    cfg = load_config(args.config)
    set_seed(cfg['seed'])

    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        device = 'mps'
    elif torch.cuda.is_available():
        device = 'cuda'
    else:
        device = 'cpu'
    print("Using device:", device)
    
    train_loader, test_loader = get_dataloaders(args.dataset, cfg['batch_size'], cfg['num_workers'])
    model = build_model(args.dataset).to(device)
    optimizer = optim.Adam(model.parameters(), lr=cfg['learning_rate'], weight_decay=cfg['weight_decay'])

    attack_cfg = cfg['attack'][args.dataset]
    mat_cfg = cfg['mat_cr']
    epochs = cfg['epochs'][args.dataset]

    save_dir = os.path.join('results', args.dataset, args.method)
    ensure_dir(save_dir)

    best_acc = 0.0
    metrics_path = os.path.join(save_dir, 'metrics.csv')

    for epoch in range(1, epochs + 1):
        start = time.time()
        train_loss, train_acc = train_one_epoch(
            model, train_loader, optimizer,
            device, args.method, attack_cfg, mat_cfg
        )
        clean_acc = evaluate_clean(model, test_loader, device)
        elapsed = time.time() - start
        
        print(f'Epoch {epoch:02d} | loss={train_loss:.4f} | '
            f'train_acc={train_acc:.4f} | clean_acc={clean_acc:.4f} | sec={elapsed:.1f}')

        # log to CSV
        row = {
            'dataset': args.dataset,
            'method': args.method,
            'epoch': epoch,
            'train_loss': float(train_loss),
            'train_acc': float(train_acc),
            'clean_acc': float(clean_acc),
            'sec': float(elapsed),
        }
        log_metrics_csv(metrics_path, row)

        # save best model by clean accuracy
        if clean_acc > best_acc:
            best_acc = clean_acc
            torch.save(model.state_dict(), os.path.join(save_dir, 'best.pt'))



if __name__ == '__main__':
    main()
