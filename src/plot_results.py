import os
import argparse
import pandas as pd
import matplotlib.pyplot as plt

from utils import ensure_dir


def load_all_metrics(results_root='results'):
    """Load all metrics.csv files into a single DataFrame."""
    rows = []
    for dataset in os.listdir(results_root):
        dataset_dir = os.path.join(results_root, dataset)
        if not os.path.isdir(dataset_dir):
            continue

        for method in os.listdir(dataset_dir):
            method_dir = os.path.join(dataset_dir, method)
            if not os.path.isdir(method_dir):
                continue

            csv_path = os.path.join(method_dir, 'metrics.csv')
            if not os.path.isfile(csv_path):
                continue

            df = pd.read_csv(csv_path)
            # enforce dataset/method columns if missing
            if 'dataset' not in df.columns:
                df['dataset'] = dataset
            if 'method' not in df.columns:
                df['method'] = method

            rows.append(df)

    if not rows:
        raise RuntimeError(f'No metrics.csv files found under {results_root}')

    return pd.concat(rows, ignore_index=True)


def plot_metric_by_epoch(df, dataset, metric, out_dir):
    """Plot a metric vs epoch for all methods on one dataset."""
    subset = df[df['dataset'] == dataset].copy()
    if subset.empty:
        print(f'No data for dataset={dataset}')
        return

    ensure_dir(out_dir)

    plt.figure(figsize=(6, 4))
    for method, g in subset.groupby('method'):
        g_sorted = g.sort_values('epoch')
        plt.plot(g_sorted['epoch'], g_sorted[metric], marker='o', label=method)

    plt.xlabel('Epoch')
    plt.ylabel(metric)
    plt.title(f'{metric} vs Epoch ({dataset})')
    plt.grid(True, linestyle='--', alpha=0.4)
    plt.legend()
    plt.tight_layout()

    out_path = os.path.join(out_dir, f'{dataset}_{metric}.png')
    plt.savefig(out_path, dpi=200)
    plt.close()
    print('Saved', out_path)


def plot_final_bar(df, metric, out_dir):
    """
    Plot a bar chart of final-epoch metric for each (dataset, method).
    This is nice as a summary figure for the report / slides.
    """
    ensure_dir(out_dir)

    # Take last epoch per (dataset, method)
    last = (df.sort_values('epoch')
              .groupby(['dataset', 'method'], as_index=False)
              .last())

    # One subplot per dataset
    datasets = last['dataset'].unique()
    n = len(datasets)
    plt.figure(figsize=(4 * n, 4))

    for i, dataset in enumerate(sorted(datasets)):
        ax = plt.subplot(1, n, i + 1)
        sub = last[last['dataset'] == dataset]

        ax.bar(sub['method'], sub[metric])
        ax.set_title(dataset)
        ax.set_ylabel(metric)
        ax.set_xticklabels(sub['method'], rotation=30, ha='right')
        ax.grid(axis='y', linestyle='--', alpha=0.4)

    plt.tight_layout()
    out_path = os.path.join(out_dir, f'final_{metric}.png')
    plt.savefig(out_path, dpi=200)
    plt.close()
    print('Saved', out_path)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--results_root', type=str, default='results')
    parser.add_argument('--out_dir', type=str, default='plots')
    args = parser.parse_args()

    df = load_all_metrics(args.results_root)

    # Per-dataset curves
    for dataset in sorted(df['dataset'].unique()):
        plot_metric_by_epoch(df, dataset, metric='clean_acc', out_dir=args.out_dir)
        plot_metric_by_epoch(df, dataset, metric='train_acc', out_dir=args.out_dir)

    # Global final‑epoch comparison
    plot_final_bar(df, metric='clean_acc', out_dir=args.out_dir)
    plot_final_bar(df, metric='train_acc', out_dir=args.out_dir)


if __name__ == '__main__':
    main()