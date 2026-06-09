import argparse
import pandas as pd


def show_cross_attack(path='results/cross_attack.csv'):
    df = pd.read_csv(path)
    print("\n=== Cross-attack results ===")
    print(df.sort_values(['dataset', 'method']).to_string(index=False))

    for dataset in df['dataset'].unique():
        print(f"\n[{dataset}] by method:")
        sub = df[df['dataset'] == dataset].copy()
        sub = sub.sort_values('method')
        print(sub.to_string(index=False))


def show_epsilon_sensitivity(path='results/epsilon_sensitivity.csv'):
    df = pd.read_csv(path)
    print("\n=== Epsilon sensitivity (PGD) ===")
    print(df.sort_values(['dataset', 'method', 'eps']).to_string(index=False))

    for dataset in df['dataset'].unique():
        print(f"\n[{dataset}] grouped by method:")
        sub = df[df['dataset'] == dataset].copy()
        for method in sorted(sub['method'].unique()):
            g = sub[sub['method'] == method].sort_values('eps')
            print(f"\n  Method: {method}")
            print(g[['eps', 'pgd_acc']].to_string(index=False))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--cross_attack_csv', type=str,
                        default='results/cross_attack.csv')
    parser.add_argument('--eps_csv', type=str,
                        default='results/epsilon_sensitivity.csv')
    args = parser.parse_args()

    try:
        show_cross_attack(args.cross_attack_csv)
    except FileNotFoundError:
        print("[WARN] cross_attack.csv not found; run eval_cross_attacks.py first.")

    try:
        show_epsilon_sensitivity(args.eps_csv)
    except FileNotFoundError:
        print("[WARN] epsilon_sensitivity.csv not found; run eval_epsilon_sensitivity.py first.")


if __name__ == '__main__':
    main()