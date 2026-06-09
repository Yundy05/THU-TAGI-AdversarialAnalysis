set -e

# Optional: adjust this if your venv is elsewhere
VENV_PATH=".venv"

# Activate virtualenv if it exists
if [ -d "$VENV_PATH" ]; then
  echo "[INFO] Activating virtualenv at $VENV_PATH"
  # macOS default shell is zsh, but this works for bash/zsh
  source "$VENV_PATH/bin/activate"
else
  echo "[WARN] Virtualenv $VENV_PATH not found; using system Python"
fi

echo "[INFO] Running cross-attack evaluation..."
python src/eval_cross_attacks.py \
  --datasets mnist cifar10 \
  --methods standard fgsm_at pgd_at mat_cr \
  --batch_size 256 \
  --num_workers 4 \
  --results_root results \
  --out_csv results/cross_attack.csv

echo "[INFO] Running epsilon sensitivity evaluation..."
python src/eval_epsilon_sensitivity.py \
  --datasets mnist cifar10 \
  --methods standard fgsm_at pgd_at mat_cr \
  --eps_values $(python - << 'EOF'
print(2/255, 4/255, 8/255)
EOF
) \
  --steps 10 \
  --batch_size 256 \
  --num_workers 4 \
  --results_root results \
  --out_csv results/epsilon_sensitivity.csv

echo "[INFO] Generating plots from training metrics..."
python src/plot_results.py \
  --results_root results \
  --out_dir plots

echo "[INFO] Summarizing results (tables for report)..."
python src/analyze_results.py \
  --cross_attack_csv results/cross_attack.csv \
  --eps_csv results/epsilon_sensitivity.csv

echo "[INFO] All analyses complete. Check:"
echo "  - results/cross_attack.csv"
echo "  - results/epsilon_sensitivity.csv"
echo "  - plots/ (png figures)"