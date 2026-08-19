#!/bin/bash
# Reproduces the HyperCore CIFAR-10 experiments (fixed pruning ratios).
# For each fraction, the selection is repeated 5 times with different seeds
# and a ResNet-18 is trained from scratch on the selected subset.

SELECTION_METHOD="HyperCore"
FRACTIONS=(0.9 0.6 0.5 0.4 0.3 0.2 0.1 0.05 0.01 0.005 0.001)
RELABEL=0   # percentage of randomly corrupted labels (0 = clean)

for FRACTION in "${FRACTIONS[@]}"; do
    for i in {1..5}; do

        SAVE_FOLDER="./result/${SELECTION_METHOD}_relabel_${RELABEL}"
        mkdir -p "${SAVE_FOLDER}"

        echo "============================================"
        echo "Fraction: ${FRACTION} (iteration ${i}/5), relabel: ${RELABEL}%"
        echo "Results in: ${SAVE_FOLDER}"
        echo "============================================"

        python -u main.py \
            --fraction "${FRACTION}" \
            --dataset CIFAR10 \
            --data_path ./data \
            --num_exp 1 \
            --workers 10 \
            -se 100 \
            --selection "${SELECTION_METHOD}" \
            --lr 0.1 \
            -sp "${SAVE_FOLDER}" \
            --batch 128 \
            --relabel_percent "${RELABEL}"

    done
done
