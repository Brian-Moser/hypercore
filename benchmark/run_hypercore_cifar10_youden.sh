#!/bin/bash
# Reproduces the adaptive HyperCore experiments (Youden's J statistic) on
# CIFAR-10 under increasing label noise. The pruning ratio is not fixed:
# HyperCoreYouden determines one threshold per class from the data itself.

SELECTION_METHOD="HyperCoreYouden"
FRACTION=0.95   # placeholder; not used by HyperCoreYouden
RELABELINGS=(10 20 30 40 50 60 70 80 90)   # degree of label poisoning in %

for RELABEL in "${RELABELINGS[@]}"; do
    for i in {1..5}; do

        SAVE_FOLDER="./result/${SELECTION_METHOD}_relabel_${RELABEL}"
        mkdir -p "${SAVE_FOLDER}"

        echo "============================================"
        echo "Relabel: ${RELABEL}% (iteration ${i}/5)"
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
