#!/bin/bash
# Example script for running patient-level contrastive learning

# Pure contrastive pre-training (recommended for initial training)
echo "=== Starting Contrastive Pre-training ==="
python -m src.cli.train_contrastive_patch \
  --config configs/train_contrastive.yaml \
  --override \
    train.epochs=100 \
    train.batch_size=8 \
    optim.lr=1e-4 \
    loss.temperature=0.1

# Uncomment below for joint training (contrastive + reconstruction)
# echo "=== Starting Joint Training (Contrastive + Reconstruction) ==="
# python -m src.cli.train_contrastive_patch \
#   --config configs/train_contrastive.yaml \
#   --override \
#     train.epochs=100 \
#     train.batch_size=8 \
#     loss.use_reconstruction=true \
#     loss.w_contrastive=1.0 \
#     loss.w_recon=1.0

# Uncomment below for fine-tuning with smaller learning rate
# echo "=== Starting Fine-tuning ==="
# python -m src.cli.train_contrastive_patch \
#   --config configs/train_contrastive.yaml \
#   --override \
#     train.epochs=50 \
#     train.batch_size=8 \
#     optim.lr=1e-5 \
#     loss.use_reconstruction=true

