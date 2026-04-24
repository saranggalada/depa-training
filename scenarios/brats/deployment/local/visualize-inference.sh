#!/bin/bash
set -euo pipefail
export REPO_ROOT="$(git rev-parse --show-toplevel)"
export SCENARIO=brats
IMG="${CONTAINER_REGISTRY:+$CONTAINER_REGISTRY/}depa-training:latest"

# Run inside the training image (torch, torchvision, safetensors, pytrain) with repo mounted at /work.
docker run --rm \
  -v "$REPO_ROOT:/work" \
  -w "/work/scenarios/$SCENARIO" \
  "$IMG" \
  python3 src/visualize_inference.py \
  --data-root "/work/scenarios/$SCENARIO/data/brats_A/preprocessed" \
  --weights "/work/scenarios/$SCENARIO/modeller/output/trained_model.safetensors" \
  --model-config "/work/scenarios/$SCENARIO/config/model_config.json" \
  --out "/work/scenarios/$SCENARIO/modeller/output/inference_viz" \
  --num-samples 15 \
  --device cpu

echo "Figures: $REPO_ROOT/scenarios/$SCENARIO/modeller/output/inference_viz/"
