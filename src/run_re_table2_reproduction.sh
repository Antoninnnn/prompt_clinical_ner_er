#!/usr/bin/env bash
set -euo pipefail

# Reproduce RE fine-tuning runs from Table 2 style setup:
# - BioClinicalBERT: batch=8 lr=1e-5 epochs=20
# - Llama-3.2-1B/3B-Instruct: batch=8 lr=1e-5 epochs=5 max_len=1024

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
SRC_DIR="${ROOT_DIR}/src"
PREP_DIR="${ROOT_DIR}/prepared_re"
OUT_DIR="${ROOT_DIR}/outputs/re_table2"
CACHE_DIR="${ROOT_DIR}/.cache"

export HF_HOME="${CACHE_DIR}/huggingface"
export HUGGINGFACE_HUB_CACHE="${HF_HOME}/hub"
export HF_DATASETS_CACHE="${HF_HOME}/datasets"
export TRANSFORMERS_CACHE="${HF_HOME}/transformers"
export PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True"

if [[ -z "${HF_TOKEN:-}" ]]; then
  echo "Error: HF_TOKEN is not set. Export your Hugging Face token before running."
  exit 1
fi

hf auth login --token "${HF_TOKEN}"

mkdir -p "${OUT_DIR}"
mkdir -p "${HF_HOME}" "${HUGGINGFACE_HUB_CACHE}" "${HF_DATASETS_CACHE}" "${TRANSFORMERS_CACHE}"

python3 "${SRC_DIR}/re_finetune_prepare.py" --dataset i2b2 --project-root "${ROOT_DIR}" --output-dir "${PREP_DIR}"
python3 "${SRC_DIR}/re_finetune_prepare.py" --dataset biored --project-root "${ROOT_DIR}" --output-dir "${PREP_DIR}"

# i2b2 RE
# python3 "${SRC_DIR}/re_finetune_bert.py" \
#   --data-dir "${PREP_DIR}/i2b2" \
#   --model-name "emilyalsentzer/Bio_ClinicalBERT" \
#   --output-dir "${OUT_DIR}/i2b2_bioclinicalbert" \
#   --batch-size 8 --learning-rate 1e-5 --epochs 20

# python3 "${SRC_DIR}/re_finetune_llama.py" \
#   --data-dir "${PREP_DIR}/i2b2" \
#   --model-name "meta-llama/Llama-3.2-1B-Instruct" \
#   --output-dir "${OUT_DIR}/i2b2_llama32_1b" \
#   --batch-size 8 --learning-rate 1e-5 --epochs 5 --max-length 1024

# python3 "${SRC_DIR}/re_finetune_llama.py" \
#   --data-dir "${PREP_DIR}/i2b2" \
#   --model-name "meta-llama/Llama-3.2-3B-Instruct" \
#   --output-dir "${OUT_DIR}/i2b2_llama32_3b" \
#   --batch-size 1 --grad-accum-steps 8 --learning-rate 1e-5 --epochs 5 --max-length 1024

# BioRED RE
python3 "${SRC_DIR}/re_finetune_bert.py" \
  --data-dir "${PREP_DIR}/biored" \
  --model-name "emilyalsentzer/Bio_ClinicalBERT" \
  --output-dir "${OUT_DIR}/biored_bioclinicalbert" \
  --batch-size 8 --learning-rate 1e-5 --epochs 20

python3 "${SRC_DIR}/re_finetune_llama.py" \
  --data-dir "${PREP_DIR}/biored" \
  --model-name "meta-llama/Llama-3.2-1B-Instruct" \
  --output-dir "${OUT_DIR}/biored_llama32_1b" \
  --batch-size 8 --learning-rate 1e-5 --epochs 5 --max-length 1024

# python3 "${SRC_DIR}/re_finetune_llama.py" \
#   --data-dir "${PREP_DIR}/biored" \
#   --model-name "meta-llama/Llama-3.2-3B-Instruct" \
#   --output-dir "${OUT_DIR}/biored_llama32_3b" \
#   --batch-size 1 --grad-accum-steps 8 --learning-rate 1e-5 --epochs 5 --max-length 1024

echo "Completed. Metrics are under: ${OUT_DIR}/*/metrics.json"
