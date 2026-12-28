#!/bin/bash
#SBATCH -J sakshya-exam
#SBATCH -p dgx_all
#SBATCH --qos=gpu2
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=32
#SBATCH --mem=64G
#SBATCH --time=00:55:00
#SBATCH -o log-%x-%j.txt
# sbatch exam.sbatch NAME [forge options]
# Draws the pages on scratch when options are given, runs OCR, then lets Patram read. OCR and reads resume.
set -eu
export VLLM_USE_FLASHINFER_SAMPLER=0 HF_HUB_OFFLINE=1 VLLM_NO_USAGE_STATS=1 DO_NOT_TRACK=1 PYTHONPATH=. TOKENIZERS_PARALLELISM=false
py=${VLLM_PYTHON:-.venv-vllm/bin/python}; name=$1; shift; mkdir -p out; images=images
nvidia-smi --query-gpu=name,driver_version --format=csv,noheader
if [ $# -gt 0 ]; then
  for d in "${SCRATCH:-}" "/scratch/$USER" "/raid/$USER" "/raid/scratch/$USER" "${TMPDIR:-}" /tmp; do
    if [ -n "$d" ] && mkdir -p "$d" 2>/dev/null && [ -w "$d" ]; then break; fi
  done
  images=$(mktemp -d "$d/sakshya-XXXXXX"); trap 'rm -rf "$images"' EXIT; echo "pages in $images"
  $py -m sakshya.forge --seed "$name" --workers 28 --images "$images" --out "$name.jsonl" "$@"; date +"%T drawn"
fi
OMP_NUM_THREADS=2 $py -m sakshya.ocr "$name.jsonl" --images "$images" --out "ocr-$name.jsonl" --workers 15; date +"%T OCR done"
$py -u -m sakshya.fast "$name.jsonl" --images "$images" --ocr "ocr-$name.jsonl" --model "${MODEL:-model}" --out "out/$name.jsonl"
