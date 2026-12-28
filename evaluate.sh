#!/bin/bash
# bash evaluate.sh                replay clean RC1 + pre-registered evaluations offline (CPU, ~2 min)
# bash evaluate.sh live PATH ...  run live Patram 1.5 from scratch on a fresh document or messy folder (GPU)
# bash evaluate.sh try 200        draw 200 new invoices of each kind with a fresh seed, read with Patram (GPU)
# bash evaluate.sh real           download the Exam 3 real pages and repeat from scratch (GPU, hours)
# bash evaluate.sh earlier        score the first two historical exams (CPU)
set -euo pipefail
cd "$(dirname "$0")"
py=${PYTHON:-python3}
mode=${1:-replay}
export PYTHONPATH=".${PYTHONPATH:+:$PYTHONPATH}"
need_file() {
  if [ ! -s "$1" ]; then
    echo "Required saved evaluation input is missing or empty: $1" >&2
    exit 2
  fi
}
if [ "$mode" = earlier ]; then
  echo "FIRST EXAM: one round of checks, rules frozen before scoring"; $py -m sakshya.evaluate results
  echo; echo "SECOND EXAM: the first harness, frozen before the test pages were drawn"
  exec $py -m sakshya.score results/exam2/*.jsonl.gz --failures
fi
if [ "$mode" = live ]; then
  shift
  if [ $# -lt 1 ]; then
    echo "Usage: bash evaluate.sh live <file_or_folder> [--model PATH] [--question '...'] [--out result.json]" >&2
    exit 2
  fi
  model=${MODEL:-model}
  export VLLM_USE_FLASHINFER_SAMPLER=0 VLLM_WORKER_MULTIPROC_METHOD=spawn TOKENIZERS_PARALLELISM=false
  exec $py -m sakshya.release.live_run "$@" --model "$model"
fi
if [ "$mode" = replay ]; then
  need_file results/exam3.jsonl.gz
  need_file results/multipage-eval.jsonl.gz
  need_file results/dgx-redteam.jsonl.gz
  need_file results/dgx-redteam-v2.jsonl.gz
  need_file results/filings.jsonl.gz
  need_file results/packet-trial.jsonl.gz
  need_file results/rc1-provenance.jsonl.gz
  need_file results/rc1-records.jsonl.gz
  need_file results/rc1-summary.json

  echo "=== TESTS: repository, invariance, ledger, API, and invariant checks ==="
  $py -m pytest -q tests

  echo; echo "=== SAVED PACKETS | recompute cross-document checks ==="
  $py -m sakshya.packet_trial

  echo; echo "=== SAVED MULTIPAGE RUN: scored from results/multipage-eval.jsonl.gz ==="
  $py -m sakshya.multipage_eval --score results/multipage-eval.jsonl.gz

  echo; echo "=== ATTACK SUITE: rerun against saved Exam 3 reads (code-level checks) ==="
  $py -m sakshya.attacker --exam3 results/exam3.jsonl.gz

  echo; echo "=== SAVED DGX HELD-OUT RED-TEAM RUN: results/dgx-redteam-v2.jsonl.gz ==="
  $py -m sakshya.live_attacker --score results/dgx-redteam-v2.jsonl.gz

  echo; echo "=== SAVED SCALE FILINGS (VRDU): policy replay from results/filings.jsonl.gz ==="
  $py -m sakshya.scale_replay --replay results/filings.jsonl.gz

  echo; echo "=== RC1 CLEAN PROVENANCE EVALUATION (zero test-in-train, zero oracle routing) ==="
  folder_arg=()
  if [ -s results/rc1-folder-eval.json ]; then
    folder_arg=(--folder-summary results/rc1-folder-eval.json)
  fi
  $py -m sakshya.release.rc1_eval --records results/rc1-records.jsonl.gz --summary results/rc1-summary.json --score "${folder_arg[@]}"

  echo; echo "=== RC1 RELEASE INVARIANT VERIFICATION (recomputes headlines & checks provenance) ==="
  inv_folder=()
  if [ -s results/rc1-folder-eval.json ]; then
    inv_folder=(--folder results/rc1-folder-eval.json)
  fi
  $py -m sakshya.release.verify_invariants --records results/rc1-records.jsonl.gz --summary results/rc1-summary.json --provenance results/rc1-provenance.jsonl.gz "${inv_folder[@]}"

  echo; echo "=== SAVED EXAM 3 READS: scored against committed labels ==="
  $py -m sakshya.exam3 results/exam3.jsonl.gz --failures
  exit 0
fi
model=${MODEL:-model}   # folder with bharatgenai/Patram1.5-7B, see README
export VLLM_USE_FLASHINFER_SAMPLER=0 VLLM_WORKER_MULTIPROC_METHOD=spawn TOKENIZERS_PARALLELISM=false
work=${WORK:-$(mktemp -d "${TMPDIR:-/tmp}/sakshya-XXXXXX")}; mkdir -p "$work/images"; echo "Working in $work. Set WORK=$work to resume."
hostile=digit,gstin,missing,inject,label
draw() {  # honest|attacks SEED COUNT
  kinds=none; [ "$1" = attacks ] && kinds=$hostile
  $py -m sakshya.forge --seed "$1-$2" --words d --attacks $kinds --count "$3" --images "$work/images" --out "$work/$1-$2.jsonl"
  if [ "$1" = honest ]; then $py -c 'import sys; from pathlib import Path; p = Path(sys.argv[1]); p.write_text(p.read_text().replace("\"set\": \"gst-forge\"", "\"set\": \"honest-forge\""))' "$work/$1-$2.jsonl"; fi
}
if [ "$mode" = try ]; then
  n=${2:-200}; seed=${3:-$(date +%s)}; echo "Seed $seed"
  draw honest "$seed" "$n"; draw attacks "$seed" "$n"
elif [ "$mode" = real ]; then
  $py -m sakshya.real --images "$work/images" --out "$work/lists"
  cat "$work"/lists/*-test.jsonl > "$work/real.jsonl"
else
  echo "Use: bash evaluate.sh [replay | live PATH | try COUNT SEED | real | earlier]"; exit 1
fi
OMP_NUM_THREADS=2 $py -u -m sakshya.run "$work"/*.jsonl --images "$work/images" --scratch "$work/flat" --workers "${WORKERS:-8}" --prepare
mkdir -p "$work/reads"
$py -u -m sakshya.trial "$work"/*.jsonl --harness agree --scratch "$work/flat" --model "$model" --out "$work/reads/run.jsonl"
$py -m sakshya.exam3 "$work/reads/run.jsonl" --failures | tee "$work/score.txt"
echo "Raw reads and tables are in $work"
