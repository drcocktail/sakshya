#!/bin/bash
#SBATCH -J sakshya-demo
#SBATCH -p dgx_all
#SBATCH --qos=gpu2
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH --time=00:30:00
#SBATCH -o log-%x-%j.txt
# sbatch demo.sbatch                 serve the page on the GPU node, port 8765, until the time limit
# sbatch demo.sbatch cases.json      send every saved case to the page and write out/live.jsonl
set -eu
export VLLM_USE_FLASHINFER_SAMPLER=0 HF_HUB_OFFLINE=1 VLLM_NO_USAGE_STATS=1 DO_NOT_TRACK=1 PYTHONPATH=. TOKENIZERS_PARALLELISM=false
py=${VLLM_PYTHON:-.venv-vllm/bin/python}
if [ $# -eq 0 ]; then exec $py -u app.py --model "${MODEL:-model}"; fi
$py -u app.py --model "${MODEL:-model}" & app=$!; trap "kill $app" EXIT
until curl -sf localhost:8765/state > /dev/null; do kill -0 $app; sleep 3; done
$py -c '
import json, sys, time, urllib.request
with open("out/live.jsonl", "w") as f:
    for c in json.load(open(sys.argv[1])):
        t = time.time()
        try:
            r = json.load(urllib.request.urlopen(urllib.request.Request("http://localhost:8765/ask", json.dumps(c["body"]).encode()), timeout=300))
        except Exception as e:
            r = dict(status="error", detail=repr(e))
        print(json.dumps(dict(name=c["name"], gold=c["gold"], seconds=round(time.time() - t, 1), **r), ensure_ascii=False), file=f, flush=True)
' "$1"
