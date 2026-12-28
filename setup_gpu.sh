#!/bin/bash
# bash setup_gpu.sh MODEL_FOLDER
# Make .venv-vllm with vLLM 0.30.0 and Patram 1.5 support, using the patch that ships with the model. Needs uv and
# a download of bharatgenai/Patram1.5-7B at revision 02bef1fe7f87ee19288aacca852a7314567e3d96 in MODEL_FOLDER.
set -eu
model=$(cd "$1" && pwd); py=.venv-vllm/bin/python
uv venv --python 3.11 .venv-vllm
uv pip install --python $py vllm==0.30.0 rapidocr==3.10.1 onnxruntime==1.23.2 pyarrow pypdfium2 matplotlib fastapi uvicorn
export VLLM_SITE=$($py -c 'import importlib.util as u; print(u.find_spec("vllm").submodule_search_locations[0])')
$py "$model/vllm_patch/register_arch.py"
cp "$model/vllm_patch/patram15_vllm0.30.0_patched.py" "$VLLM_SITE/model_executor/models/patram15.py"
ln -sfn "$model" model
echo "Ready. Live page: $py app.py --model model    New pages: PYTHON=$py bash evaluate.sh try 200"
