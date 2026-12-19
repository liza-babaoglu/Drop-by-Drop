# Models used in our experiments (source this file). Qwen3 models need requirements-qwen3.txt (transformers 4.51).
# Set MODEL_ROOT to read local copies instead (e.g. MODEL_ROOT=/models -> /models/Qwen2.5-7B-Instruct).
declare -A MODELS=(
  [qwen2.5-0.5b]=Qwen/Qwen2.5-0.5B-Instruct
  [qwen2.5-3b]=Qwen/Qwen2.5-3B
  [qwen2.5-7b]=Qwen/Qwen2.5-7B-Instruct
  [qwen2.5-14b]=Qwen/Qwen2.5-14B-Instruct
  [qwen2.5-32b]=Qwen/Qwen2.5-32B-Instruct
  [gemma-2b]=google/gemma-2b
  [mistral-7b]=mistralai/Mistral-7B-v0.3
  [llama-3.1-8b]=meta-llama/Llama-3.1-8B
  [qwen3-0.6b]=Qwen/Qwen3-0.6B
  [qwen3-4b]=Qwen/Qwen3-4B
)
QWEN25_AND_OTHERS="qwen2.5-0.5b qwen2.5-3b qwen2.5-7b qwen2.5-14b qwen2.5-32b gemma-2b mistral-7b llama-3.1-8b"
QWEN3="qwen3-0.6b qwen3-4b"

model_path () {  # $1 = short name
  local id=${MODELS[$1]}
  if [ -n "${MODEL_ROOT:-}" ]; then echo "$MODEL_ROOT/${id#*/}"; else echo "$id"; fi
}
