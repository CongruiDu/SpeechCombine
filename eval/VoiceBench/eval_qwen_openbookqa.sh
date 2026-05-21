set -euo pipefail
# =========================
# User-configurable settings
# =========================
NUM_GPU=1 # replace with the number of GPUs you want to use
SAVE_DIR="./results/qwen_speech_combine"
MODEL_PATH="" # replace with your model path
TOKENIZER_PATH="" # replace with your tokenizer path
# =========================

for i in $(seq 0 $((NUM_GPU-1))); do
  echo "GPU $i | shard $i/$NUM_GPU "

  CUDA_VISIBLE_DEVICES=$i \
  python main_eval_prosody_multi.py \
    --model prosody_qwen \
    --data openbookqa \
    --split test \
    --model_path "$MODEL_PATH" \
    --tokenizer_path "$TOKENIZER_PATH" \
    --num_shards "${NUM_GPU}" \
    --shard_id "${i}" \
    --save_dir "${SAVE_DIR}" &
done

wait

cd "$SAVE_DIR"
cat *openbookqa-test*.jsonl > merged_openbookqa.jsonl