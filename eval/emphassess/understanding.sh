model_name="qwen_base"
OUTPUT_DIR_BASE=./results/${model_name}
echo "Output dir base: ${OUTPUT_DIR_BASE}"

# =========================
# User-configurable settings
# =========================
NUM_GPU=1 # replace with the number of GPUs you want to use
MODEL_PATH="" # replace with your model path
TOKENIZER_PATH="" # replace with your tokenizer path
ROOT_DIR=""  # replace with the SpeechCombine path
# ========================


for ((i=0; i<NUM_GPU; i++)); do
  CUDA_VISIBLE_DEVICES=$i \
  python prosody_qwen_eval_main.py \
    --output_dir ${OUTPUT_DIR_BASE} \
    --mode "understand" \
    --model_path "$MODEL_PATH" \
    --tokenizer_path "$TOKENIZER_PATH" \
    --root_dir "$ROOT_DIR" \
    --num_shard $NUM_GPU \
    --shard_id $i &
done

wait
echo "All shards finished. Start merging..."

# 3. merge jsonl
MERGED_FILE=${OUTPUT_DIR_BASE}/results_merged.jsonl

cat ${OUTPUT_DIR_BASE}/SpeechCombine*.jsonl > ${MERGED_FILE}

echo "Merged file written to:"
echo "  ${MERGED_FILE}"

python get_results.py --pred_file ${MERGED_FILE}