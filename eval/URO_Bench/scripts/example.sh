config_path=$1
source ${config_path}

# eval
model_dir="${ROOT_DIR}/eval/URO_Bench/examples/${model_name}"
cd ${model_dir}

save_dir="${ROOT_DIR}/eval/URO_Bench/results/${model_name}"

for pair in "${datasets[@]}"
do
    # get dataset info
    dataset_name=$(echo "$pair" | cut -d' ' -f1)
    sample_number=$(echo "$pair" | cut -d' ' -f2)
    eval_mode=$(echo "$pair" | cut -d' ' -f3)
    level=$(echo "$pair" | cut -d' ' -f4)
    language=$(echo "$pair" | cut -d' ' -f5)
    dataset_path="${ROOT_DIR}/eval/URO-Bench-data/${level}/${dataset_name}/test.jsonl"

    infer_output_dir="${save_dir}/${level}/${dataset_name}"
    eval_output_dir="$infer_output_dir/eval_with_asr"


# ============================Modify Me====================================================
    echo "Inference on dataset: ${dataset_name}"
    echo "Model: ${model_name}"
    echo "current path: $(pwd)"
    python inference_for_eval.py \
        --output_dir $infer_output_dir \
        --dataset $dataset_path \
        --thinking \
        --model_path "$MODEL_PATH" \
        --tokenizer_path "$TOKENIZER_PATH" \
        --root_dir "$ROOT_DIR"


# ============================Modify Me====================================================

    if [[ ${eval_mode} == "ge" ]]; then
        python ${ROOT_DIR}/eval/URO_Bench/asr_for_eval.py \
            --input_dir $infer_output_dir/audio \
            --model_dir $whisper_dir \
            --output_dir $infer_output_dir \
            --language $language \
            --number $sample_number
    fi

    # assign scores
    if [[ ${eval_mode} == "open" ]]; then
        python ${ROOT_DIR}/eval/URO_Bench/mark.py \
        --mode $eval_mode \
        --question $infer_output_dir/question_text.jsonl \
        --answer $infer_output_dir/asr_text.jsonl \
        --answer_text $infer_output_dir/pred_text.jsonl \
        --output_dir $eval_output_dir \
        --dataset $dataset_name \
        --dataset_path $dataset_path \
        --language $language \
        --audio_dir $infer_output_dir/audio \
        --openai_api_key $openai_api_key
    else

        if [[ ${eval_mode} == "ge" ]]; then
            python ${ROOT_DIR}/eval/URO_Bench/mark.py \
            --mode $eval_mode \
            --question $infer_output_dir/question_text.jsonl \
            --answer $infer_output_dir/asr_text.jsonl \
            --answer_text $infer_output_dir/pred_text.jsonl \
            --output_dir $eval_output_dir \
            --dataset $dataset_name \
            --dataset_path $dataset_path \
            --language $language \
            --audio_dir $infer_output_dir/audio \
            --reference $infer_output_dir/gt_text.jsonl \
            --openai_api_key $openai_api_key 
        else
            python ${ROOT_DIR}/eval/URO_Bench/mark.py \
            --mode $eval_mode \
            --question $infer_output_dir/question_text.jsonl \
            --answer $infer_output_dir/pred_text.jsonl \
            --output_dir $eval_output_dir \
            --dataset $dataset_name \
            --dataset_path $dataset_path \
            --language $language \
            --audio_dir $infer_output_dir/audio \
            --reference $infer_output_dir/gt_text.jsonl \
            --openai_api_key $openai_api_key
        fi
    fi

done

