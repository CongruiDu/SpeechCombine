run_name=${1:-temp}

export WANDB_API_KEY=""

ROOT_DIR=""  # replace with the SpeechCombine path

output_dir="${ROOT_DIR}/Exps/${run_name}"
mkdir -p $output_dir
cp "$0" ${output_dir}/$(date +"%Y-%m-%d-%H-%M-%S").sh

torchrun --nproc_per_node=1 --master_port=1698 ./finetune.py \
    --base_model 'Qwen/Qwen3-8B' \
    --data_path "${ROOT_DIR}/training_data.jsonl" \
    --data_val_path 'none' \
    --output_dir "${output_dir}" \
    --disable_tqdm False \
    --batch_size 1 \
    --micro_batch_size 1 \
    --num_epochs 15 \
    --warmup_ratio 0.1 \
    --logging_steps 1 \
    --eval_steps 2000 \
    --save_steps 3178 \
    --save_start_steps 3178 \
    --save_total_limit 500 \
    --weight_decay 0.1 \
    --learning_rate 1e-4 \
    --caption_before_prob 0.3 \
    --caption_after_prob 0.3 \
    --cutoff_len 11000 \
    --val_set_size 2000 \
    --num_proc 16\
    --lora_r 32 \
    --lora_alpha 64 \
    --up_sample_high False \
    --lora_dropout 0.05 \
    --lora_target_modules '[q_proj,k_proj,v_proj,o_proj,gate_proj,up_proj,down_proj]' \
    --train_on_inputs False \
    --group_by_length False \
    --wandb_project 'SpeechCombine' \
    --attn_implementation "flash_attention_2" \
    --gradient_checkpointing True
pkill -f wandb
