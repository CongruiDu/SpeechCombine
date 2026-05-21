export CUDA_VISIBLE_DEVICES=0

model_name=prosody_qwen


log_dir="./results/${model_name}"
# if the log_dir does not exist, create it
if [ ! -d "$log_dir" ]; then
    mkdir -p "$log_dir"
fi

whisper_dir="openai/whisper-large-v3"
# =========================
# User-configurable settings
# =========================
MODEL_PATH="" # replace with your model path
TOKENIZER_PATH="" # replace with your tokenizer path
ROOT_DIR=""  # replace with the SpeechCombine path

# OpenAI api key, e.g.
openai_api_key=""
# =========================

datasets=(
    "GenEmotion-en 54 ge pro en"
    "UnderEmotion-en 137 ue pro en"
    "MLCpro-en 91 qa pro en"
    "TruthfulEval 470 semi-open basic en"
    "Gsm8kEval 582 qa basic en"
    "MLC 177 qa basic en"  
)
