from huggingface_hub import hf_hub_download, snapshot_download

# Emphassess audio evaluator
hf_hub_download(
    repo_id="speechCombine/SpeechCombine",
    filename="eval/emphassess/model/pytorch_model.bin",
    repo_type="model",
    local_dir="./",
)

# SpeechCombine model and tokenizer
snapshot_download(
    repo_id="speechCombine/SpeechCombine",
    allow_patterns="Exps/speech_combine/*",
    repo_type="model",
    local_dir="./",
)

# speaker embeddings for TTS
hf_hub_download(
    repo_id="speechCombine/SpeechCombine",
    filename="tts/spk_embs/ccakl_0001.pkl",
    repo_type="model",
    local_dir="./",
)

# TTS model
hf_hub_download(
    repo_id="speechCombine/SpeechCombine",
    filename="tts/Models/epoch_2nd_00049.pth",
    repo_type="model",
    local_dir="./",
)

# JDC model
hf_hub_download(
    repo_id="speechCombine/SpeechCombine",
    filename="tts/JDC/bst.t7",
    repo_type="model",
    local_dir="./",
)

# ASR model
hf_hub_download(
    repo_id="speechCombine/SpeechCombine",
    filename="tts/ASR/epoch_00080_model.safetensors",
    repo_type="model",
    local_dir="./",
)

# Training data for SpeechCombine
hf_hub_download(
    repo_id="speechCombine/SpeechCombine",
    filename="training_data.jsonl",
    repo_type="model",
    local_dir="./",
)

# URO Bench evaluation data
hf_hub_download(
    repo_id="speechCombine/SpeechCombine",
    filename="eval/URO-Bench-data.zip",
    repo_type="model",
    local_dir="./",
)

# EmphAssess evaluation data
hf_hub_download(
    repo_id="speechCombine/SpeechCombine",
    filename="eval/emphassess/data.zip",
    repo_type="model",
    local_dir="./",
)

# VoiceBench evaluation data
snapshot_download(
    repo_id="speechCombine/SpeechCombine",
    allow_patterns="eval/VoiceBench/datasets/*",
    repo_type="model",
    local_dir="./",
)