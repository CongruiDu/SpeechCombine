# SpeechCombine

SpeechCombine fine-tunes Qwen-based language models for speech/prosody-aware generation and evaluates the resulting models on EmphAssess, URO Bench, and VoiceBench.

---

### 🔊 Demo
[https://auspicious3000.github.io/SpeechCombine-Demo](https://auspicious3000.github.io/SpeechCombine-Demo)

### 🤗 Model Checkpoints
[https://huggingface.co/speechCombine/SpeechCombine](https://huggingface.co/speechCombine/SpeechCombine)

---

## Repository Layout

```text
.
|-- data/                 # Training data and data processing scripts
|-- src/               # Fine-tuning and LoRA merge scripts
|-- Exps/                  # Training outputs
|-- tts/                   # TTS model and synthesis scripts
|-- eval/
|   |-- emphassess/       # EmphAssess generation and understanding evaluation
|   |-- URO_Bench/        # URO Bench evaluation
|   |-- URO-Bench-data/   # URO Bench data
|   |-- VoiceBench/       # VoiceBench evaluation
-- download.py            # Data and pretrained model download script
-- requirements.txt
```
## Supported Datasets and Tasks

| Dataset | task | Catagory |
|----------|----------|----------|
| Emphassess | Emph Detection | Speech Understanding |
| Emphassess | Emph Generation | Speech Generation |
| URO Bench | UnderEmo | Speech Understanding |
| URO Bench | GenEmo | Speech Generation |
| URO Bench | GSM8k | Reasoning |
| URO Bench | Truthful | Reasoning |
| URO Bench | MLC | Reasoning |
| URO Bench | MLCpro | Reasoning |
| VoiceBench | OpenbookQA | QA |
| VoiceBench | MMSU | QA |

## SpeechCombine Environment Installation

Python 3.10 is recommended:

```bash
conda create -n speech_combine python=3.10
conda activate speech_combine
```

Install dependencies:

```bash
pip install -r requirements.txt
python -m pip install flash-attn==2.6.3 --no-build-isolation
conda install -c conda-forge ffmpeg
pip install -e .
```

## Voicebench Environment Installation
```bash
conda create -n voicebench python=3.10
conda activate voicebench
pip install torch==2.1.2 torchvision==0.16.2 torchaudio==2.1.2 --index-url https://download.pytorch.org/whl/cu121
pip install xformers==0.0.23 --no-deps
cd eval/VoiceBench
pip install -r requirements.txt
```

## Emphassess Environment Installation
```bash
conda create --name emphassess python=3.10
conda activate emphassess
pip install torch torchaudio --index-url https://download.pytorch.org/whl/cu118
cd eval/emphassess
pip install --editable .
conda install -c conda-forge ffmpeg=6
```

## Data Preparation
To prepare training data and pretrained speechCombine model, run:

```bash
python download.py
cd eval
unzip URO-Bench-data.zip
cd emphassess
unzip data.zip
```

## Training

The default training entry point is [src/train.sh](src/train.sh). It launches [src/finetune.py](src/finetune.py) with `torchrun`.

Run from the repository root:

```bash
cd src
bash train.sh <run_name>
```

Review these options before training:

| Option | Description |
| --- | --- |
| `--base_model` | Base model, currently `Qwen/Qwen3-8B` |
| `--data_path` | Training data path, currently `../data/split_5-7_5_per_sample_shuffle_emo*20.jsonl` |
| `--output_dir` | Checkpoint, log, and snapshot output directory |
| `--batch_size` / `--micro_batch_size` | Global batch size and per-device micro batch size |
| `--num_epochs` | Number of training epochs |
| `--learning_rate` | Learning rate |
| `--lora_r` / `--lora_alpha` / `--lora_dropout` | LoRA configuration |
| `--lora_target_modules` | Modules where LoRA adapters are inserted |
| `--cutoff_len` | Maximum sequence length |
| `--attn_implementation` | Attention implementation, currently `flash_attention_2` |

## Merge LoRA Weights

After training, use [src/merge_lora.py](src/merge_lora.py) to merge a LoRA adapter into the Qwen instruct model with embedding delta correction:

```bash
cd src
python merge_lora.py \
  --lora_path <SpeechCombine_path>/Exps/<run_name>/checkpoint-<step> \
  --tok_path <SpeechCombine_path>/Exps/<run_name>/tokenizer \
  --scaling 0.85
```

Default model settings:

- `--base_id`: `Qwen/Qwen3-8B-Base`
- `--instruct_id`: `Qwen/Qwen3-8B`
- `--scaling`: LoRA scaling factor. Current evaluation scripts commonly use `0.85`.

The merged model is saved to:

```text
<lora_path>/i+delta/lora_scale_<scaling>
```

## Evaluation

### EmphAssess

Evaluate emphasis generation:

```bash
cd eval/emphassess
bash gen_eval.sh # you should update the model path, tokenizer path, and root dir in gen_eval.sh before running
```

Evaluate emphasis understanding:

```bash
cd eval/emphassess
bash understanding.sh # you should update the model path, tokenizer path, and root dir in understanding.sh before running
```

### URO Bench

Before running the URO Bench, you need to set up the ChatGPT api configuration by changing the `OPENAI_API_KEY` in `eval/URO_Bench/scripts/config.sh` and `api_version` and `endpoint` in `eval/URO_Bench/metrics/mark_gpt.py`.

Run the default example:

```bash
cd eval/URO_Bench
bash scripts/example.sh scripts/config.sh # update MODEL_PATH, TOKENIZER_PATH, and ROOT_DIR in config.sh before running
```

### VoiceBench

VoiceBench inference scripts are under `eval/VoiceBench/`. Common entry points include:

- `eval_qwen_mmsu.sh`: MMSU evaluation
- `eval_qwen_openbookqa.sh`: OpenBookQA evaluation

Example:

```bash
cd eval/VoiceBench
bash eval_qwen_mmsu.sh # update MODEL_PATH and TOKENIZER_PATH before running
```

After inference, aggregate scores:

```bash
conda activate voicebench
cd eval/VoiceBench
bash get_results.sh
```

Run the following command to get the results. Make sure `--src_file` points to the merged prediction file you want to score, for example:

```bash
python evaluate.py \
  --evaluator mcq \
  --src_file results/<exp_name>/<dataset>_merged.jsonl
```
