
set -euo pipefail

# =========================
# User-configurable settings
# =========================
MODEL_SCRIPT="prosody_qwen_eval_main.py"

OUTPUT_DIR="./results/qwen_base"   
AUDIO_DIR="$OUTPUT_DIR/audio"

MODEL_PATH="" # replace with your model path
TOKENIZER_PATH="" # replace with your tokenizer path
ROOT_DIR=""  # replace with the SpeechCombine path

GOLD_DF="data/gold_df_filtered.json"
DF_MODELX="$OUTPUT_DIR/df_MODELX.json"

EMPH_MODEL_PATH="model"
EMPH_RESULTS_JSON="$OUTPUT_DIR/results.json"

TGT_LANG="en"
MODE="generate"

ENV_EMPH="emphassess"


log() { echo -e "\n[$(date '+%F %T')] $*\n"; }

# =========================
# 0) Pre-flight checks
# =========================
log "Pre-flight checks"
[[ -f "$MODEL_SCRIPT" ]] || { echo "ERROR: model script not found: $MODEL_SCRIPT"; exit 1; }
[[ -f "$GOLD_DF" ]] || { echo "ERROR: gold_df.json not found: $GOLD_DF"; exit 1; }
mkdir -p "$OUTPUT_DIR"

# =========================
# 1) Run your speech model
# =========================

python "$MODEL_SCRIPT" --output_dir "$OUTPUT_DIR" --mode "$MODE" --model_path "$MODEL_PATH" --tokenizer_path "$TOKENIZER_PATH" --root_dir "$ROOT_DIR"

if [[ ! -d "$AUDIO_DIR" ]]; then
  echo "ERROR: audio dir not found: $AUDIO_DIR"
  exit 1
fi

AUDIO_COUNT=$(find "$AUDIO_DIR" -maxdepth 1 -type f -name "*.wav" | wc -l | tr -d ' ')
log "Audio generated: $AUDIO_COUNT wav files"

# =========================
# 2) Build df_MODELX.json
# =========================
MAX_SAMPLES="" 
log "Step 2/3: Build df_MODELX.json"
python - <<PY
import os
import pandas as pd

gold_path = r"$GOLD_DF"
audio_dir = r"$AUDIO_DIR"
out_path  = r"$DF_MODELX"
tgt_lang  = r"$TGT_LANG"
max_samples = r"$MAX_SAMPLES"

gold_df = pd.read_json(gold_path, orient="records", lines=True)
df = gold_df.copy()

if max_samples.strip():
    df = df.head(int(max_samples)).reset_index(drop=True)

df["tgt_lang"] = tgt_lang
df["tgt_audiopath"] = df["id"].apply(lambda _id: os.path.join(audio_dir, f"{_id}.wav"))

missing = df.loc[~df["tgt_audiopath"].apply(os.path.exists), ["id", "tgt_audiopath"]]
print("Missing audio rows:", len(missing))
if len(missing) > 0:
    print("WARNING: Missing audio files (showing up to 10):")
    print(missing.head(10).to_string(index=False))
    print("These rows will be skipped during evaluation and scored as zero.")

df.to_json(out_path, orient="records", lines=True)
print("Wrote:", out_path)
print("Rows:", len(df))
PY

# =========================
# 3) Run EmphAssess
# =========================
log "Step 3/3: Run EmphAssess (env: $ENV_EMPH)"
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate "$ENV_EMPH"

TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1 emphassess \
  "$DF_MODELX" \
  "$EMPH_RESULTS_JSON" \
  "$EMPH_MODEL_PATH" \
  --overwrite

log "DONE. Results in: $OUTPUT_DIR"
