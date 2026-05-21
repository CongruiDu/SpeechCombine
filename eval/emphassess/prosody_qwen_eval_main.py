import os
import re
import json
import torch
import pickle
import logging
import argparse
import jsonlines
import numpy as np
import soundfile as sf

from tqdm import tqdm
from copy import copy
from collections import deque
from transformers import AutoTokenizer, set_seed
from vllm import LLM, SamplingParams

from utils import construct_question, extract_emphasized_words, Evaluator
from speechcombine.utils import (
    _text_to_phonemes,
    parse_prs_token_sequence,
    find_consecutive_indices,
)
from tts.utils import load_tts, inference, _pad, _punctuation
from speechcombine.logits_processor import (
    ForceSep1ThenSpkPreferEOS,
    FormatForcingLogitsProcessor,
    ForcePrefixAndBlockRangeUntilEndThink,
    TemperatureLogitsProcessor,
)

os.environ["VLLM_USE_V1"] = "0"


def load_sdm(model_path=None,tokenizer_path=None):
    tokenizer = AutoTokenizer.from_pretrained(tokenizer_path)
    model = LLM(model=model_path, tokenizer=tokenizer_path, gpu_memory_utilization=0.8)
    
    return model, tokenizer


def respond(
    input_audio,
    output_path,
    tts_model=None,
    id2sym=None,
    text_cleaner=None,
    model=None,
    model_params=None,
    tokenizer=None,
    mode="understand",
    instruction="",
    user_back="",
    thinking=True,
    behind_think="Okay,",
    root_dir=None
):
    """
    input_audio: the path of the input audio
    output_path: the path to write the output audio
    you can pass the necessary parameters as needed
    remember to return the textual response
    """
    ##### Load spk emb#####
    device = "cuda" if torch.cuda.is_available() else "cpu"
    set_seed(0)
    with open(f"{root_dir}/tts/spk_embs/ccakl_0001.pkl", "rb") as ff:
        spk_emb = pickle.load(ff)
    spk_emb = spk_emb.to(device)
    sty_emb = torch.zeros_like(spk_emb)
    ########################

    silence = np.zeros(6000, dtype=np.float32)
    max_num_sentence = 20
    spk = "<|num_tk_400|>"
    sep1_id = tokenizer.convert_tokens_to_ids("[SEP_1]")
    num_0_id = tokenizer.convert_tokens_to_ids("<|num_tk_0|>")
    end_think_id = tokenizer.convert_tokens_to_ids("</think>")
    sil_id = tokenizer.convert_tokens_to_ids("<SIL>")
    spk_id = tokenizer.convert_tokens_to_ids(spk)
    eos_id = tokenizer.convert_tokens_to_ids("<|im_end|>")
    stop = False
    thinking_content = ""
    combined = []
    temperature_logit_processor = TemperatureLogitsProcessor(
        0.1, 0.7, num_0_id, num_0_id + 513
    )

    if mode == "understand":
        path2prosody = pickle.load(open("./data/path2prosody_v2.dict", "rb"))
        prosody_tk = path2prosody[input_audio["input_audio"]]
    else:
        path2prosody = pickle.load(open("./data/path2prosody_gen_v2.dict", "rb"))
        prosody_tk = path2prosody[input_audio]
    system_prompt = """You are a helpful assistant.
    Always follow the user's instructions precisely and respond with what is required.
    Please read the instructions carefully before answering.
    Your responses must strictly align with the user's intent and constraints.
    """
    if mode == "understand":
        all_inputs = [
            "Audio and prosody: " + prosody_tk + " " + input_audio["question"]
        ]
        model_message = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": instruction + all_inputs[0] + user_back},
        ]
    else:
        model_message = [
            {"role": "system", "content": system_prompt},
            {
                "role": "user",
                "content": "In this task, you are asked to read a sentence with emphasized words. You MUST output only the exact sentence that should be spoken. Please normalize number in your output. "
                + prosody_tk,
            },
        ]

    model_text_content = []
    model_content = deque()
    model_content_size = 0
    for j in range(max_num_sentence):
        if stop:
            break
        if j > 0:
            thinking = False
            prosody_proc = ForceSep1ThenSpkPreferEOS(
                tokenizer=tokenizer,
                sep1_id=sep1_id,
                spk_id=spk_id,
                value_range=(sil_id, len(tokenizer)),
                sep1_bias=0,
                eos_bias=0,
            )
        if j > 1:
            model_message[-1]["content"] = "".join(model_content)
            prompt = tokenizer.apply_chat_template(
                model_message,
                tokenize=False,
                add_generation_prompt=False,
                enable_thinking=False,
            )
            prompt = prompt[: prompt.rfind("<|im_end|>")]
        elif j == 1:
            model_message.append(
                {"role": "assistant", "content": "".join(model_content)}
            )
            prompt = tokenizer.apply_chat_template(
                model_message,
                tokenize=False,
                add_generation_prompt=False,
                enable_thinking=False,
            )
            prompt = prompt[: prompt.rfind("<|im_end|>")]
        elif thinking:
            prompt = tokenizer.apply_chat_template(
                model_message,
                tokenize=False,
                add_generation_prompt=True,
                enable_thinking=True,
            )
        else:
            prompt = tokenizer.apply_chat_template(
                model_message,
                tokenize=False,
                add_generation_prompt=True,
                enable_thinking=False,
            )
            prosody_proc = ForceSep1ThenSpkPreferEOS(
                tokenizer=tokenizer,
                sep1_id=sep1_id,
                spk_id=spk_id,
                value_range=(sil_id, len(tokenizer)),
                sep1_bias=0,
                eos_bias=0,  # 50
            )

        formatForcing_proc = FormatForcingLogitsProcessor(
            tokenizer=tokenizer,
            sep1_id=sep1_id,
            eos_id=eos_id,
            value_range=(num_0_id, num_0_id + 513),
        )
        if thinking:
            thinking_proc = ForcePrefixAndBlockRangeUntilEndThink(
                tokenizer=tokenizer,
                prefix_text=f"<think>{behind_think}",
                end_think_id=end_think_id,
                value_range=(tokenizer.convert_tokens_to_ids("<SIL>"), len(tokenizer)),
                end_think_bias=0,
            )
            sampling_params = SamplingParams(
                repetition_penalty=1,
                stop="</think>",
                include_stop_str_in_output=True,
                max_tokens=1000,
                detokenize=True,
                skip_special_tokens=False,
                logits_processors=[
                    thinking_proc,
                ],
            )
        else:
            sampling_params = SamplingParams(
                repetition_penalty=1,
                top_p=0.9,
                top_k=150,
                stop="[SEP_2]",
                ignore_eos=True,
                include_stop_str_in_output=True,
                max_tokens=1000,
                detokenize=True,
                skip_special_tokens=False,
                logits_processors=[
                    temperature_logit_processor,
                    prosody_proc,
                    formatForcing_proc,
                ],
            )

        generation_output = model.generate(
            prompts=[prompt],
            sampling_params=sampling_params,
        )

        raw_output_txt = generation_output[0].outputs[0].text

        if ("<|im_end|>") in raw_output_txt:
            stop = True
            raw_output_txt = raw_output_txt.replace("<|im_end|>", "")

        if thinking:
            if not (raw_output_txt.endswith("</think>")):
                raw_output_txt = raw_output_txt.split("[SEP_1]")[0] + "</think>"
            print("Thinking output: ", raw_output_txt)

            thinking_content += raw_output_txt
            model_content.append(raw_output_txt)
            model_content_size += 1
            continue

        model_content.append(raw_output_txt)
        model_content_size += 1

        if "[SEP_1]" not in raw_output_txt:
            words = raw_output_txt.split("<SIL>")[0].strip()
        else:
            words = raw_output_txt.split("[SEP_1]")[0].strip()
        if not re.search(r"([.!?…]|\.{3}|[。！？])\s*$", words):
            words = words.rstrip() + "."

        model_text_content.append(words)
        if mode == "generate":
            idx = raw_output_txt.find("<SIL>")
            output_txt = raw_output_txt[idx:]
            output_nums = parse_prs_token_sequence(output_txt)

            while model_content_size >= 6:
                model_content.popleft()
                model_content_size -= 1

            extracted_numbers = []
            for prs_vec in output_nums:
                if len(prs_vec) == 1:
                    new_prs = [512 for _ in range(5)]
                    new_prs[0] = prs_vec[0]
                else:
                    new_prs = copy(prs_vec)
                extracted_numbers.append(new_prs)

            ps = _text_to_phonemes(words.strip())
            tokens = text_cleaner(ps, "llm")
            tokens.insert(0, 0)
            prsinf = np.array(extracted_numbers)

            is_sil = [1 if id2sym[tk] in _punctuation + _pad else 0 for tk in tokens]
            indices_word = find_consecutive_indices(is_sil)

            tokens = torch.LongTensor(tokens).to(device).unsqueeze(0)
            boundaries = np.array(indices_word)[:, 1:].T

            y_pred = inference(
                tts_model,
                tokens,
                spk_emb,
                sty_emb,
                prsinf,
                boundaries,
                model_params=model_params,
            )

            combined.append(y_pred)

            combined.append(silence)
    if mode == "generate":
        combined = np.concatenate(combined)
        sf.write(output_path, combined, samplerate=24000)
    return " ".join(model_text_content).strip(), thinking_content, model_message


def split_shard(data, num_shard, shard_id):
    shard_size = len(data) // num_shard
    start_idx = shard_size * shard_id
    end_idx = len(data) if shard_id == num_shard - 1 else shard_size * (shard_id + 1)
    return data[start_idx:end_idx]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_path", type=str, default="")
    parser.add_argument("--tokenizer_path", type=str, default="")
    parser.add_argument("--root_dir", type=str, default="")
    parser.add_argument("--output_dir", type=str, default="./results/prosody_qwen")
    parser.add_argument("--mode", type=str, default="understand")
    parser.add_argument("--shard_id", type=int, default=0)
    parser.add_argument("--num_shard", type=int, default=8)
    args = parser.parse_args()
    os.makedirs(args.output_dir, exist_ok=True)

    # Set log
    logging.basicConfig(
        level=logging.INFO,
        format="[%(asctime)s][%(name)s][%(levelname)s] - %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )
    # Construct questions
    data_path = "./data/audio/gold_df.json"
    questions = construct_question(data_path)
    questions = split_shard(questions, args.num_shard, args.shard_id)

    logging.info("Processing shard id: %d", args.shard_id)
    logging.info("Number of samples in this shard: %d", len(questions))
    gen_paths = []
    REPO_ROOT = "./data/tts_output"
    for root, dirs, files in os.walk(REPO_ROOT):
        for f in files:
            if f.lower().endswith(".wav"):
                gen_paths.append(f)

    # inference
    output_dir = args.output_dir
    output_audio_dir = os.path.join(args.output_dir, "audio")
    if not os.path.exists(output_dir):
        os.makedirs(output_dir, exist_ok=True)
    if not os.path.exists(output_audio_dir):
        os.makedirs(output_audio_dir, exist_ok=True)
    evaluator = Evaluator()

    logging.info("<========loading model========>")

    model_params, tts_model, id2sym, text_cleaner = load_tts()
    sdm, tok = load_sdm(model_path=args.model_path, tokenizer_path=args.tokenizer_path)

    logging.info("<========inference starts========>")

    if args.mode == "understand":
        for qa in tqdm(questions):
            input_audio = qa["input_audio"]
            output_path = os.path.join(output_audio_dir, input_audio)
            instruction = (
                'Answer the question from the user. Put your answer in the format "Emphasized word(s): "___" ". '
                "Do not repeat your answer. "
            )
            try:
                response, thinking_content, message = respond(
                    input_audio=qa,
                    output_path=output_path,
                    tts_model=tts_model,
                    id2sym=id2sym,
                    text_cleaner=text_cleaner,
                    model=sdm,
                    model_params=model_params,
                    tokenizer=tok,
                    mode="understand",
                    instruction=instruction,
                    thinking=True,
                    behind_think="Based on the prosody",
                    root_dir=args.root_dir
                )
                qa["raw_response"] = response
                qa["thinking_content"] = thinking_content
                qa["pred"] = extract_emphasized_words(response)
                evaluator.add_case(qa["pred"], qa["answer"])
                logging.info("Response: %s", response)
                logging.info("Pred: %s", qa["pred"])
                logging.info("Ground Truth: %s", qa["answer"])

            except Exception as e:
                logging.error("Error processing item %s: %s", input_audio, e)
                continue
        metrics = evaluator.compute_metrics()
        logging.info("Final Metrics: %s", metrics)
        with jsonlines.open(
            os.path.join(
                output_dir,
                "SpeechCombine_{}.jsonl".format(
                    args.shard_id
                ),
            ),
            mode="w",
        ) as writer:
            for q in questions:
                writer.write(q)
        logging.info(
            "Result save to: %s",
            os.path.join(
                output_dir,
                "SpeechCombine_{}.jsonl".format(
                    args.shard_id
                ),
            ),
        )
    elif args.mode == "generate":
        error = []
        for aud in tqdm(gen_paths):
            output_path = os.path.join(output_audio_dir, os.path.basename(aud))
            try:
                response, thinking_content, message = respond(
                    input_audio=aud,
                    output_path=output_path,
                    tts_model=tts_model,
                    id2sym=id2sym,
                    text_cleaner=text_cleaner,
                    model=sdm,
                    model_params=model_params,
                    tokenizer=tok,
                    mode="generate",
                    root_dir=args.root_dir
                )
                if response.startswith("Error in TTS inference."):
                    error.append(aud)
                    logging.error("TTS inference error for item %s", aud)
                    continue
                logging.info("Generation Response: %s", response)
                logging.info("Generated audio saved to: %s", output_path)
            except Exception as e:
                logging.error("Error processing item %s: %s", aud, e)
        with open(os.path.join(output_dir, "generation_tts_errors.json"), "w") as f:
            json.dump(error, f, indent=4)
        logging.info(
            "Generation errors saved to: %s",
            os.path.join(output_dir, "generation_errors.json"),
        )


if __name__ == "__main__":
    main()
