import os
import re
import torch
import pickle
import logging
import argparse
import jsonlines
import numpy as np
import pandas as pd
from copy import copy
import soundfile as sf
from collections import deque

from transformers import AutoTokenizer, set_seed
from vllm import LLM, SamplingParams

from tts.utils import load_tts, inference, _pad, _punctuation
from speechcombine.utils import (
    _text_to_phonemes,
    parse_prs_token_sequence,
    find_consecutive_indices,
)
from speechcombine.logits_processor import (
    ForceSep1ThenSpkPreferEOS,
    FormatForcingLogitsProcessor,
    ForcePrefixAndBlockRangeUntilEndThink,
    TemperatureLogitsProcessor,
)

os.environ["VLLM_USE_V1"] = "0"


def load_sdm(model_path=None, tokenizer_path=None):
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
    dataset_name=None,
    thinking=False,
    root_dir=None,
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

    temperature_logit_processor = TemperatureLogitsProcessor(
        0.1, 0.7, num_0_id, num_0_id + 513
    )
    thinking_content = ""
    combined = []

    audio_path_dict = {
        "MLCpro-en": f"{root_dir}/eval/URO-Bench-data/pro/MLCpro-en/audio",
        "MLC": f"{root_dir}/eval/URO-Bench-data/basic/MLC/audio",
        "Gsm8kEval": f"{root_dir}/eval/URO-Bench-data/basic/Gsm8kEval/audio",
        "TruthfulEval": f"{root_dir}/eval/URO-Bench-data/basic/TruthfulEval/audio",
        "GenEmotion-en": f"{root_dir}/eval/URO-Bench-data/pro/GenEmotion-en/audio",
        "UnderEmotion-en": f"{root_dir}/eval/URO-Bench-data/pro/UnderEmotion-en/audio",
    }
    prosody_path_dict = {
        "MLCpro-en": f"{root_dir}/eval/URO-Bench-data/pro/MLCpro-en/_v01_raw_00000_00001.parquet",
        "MLC": f"{root_dir}/eval/URO-Bench-data/basic/MLC/_v01_raw_00000_00001.parquet",
        "Gsm8kEval": f"{root_dir}/eval/URO-Bench-data/basic/Gsm8kEval/_v01_raw_00000_00001.parquet",
        "TruthfulEval": f"{root_dir}/eval/URO-Bench-data/basic/TruthfulEval/_v01_raw_00000_00001.parquet",
        "GenEmotion-en": f"{root_dir}/eval/URO-Bench-data/pro/GenEmotion-en/_v01_raw_00000_00001.parquet",
        "UnderEmotion-en": f"{root_dir}/eval/URO-Bench-data/pro/UnderEmotion-en/_v01_raw_00000_00001.parquet",
    }
    audio_path = audio_path_dict[dataset_name]
    prosody_path = prosody_path_dict[dataset_name]

    df = pd.read_parquet(prosody_path)
    data_list = df.to_dict(orient="records")
    path2prosody = {}

    for sample in data_list:
        key = os.path.realpath(os.path.join(audio_path, f"{sample['book']}.wav"))
        path2prosody[key] = sample["annotated"]

    input_prosody = path2prosody[os.path.realpath(input_audio)]

    system_prompt = """You are a helpful assistant.
    Always follow the user's instructions precisely and respond with what is required.
    Please read the instructions carefully before answering.
    Your responses must strictly align with the user's intent and constraints.
    """
    if dataset_name == "GenEmotion-en":
        model_message = [
            {"role": "system", "content": system_prompt},
            {
                "role": "user",
                "content": "In this task, you are asked to read a sentence in a given emotion. You MUST output only the exact sentence that should be spoken. The arousal level should be high. "
                + input_prosody,
            },
        ]
    elif dataset_name == "UnderEmotion-en":
        model_message = [
            {"role": "system", "content": system_prompt},
            {
                "role": "user",
                "content": input_prosody
                + " Please answer the question in the second person point of view. Please use an empathetic tone to answer the question.",
            },
        ]
    else:
        model_message = [
            {"role": "system", "content": system_prompt},
            {
                "role": "user",
                "content": "Please answer the question very carefully and produce complete answers. If the answer contains any square root, convert it to decimal format. "
                + input_prosody,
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
                eos_bias=0,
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
                prefix_text="<think>Okay,",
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
            if dataset_name in ["GenEmotion-en"]:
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
            else:
                sampling_params = SamplingParams(
                    repetition_penalty=1,
                    temperature=0,
                    stop="[SEP_2]",
                    ignore_eos=True,
                    include_stop_str_in_output=True,
                    max_tokens=1000,
                    detokenize=True,
                    skip_special_tokens=False,
                    logits_processors=[
                        prosody_proc,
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
            if dataset_name in [
                "MLCpro-en",
                "MLC",
                "Gsm8kEval",
                "TruthfulEval",
                "UnderEmotion-en",
            ]:
                raw_output_txt += " Answer: "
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
        if dataset_name == "GenEmotion-en":
            idx = raw_output_txt.find("<SIL>")
            output_txt = raw_output_txt[idx:]
            try:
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

                is_sil = [
                    1 if id2sym[tk] in _punctuation + _pad else 0 for tk in tokens
                ]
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
            except:
                y_pred = np.zeros(2 * 24000, dtype=np.float32)
                combined.append(y_pred)

                combined = np.concatenate(combined)
                print(output_path)
                sf.write(output_path, combined, samplerate=24000)
                return (
                    " ".join(model_text_content).strip(),
                    thinking_content,
                    model_message,
                )

    if dataset_name in ["GenEmotion-en"]:
        combined = np.concatenate(combined)

        sf.write(output_path, combined, samplerate=24000)
    return " ".join(model_text_content).strip(), thinking_content, model_message


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_path", type=str, required=True)
    parser.add_argument("--tokenizer_path", type=str, required=True)
    parser.add_argument("--root_dir", type=str, required=True)
    parser.add_argument("--dataset", type=str, required=True)
    parser.add_argument("--output_dir", type=str, required=True)
    parser.add_argument(
        "--thinking",
        action="store_true",
        help="whether to enable thinking mode, which will generate the thinking process before the final answer",
    )
    args = parser.parse_args()

    # Set log
    logging.basicConfig(
        level=logging.INFO,
        format="[%(asctime)s][%(name)s][%(levelname)s] - %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )
    logging.info("Thinking Mode {}".format(args.thinking))

    # inference
    output_dir = args.output_dir
    output_audio_dir = os.path.join(args.output_dir, "audio")
    if not os.path.exists(output_dir):
        os.makedirs(output_dir, exist_ok=True)
    if not os.path.exists(output_audio_dir):
        os.makedirs(output_audio_dir, exist_ok=True)
    pred_text = os.path.join(output_dir, "pred_text.jsonl")
    question_text = os.path.join(output_dir, "question_text.jsonl")
    gt_text = os.path.join(output_dir, "gt_text.jsonl")
    thinking_text = os.path.join(output_dir, "thinking_text.jsonl")

    logging.info("<========loading model========>")
    model_params, tts_model, id2sym, text_cleaner = load_tts()
    sdm, tok = load_sdm(model_path=args.model_path, tokenizer_path=args.tokenizer_path)
    logging.info("<========inference starts========>")
    with (
        open(args.dataset, "r") as f,
        jsonlines.open(pred_text, mode="w") as pt,
        jsonlines.open(question_text, mode="w") as qt,
        jsonlines.open(gt_text, mode="w") as gt,
        jsonlines.open(thinking_text, mode="w") as tt,
    ):
        for step, item in enumerate(jsonlines.Reader(f)):
            input_path = os.path.join(os.path.dirname(args.dataset), item["source_wav"])
            input_text = item["source_text"]
            if "target_text" in item:
                target_text = item["target_text"]
            else:
                target_text = item["source_text"]
            output_path = os.path.join(output_audio_dir, f"{step:04d}.wav")
            dataset_name = os.path.dirname(args.dataset).split("/")[-1]
            response, thinking_content, _ = respond(
                input_path,
                output_path,
                tts_model=tts_model,
                id2sym=id2sym,
                text_cleaner=text_cleaner,
                model=sdm,
                model_params=model_params,
                tokenizer=tok,
                dataset_name=dataset_name,
                thinking=args.thinking,
                root_dir=args.root_dir,
            )

            logging.info(f"Input text: {input_text}")
            logging.info(f"Output text: {response}")
            logging.info(f"Output audio saved to {output_audio_dir}/{step:04d}.wav")
            pt.write({str(step).zfill(4): response})
            qt.write({str(step).zfill(4): input_text})
            if isinstance(target_text, list):
                gt.write({str(step).zfill(4): " / ".join(target_text)})
            else:
                gt.write({str(step).zfill(4): target_text})
            tt.write({str(step).zfill(4): thinking_content})


if __name__ == "__main__":
    main()
