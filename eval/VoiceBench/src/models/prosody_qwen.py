import re
import os

from .base import VoiceAssistant
from vllm import LLM, SamplingParams
from transformers import AutoTokenizer, set_seed

from collections import deque
from speechcombine.logits_processor import (
    ForceSep1ThenSpkPreferEOS,
    ForcePrefixAndBlockRangeUntilEndThink,
    TemperatureLogitsProcessor
)

os.environ["VLLM_USE_V1"] = "0"

class ProsodyQwenAssistant(VoiceAssistant):
    def __init__(self, model_path, tokenizer_path):

        print("Loading Prosody Qwen Model...")
        tokenizer = AutoTokenizer.from_pretrained(tokenizer_path)
        model = LLM(
            model=model_path, tokenizer=tokenizer_path, gpu_memory_utilization=0.8
        )
        self.model = model
        self.tokenizer = tokenizer

    def generate_audio(
        self,
        prosody_tk,
        thinking=False,
    ):
        set_seed(0)

        max_num_sentence = 20
        spk = "<|num_tk_400|>"
        sep1_id = self.tokenizer.convert_tokens_to_ids("[SEP_1]")
        num_0_id = self.tokenizer.convert_tokens_to_ids("<|num_tk_0|>")
        end_think_id = self.tokenizer.convert_tokens_to_ids("</think>")
        sil_id = self.tokenizer.convert_tokens_to_ids("<SIL>")
        spk_id = self.tokenizer.convert_tokens_to_ids(spk)
        stop = False
        thinking_content = ""

        temperature_logit_processor = TemperatureLogitsProcessor(
            0.1, 0.7, num_0_id, num_0_id + 513
        )

        system_prompt = """You are a helpful assistant.
        Always follow the user's instructions precisely and respond with what is required.
        Please read the instructions carefully before answering.
        Your responses must strictly align with the user's intent and constraints.
        """
        all_inputs = ["Audio Clip: " + prosody_tk]

        instruction = (
            "Please answer the following question. "
            "Please indicate which option (a, b, c, or d) is correct. "
            "Please put your answer in the format The correct answer is: ___ "
        )

        model_message = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": instruction + all_inputs[0]},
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
                    tokenizer=self.tokenizer,
                    sep1_id=sep1_id,
                    spk_id=spk_id,
                    value_range=(sil_id, len(self.tokenizer)),
                    sep1_bias=0,
                    eos_bias=0,
                )
            if j > 1:
                model_message[-1]["content"] = "".join(model_content)
                prompt = self.tokenizer.apply_chat_template(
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
                prompt = self.tokenizer.apply_chat_template(
                    model_message,
                    tokenize=False,
                    add_generation_prompt=False,
                    enable_thinking=False,
                )
                prompt = prompt[: prompt.rfind("<|im_end|>")]
            elif thinking:
                prompt = self.tokenizer.apply_chat_template(
                    model_message,
                    tokenize=False,
                    add_generation_prompt=True,
                    enable_thinking=True,
                )
            else:
                prompt = self.tokenizer.apply_chat_template(
                    model_message,
                    tokenize=False,
                    add_generation_prompt=True,
                    enable_thinking=False,
                )
                prosody_proc = ForceSep1ThenSpkPreferEOS(
                    tokenizer=self.tokenizer,
                    sep1_id=sep1_id,
                    spk_id=spk_id,
                    value_range=(sil_id, len(self.tokenizer)),
                    sep1_bias=0,
                    eos_bias=0,
                )

            if thinking:
                thinking_proc = ForcePrefixAndBlockRangeUntilEndThink(
                    tokenizer=self.tokenizer,
                    prefix_text="<think>Okay,",
                    end_think_id=end_think_id,
                    value_range=(
                        self.tokenizer.convert_tokens_to_ids("<SIL>"),
                        len(self.tokenizer),
                    ),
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
                    ],
                )

            generation_output = self.model.generate(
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
            words = raw_output_txt.split("[SEP_1]")[0].strip()
            if not re.search(r"([.!?…]|\.{3}|[。！？])\s*$", words):
                words = words.rstrip() + "."

            model_text_content.append(words)
        return " ".join(model_text_content).strip().split("<SIL>")[0], thinking_content
