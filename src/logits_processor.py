import torch
from typing import Tuple, List
from .utils import build_pattern


class ForcePrefixAndBlockRangeUntilEndThink:
    def __init__(
        self,
        tokenizer,
        prefix_text: str,
        end_think_id: int,
        value_range: Tuple[int, int],
        end_think_bias: float = 0.0,
    ):
        self.tokenizer = tokenizer

        self.prefix_ids: List[int] = tokenizer.encode(
            prefix_text, add_special_tokens=False
        )

        self.end_think_id = end_think_id

        self.start, self.end = value_range

        self.eos_id = self.tokenizer.convert_tokens_to_ids("<|im_end|>")
        self.bos_id = self.tokenizer.convert_tokens_to_ids("<|im_start|>")
        self.start_think_id = self.tokenizer.convert_tokens_to_ids("<think>")
        self.min_token = 160

        self.end_think_bias = end_think_bias

    def __call__(self, token_ids, logits: torch.Tensor):
        gen_len = len(token_ids)

        if (0 <= gen_len) and (gen_len < len(self.prefix_ids)):
            next_id = self.prefix_ids[gen_len]
            logits[:] = -float("inf")
            logits[next_id] = 0.0
            return logits

        logits[self.start : self.end] = -float("inf")
        logits[self.eos_id] = -float("inf")
        logits[self.bos_id] = -float("inf")
        logits[self.start_think_id] = -float("inf")
        if gen_len < self.min_token:
            logits[self.end_think_id] = -float("inf")

        if self.end_think_bias != 0.0:
            logits[self.end_think_id] += self.end_think_bias

        return logits


class FormatForcingLogitsProcessor:
    def __init__(self, tokenizer, sep1_id, eos_id, value_range, normalizer=None):
        self.tok = tokenizer
        self.sep1_id = sep1_id
        self.eos_id = eos_id
        self.v_start, self.v_end = value_range
        self.pattern, self.anchor = None, None
        self.normalizer = normalizer

    def _build_pattern(self, ids):
        sep1_pos = len(ids) - 1 - ids[::-1].index(self.sep1_id)
        prefix = self.tok.decode(ids[:sep1_pos], skip_special_tokens=True)
        template, pattern = build_pattern(
            tokenizer=self.tok,
            input_sent=prefix,
        )
        self.pattern, self.anchor = pattern, sep1_pos + 1

    def __call__(self, token_ids, logits):
        ids = list(token_ids)
        if len(ids) > 0:
            if ids[-1] == self.eos_id:
                logits[:] = float("-inf")
                logits[self.sep1_id] = 0
        if self.pattern is None and (self.sep1_id in ids):
            self._build_pattern(ids)
        if self.pattern is None:
            return logits

        pos = len(ids) - self.anchor
        if pos < 0 or pos >= len(self.pattern):
            return logits

        want = self.pattern[pos]
        if want is None:
            logits[: self.v_start] = float("-inf")
            logits[self.v_end :] = float("-inf")
        else:
            logits.fill_(float("-inf"))
            logits[want] = 0.0
        return logits


class ForceSep1ThenSpkPreferEOS:
    def __init__(
        self,
        tokenizer,
        sep1_id: int,
        spk_id: int,
        value_range: Tuple[int, int],
        block_pcap: bool = True,
        sep1_bias: float = 0.0,
        eos_bias: float = 0.0,
    ):
        self.tokenizer = tokenizer
        self.sep1_id = int(sep1_id)
        self.spk_id = int(spk_id)
        self.eos_id = self.tokenizer.convert_tokens_to_ids("<|im_end|>")

        self.block_pcap = block_pcap
        self.start, self.end = map(int, value_range)
        self.sep1_bias = float(sep1_bias)
        self.eos_bias = float(eos_bias)
        self.end_think_id = self.tokenizer.convert_tokens_to_ids("</think>")
        self.start_think_id = self.tokenizer.convert_tokens_to_ids("<think>")

        if block_pcap:
            self.p_cap_id = tokenizer.convert_tokens_to_ids("<PCAP>")
            self.back_p_cap_id = tokenizer.convert_tokens_to_ids("</PCAP>")

    def __call__(self, token_ids, logits: torch.Tensor):
        token_ids = list(token_ids)

        logits[self.end_think_id] = -float("inf")
        logits[self.start_think_id] = -float("inf")

        # 1. Block PCAP tokens
        if self.block_pcap:
            if self.p_cap_id is not None and self.p_cap_id >= 0:
                logits[self.p_cap_id] = -float("inf")
            if self.back_p_cap_id is not None and self.back_p_cap_id >= 0:
                logits[self.back_p_cap_id] = -float("inf")
        if len(token_ids) > 0:
            logits[self.eos_id] += self.eos_bias
            logits[self.sep1_id] += self.sep1_bias

            if token_ids[-1] == self.sep1_id:
                self.sep1_bias = 0.0
                logits[:] = -float("inf")
                logits[self.spk_id] = 0
        else:
            logits[self.start : self.end] = -float("inf")

            return logits

        return logits


class TemperatureLogitsProcessor:
    def __init__(
        self,
        temperature: float,
        temperature_val: float,
        val_start_id: int,
        val_end_id: int,
    ):
        self.temperature = temperature
        self.temperature_val = temperature_val
        self.val_start_id = val_start_id
        self.val_end_id = val_end_id

    def __call__(
        self, token_ids: tuple, logits: torch.FloatTensor
    ) -> torch.FloatTensor:
        scores_processed = logits / self.temperature
        if self.temperature_val != self.temperature:
            scores_val = (
                logits[self.val_start_id : self.val_end_id] / self.temperature_val
            )
            scores_val = (
                scores_val
                + scores_processed[self.val_start_id : self.val_end_id].logsumexp(
                    dim=-1, keepdim=True
                )
                - scores_val.logsumexp(dim=-1, keepdim=True)
            )
            scores_processed[self.val_start_id : self.val_end_id] = scores_val
        return scores_processed
