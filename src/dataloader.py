import re
import random
import hashlib
from torch.utils.data import Dataset
from typing import Dict, List, Optional, Sequence, Tuple

from utils import _mask_caption_input_in_labels


class AugTextDataset(Dataset):
    """
    Dataset wrapper that deterministically re-arranges caption sections around the
    text+prosody blocks for every epoch. It supports probabilities for inserting
    the caption before or after a block and re-samples those placements on each
    epoch so the model observes different permutations.
    """

    def __init__(
        self,
        data: Sequence[Dict],
        tokenizer,
        text_field: str = "text",
        caption_before_prob: float = 0.3,
        caption_after_prob: float = 0.3,
        skip_behavior: str = "drop",
        section_delimiter: str = "[SEP_2]",
        prosody_delimiter: str = "[SEP_1]",
        caption_token: str = "<CAP>",
        caption_end_token: str = "</CAP>",
        caption_after_token: str = "<PCAP>",
        caption_after_end_token: str = "</PCAP>",
        max_length: int = 512,
        seed: int = 13,
    ):
        if caption_before_prob < 0 or caption_after_prob < 0:
            raise ValueError("caption probabilities must be non-negative")
        if caption_before_prob + caption_after_prob > 1:
            raise ValueError("caption_before_prob + caption_after_prob must be <= 1")
        if skip_behavior not in {"drop", "keep"}:
            raise ValueError("skip_behavior must be either 'drop' or 'keep'")

        self.data = data
        self.tokenizer = tokenizer
        self.text_field = text_field
        self.caption_before_prob = caption_before_prob
        self.caption_after_prob = caption_after_prob
        self.skip_behavior = skip_behavior
        self.section_delimiter = section_delimiter
        self.prosody_delimiter = prosody_delimiter
        self.caption_token = caption_token
        self.caption_end_token = caption_end_token
        self.caption_after_token = caption_after_token
        self.caption_after_end_token = caption_after_end_token
        self.max_length = max_length
        self.base_seed = seed
        self.epoch = 0
        self.eos_token = "<|im_end|>"
        self.end_think_token = "</think>"
        self._section_cache: Dict[int, List[Tuple[Optional[str], str]]] = {}
        self._caption_regex = re.compile(
            rf"({re.escape(self.caption_token)}.*?{re.escape(self.caption_end_token)})",
            flags=re.DOTALL,
        )
        self.pcap_prefix_list = [
            "Based only on the audio, ",
            "Using only the audio, ",
            "Relying solely on the audio, ",
            "Grounded strictly in the audio, ",
            "Based only on the audio content, ",
            "Based only on what is audible in the audio, ",
            "Based purely on the audio, ",
            "From the audio alone, ",
            "Based on the prosody, ",
            "Based on prosody, ",
            "Based on the audio prosody, ",
            "Based on prosodic cues, ",
            "Based on the prosodic features of the audio, ",
            "Based on the prosodic patterns in the audio, ",
            "Based on the prosody in the recording, ",
        ]

    def set_epoch(self, epoch: int):
        self.epoch = epoch

    def __len__(self) -> int:
        return len(self.data)

    def _rng_for(self, idx: int, section_idx: int) -> random.Random:
        """
        Build a reproducible RNG keyed by (base_seed, epoch, idx, section_idx)
        so that the same sample processed on multiple workers produces identical
        augmentations.
        """
        seed_material = f"{self.base_seed}-{self.epoch}-{idx}-{section_idx}".encode(
            "utf-8"
        )
        digest = hashlib.md5(seed_material).digest()
        # Use first 4 bytes to create a deterministic seed
        seed = int.from_bytes(digest[:4], byteorder="little")
        return random.Random(seed)

    def _split_sections(self, text: str) -> List[Tuple[Optional[str], str]]:
        sections: List[Tuple[Optional[str], str]] = []
        raw_sections = text.split(self.section_delimiter)
        for chunk in raw_sections:
            if not chunk or not chunk.strip():
                continue
            caption: Optional[str] = None
            caption_match = self._caption_regex.match(chunk)
            start_idx = 0
            if caption_match:
                caption = caption_match.group(1)
                start_idx = caption_match.end()
            body = chunk[start_idx:]
            if not body:
                continue
            body_with_delim = f"{body}{self.section_delimiter}"
            sections.append((caption, body_with_delim))
        return sections

    def _sample_mode(self, rng: random.Random) -> str:
        roll = rng.random()
        if roll < self.caption_before_prob:
            return "before"
        if roll < self.caption_before_prob + self.caption_after_prob:
            return "after"
        return "skip"

    def _apply_mode(
        self, body: str, caption: Optional[str], mode: str, rng: random.Random
    ) -> str:
        if not caption:
            return body
        if mode == "before":
            return f"{caption}{body}"
        if mode == "after":
            pcap_prefix = rng.choice(self.pcap_prefix_list)
            after_caption = caption.replace(
                self.caption_token, self.caption_after_token, 1
            ).replace(self.caption_end_token, self.caption_after_end_token, 1)
            pcap_start = after_caption.find(self.caption_after_token)
            if pcap_start != -1:
                insert_pos = pcap_start + len(self.caption_after_token)

                cap_body = after_caption[insert_pos:]

                if cap_body and cap_body[0].isalpha():
                    cap_body = cap_body[0].lower() + cap_body[1:]

                after_caption = after_caption[:insert_pos] + pcap_prefix + cap_body
            return f"{body}{after_caption}"
        # skip case
        if self.skip_behavior == "keep":
            return f"{caption}{body}"
        return body

    def _insert_eos_before_prosody(self, body: str) -> str:
        eos_token = self.eos_token
        if not eos_token or self.prosody_delimiter not in body:
            return body
        if f"{eos_token}{self.prosody_delimiter}" in body:
            return body
        return body.replace(
            self.prosody_delimiter, f"{eos_token}{self.prosody_delimiter}", 1
        )

    def _insert_end_think_before_prosody(self, body: str) -> str:
        end_think_token = self.end_think_token
        if not end_think_token or self.prosody_delimiter not in body:
            return body
        if f"{end_think_token}{self.prosody_delimiter}" in body:
            return body
        text_part, rest = body.split(self.prosody_delimiter, 1)
        if self.eos_token and self.eos_token in text_part:
            return body
        if end_think_token in text_part:
            return body
        return f"{text_part}{end_think_token}{self.prosody_delimiter}{rest}"

    def _augment(self, text: str, idx: int) -> str:
        if idx not in self._section_cache:
            self._section_cache[idx] = self._split_sections(text)

        sections = self._section_cache[idx]

        augmented_parts: List[str] = []
        for section_idx, (caption, body) in enumerate(sections):
            rng = self._rng_for(idx, section_idx)
            if rng.random() > 0.8:
                body = self._insert_eos_before_prosody(body)
            if rng.random() < 0.02:
                body = self._insert_end_think_before_prosody(body)
            mode = self._sample_mode(rng)
            augmented_parts.append(self._apply_mode(body, caption, mode, rng))
        augmented_text = "".join(augmented_parts)
        return augmented_text

    def __getitem__(self, idx: int):
        sample = self.data[idx]
        raw_text = sample[self.text_field]
        augmented_text = self._augment(raw_text, idx)
        tokenized = self.tokenizer(
            augmented_text,
            truncation=True,
            max_length=self.max_length,
            return_tensors=None,
        )
        tokenized["labels"] = tokenized["input_ids"].copy()
        tokenized["labels"] = _mask_caption_input_in_labels(tokenized, self.tokenizer)
        return tokenized
