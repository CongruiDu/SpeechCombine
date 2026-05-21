import torch
import json
import argparse
import os.path as osp

from loguru import logger
from peft import PeftModel
from transformers import AutoTokenizer

from model_qwen import Qwen3ForCausalLM_val as ModelForCausalLM


def get_lm_head_weight(m):
    return m.lm_head.weight if hasattr(m, "lm_head") and m.lm_head is not None else None


def maybe_resize_to_tokenizer(model, tokenizer):
    model.resize_token_embeddings(len(tokenizer))


def apply_delta_embeddings(
    base_model,
    ft_merged_model,
    instruct_model,
    base_tok,
    ft_tok,
    scaling,
    instruct_original_model,
    device="cuda",
):
    vocab_ft = ft_tok.get_vocab()  # token -> ft_id (final id space)
    vocab_base = base_tok.get_vocab()  # token -> base_id

    tied = bool(getattr(instruct_model.config, "tie_word_embeddings", False))
    # --- prepare weights ---
    with torch.no_grad():
        # embeddings
        W_base_emb = base_model.get_input_embeddings().weight.to(device)
        W_ft_emb = ft_merged_model.get_input_embeddings().weight.to(device)
        W_inst_emb = instruct_model.get_input_embeddings().weight.to(device)
        W_original_inst_emb = instruct_original_model.get_input_embeddings().weight.to(
            device
        )

        W_base_lm = get_lm_head_weight(base_model)
        W_ft_lm = get_lm_head_weight(ft_merged_model)
        W_inst_lm = get_lm_head_weight(instruct_model)
        W_original_inst_lm = get_lm_head_weight(instruct_original_model)

        if not tied:
            if W_inst_lm is None or W_ft_lm is None or W_base_lm is None:
                raise ValueError("tie_word_embeddings=False missing lm_head.weight")
            W_base_lm = W_base_lm.to(device)
            W_ft_lm = W_ft_lm.to(device)
            W_inst_lm = W_inst_lm.to(device)

        # --- main loop ---
        for tok_str, ft_id in vocab_ft.items():
            inst_id = ft_id

            # ft vectors
            ft_emb_vec = W_ft_emb[ft_id]

            if tok_str in vocab_base:
                W_inst_emb[inst_id].copy_(W_original_inst_emb[inst_id])
                W_inst_lm[inst_id].copy_(W_original_inst_lm[inst_id])
                base_id = vocab_base[tok_str]

                base_emb_vec = W_base_emb[base_id]
                delta_emb = ft_emb_vec - base_emb_vec
                delta_emb = scaling * delta_emb
                W_inst_emb[inst_id].add_(delta_emb)

                if not tied:
                    ft_lm_vec = W_ft_lm[ft_id]
                    base_lm_vec = W_base_lm[base_id]
                    delta_lm = ft_lm_vec - base_lm_vec
                    delta_lm = scaling * delta_lm
                    W_inst_lm[inst_id].add_(delta_lm)
            else:
                W_inst_emb[inst_id].copy_(ft_emb_vec)
                if not tied:
                    W_inst_lm[inst_id].copy_(W_ft_lm[ft_id])
    if scaling == 0.0:  # sanity check
        original_inst_embd = instruct_original_model.get_input_embeddings().weight.to(
            device
        )
        W_inst_emb = instruct_model.get_input_embeddings().weight.to(device)
        A = original_inst_embd[:10000]
        B = W_inst_emb[:10000]
        assert torch.allclose(A, B)

    return instruct_model


def build_instruct_with_base_lora_and_embed_fix(
    ModelForCausalLM,
    base_id,
    instruct_id,
    lora_path,
    tok_path,
    scaling,
    op_type,
    dtype=torch.float16,
    device="cuda",
):
    # tokenizer
    ft_tok = AutoTokenizer.from_pretrained(tok_path)
    base_tok = AutoTokenizer.from_pretrained(base_id)
    base = ModelForCausalLM.from_pretrained(
        base_id, torch_dtype=dtype, device_map={"": device}
    )
    base.resize_token_embeddings(len(ft_tok))
    ft_adapter = PeftModel.from_pretrained(base, lora_path)
    ft_adapter.set_adapter("default")
    ft_merged = ft_adapter.merge_and_unload()

    base_clean = ModelForCausalLM.from_pretrained(
        base_id, torch_dtype=dtype, device_map={"": device}
    )

    instruct = ModelForCausalLM.from_pretrained(
        instruct_id, torch_dtype=dtype, device_map={"": device}
    )
    maybe_resize_to_tokenizer(instruct, ft_tok)

    instruct_lora = PeftModel.from_pretrained(instruct, lora_path)
    instruct_lora.set_adapter("default")

    instruct_clean = ModelForCausalLM.from_pretrained(
        instruct_id, torch_dtype=dtype, device_map={"": device}
    )

    for name, m in instruct_lora.named_modules():
        if hasattr(m, "scaling") and hasattr(m, "lora_A") and hasattr(m, "lora_B"):
            for k in m.scaling:
                m.scaling[k] *= scaling

    instruct_plus_lora = instruct_lora.merge_and_unload()

    if op_type == "i+delta":
        insruct_new = apply_delta_embeddings(
            base_model=base_clean,
            ft_merged_model=ft_merged,
            instruct_model=instruct_plus_lora,
            base_tok=base_tok,
            ft_tok=ft_tok,
            scaling=scaling,
            device=device,
            instruct_original_model=instruct_clean,
        )

    return insruct_new


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--scaling", type=float, default=1.0)
    parser.add_argument("--lora_path", type=str, default="")
    parser.add_argument("--tok_path", type=str, default="")
    parser.add_argument("--base_id", type=str, default="Qwen/Qwen3-8B-Base")
    parser.add_argument("--instruct_id", type=str, default="Qwen/Qwen3-8B")
    args = parser.parse_args()
    base_id = args.base_id
    instruct_id = args.instruct_id
    op_type = "i+delta"
    lora_path = args.lora_path
    tok_path = args.tok_path
    scaling = args.scaling
    logger.info("Applying scaling {}", scaling)
    model_new = build_instruct_with_base_lora_and_embed_fix(
        ModelForCausalLM=ModelForCausalLM,
        base_id=base_id,
        instruct_id=instruct_id,
        lora_path=lora_path,
        tok_path=tok_path,
        scaling=scaling,
        op_type=op_type,
        dtype=torch.float16,
        device="cuda",
    )
    save_dir = f"{lora_path}/{op_type}/lora_scale_{scaling}"
    model_new.save_pretrained(save_dir)

    # change config
    with open(osp.join(save_dir, "config.json"), "r") as ff:
        model_config = json.load(ff)
    model_config["architectures"] = [
        model_config["architectures"][0].replace("_val", "")
    ]
    with open(osp.join(save_dir, "config.json"), "w") as ff:
        json.dump(model_config, ff, indent=2)

    logger.info("Model save to {}", save_dir)


if __name__ == "__main__":
    main()
