import os
import time
import fire
import torch
import wandb
import inspect
import numpy as np

from typing import List
from datasets import load_dataset
from dataloader import AugTextDataset
from peft import LoraConfig, get_peft_model
from peft.utils import save_and_load
from safetensors import torch as safetensors_torch
from datasets.utils.logging import disable_progress_bar
from transformers import (
    AutoTokenizer,
    AutoConfig,
    TrainingArguments,
    DataCollatorForSeq2Seq,
    TrainerCallback,
)

from trainer_3l import TrainerCustom as Trainer
from utils import _mask_caption_input_in_labels
from model_qwen import Qwen3ForCausalLM_val as ModelForCausalLM

os.environ["TOKENIZERS_PARALLELISM"] = "false"
rng = np.random.default_rng(1)


def print_arguments():
    frame = inspect.currentframe().f_back
    func_name = frame.f_code.co_name
    arg_info = inspect.getargvalues(frame)

    print(f"Arguments for {func_name}:")
    for name in arg_info.args:
        value = arg_info.locals[name]
        print(f"{name}: {value}")
    if arg_info.varargs:
        for i, value in enumerate(arg_info.locals[arg_info.varargs]):
            print(f"{arg_info.varargs}[{i}]: {value}")
    if arg_info.keywords:
        for name, value in arg_info.locals[arg_info.keywords].items():
            print(f"{name}: {value}")


class TimeLoggingCallback(TrainerCallback):
    def __init__(self):
        self.epoch_start_time = None

    def on_epoch_begin(self, args, state, control, **kwargs):
        self.epoch_start_time = time.time()

    def on_epoch_end(self, args, state, control, **kwargs):
        epoch_time = (time.time() - self.epoch_start_time) / 60
        if state.is_world_process_zero:
            print(
                f"TimeLoggingCallback: Epoch {int(state.epoch)} took {epoch_time:.3f} minutes"
            )


class DelayedCheckpointCallback(TrainerCallback):
    def __init__(self, delay_steps):
        self.delay_steps = delay_steps

    def on_step_end(self, args, state, control, **kwargs):
        if state.global_step < self.delay_steps:
            control.should_save = False


class SaveWandbRunIdCallback(TrainerCallback):
    """Save wandb run id to output_dir for auto-resume functionality."""

    def __init__(self, output_dir):
        self.output_dir = output_dir
        self.saved = False

    def on_train_begin(self, args, state, control, **kwargs):
        if self.saved:
            return
        if state.is_world_process_zero and wandb.run is not None:
            run_id_file = os.path.join(self.output_dir, "wandb_run_id.txt")
            with open(run_id_file, "w") as f:
                f.write(wandb.run.id)
            print(f"Saved wandb run id '{wandb.run.id}' to {run_id_file}")
            self.saved = True


class GenerateTokenizePrompt:
    def __init__(self, tokenizer, n_prs_bins, train_on_inputs):
        self.tokenizer = tokenizer
        self.len_tokenizer = len(tokenizer)
        self.n_prs_bins = n_prs_bins
        self.colon_token_id = tokenizer.convert_tokens_to_ids(":")
        self.train_on_inputs = train_on_inputs

    def tokenize(self, prompt):
        # there's probably a way to do this with the tokenizer settings
        # but again, gotta move fast
        result = self.tokenizer(
            prompt,
            truncation=False,
            padding=False,
            return_tensors=None,
            add_special_tokens=False,
        )
        result["labels"] = result["input_ids"].copy()

        return result

    def process_prompt(self, data_point):
        if "Instruct" in self.tokenizer.name_or_path:
            model_content = data_point["instruction"] + " " + data_point["input_cur"]
            model_message = {"role": "assistant", "content": model_content}
            curr_messages = [model_message]
            full_prompt = self.tokenizer.apply_chat_template(
                curr_messages, tokenize=False
            )
        else:
            full_prompt = data_point["input_cur"] + self.tokenizer.eos_token

        tokenized_full_prompt = self.tokenize(full_prompt)
        tokenized_full_prompt["num_tokens"] = len(tokenized_full_prompt["input_ids"])

        if "Instruct" in self.tokenizer.name_or_path:
            labels = np.array(tokenized_full_prompt["labels"])
            response_token_ids_end_idx = None
            spk_bins_idx = np.where(labels >= self.len_tokenizer - self.n_prs_bins)[0]
            assert labels[spk_bins_idx[0] + 1] == self.colon_token_id
            response_token_ids_end_idx = spk_bins_idx[0] + 1
            assert response_token_ids_end_idx is not None
            labels[: response_token_ids_end_idx + 1] = -100
            tokenized_full_prompt["labels"] = labels.tolist()

        tokenized_full_prompt["labels"] = _mask_caption_input_in_labels(
            tokenized_full_prompt, self.tokenizer
        )
        return tokenized_full_prompt


class Seq2SeqCollatorIgnoreNumTokens(DataCollatorForSeq2Seq):
    """
    Hugging Face's Trainer will forward every key produced by the dataset to the
    model. Our datasets include a bookkeeping field `num_tokens`, which models
    don't expect, so we drop it during collation before creating padded batches.
    """

    def __call__(self, features, return_tensors=None):
        for feature in features:
            feature.pop("num_tokens", None)
        return super().__call__(features, return_tensors=return_tensors)


def train(
    # model/data params
    base_model: str = "./",
    data_path: str = "./",
    data_val_path: str = "./",
    output_dir: str = "./",
    # training hyperparams
    warmup_ratio: float = 0.1,
    logging_steps: int = 100,
    batch_size: int = 128,
    micro_batch_size: int = 4,
    weight_decay: float = 0.01,
    num_epochs: int = 3,
    learning_rate: float = 3e-4,
    cutoff_len: int = 4000,
    val_set_size: int = 2000,
    num_proc: int = 128,
    # lora hyperparams
    lora_r: int = 8,
    lora_alpha: int = 16,
    lora_dropout: float = 0.05,
    lora_target_modules: List[str] = [
        "q_proj",
        "k_proj",
        "v_proj",
        "o_proj",
        "gate_proj",
        "up_proj",
        "down_proj",
    ],
    # llm hyperparams
    train_on_inputs: bool = False,  # if False, masks out inputs in loss
    add_eos_token: bool = False,
    group_by_length: bool = True,
    caption_before_prob: float = 0.3,
    caption_after_prob: float = 0.3,
    # wandb params
    wandb_project: str = "",
    wandb_run_name: str = "",
    wandb_watch: str = "false",  # options: false | gradients | all
    wandb_log_model: str = "false",  # options: false | true
    wandb_last_run_id: str = None,
    resume_from_checkpoint: str = None,  # either training checkpoint or final adapter
    eval_steps: int = 100,
    save_steps: int = 100,
    save_start_steps: int = 100,
    save_total_limit: int = 50,
    disable_tqdm: bool = False,
    # tokenizer params
    n_prs_bins=513,
    attn_implementation: str = "eager",
    gradient_checkpointing: bool = False,
):
    if int(os.environ.get("RANK", 0)) == 0:
        print_arguments()
    assert base_model, "Please specify a --base_model"

    training_seed = 1638

    device_map = {"": int(os.environ.get("LOCAL_RANK") or 0)}
    world_size = int(os.environ.get("WORLD_SIZE"))
    gradient_accumulation_steps = batch_size // (micro_batch_size * world_size)
    ddp = world_size != 1

    # Check if parameter passed or if set within environ
    use_wandb = len(wandb_project) > 0 or (
        "WANDB_PROJECT" in os.environ and len(os.environ["WANDB_PROJECT"]) > 0
    )

    # Only overwrite environ if wandb param passed
    if len(wandb_project) > 0:
        os.environ["WANDB_PROJECT"] = wandb_project
    if len(wandb_watch) > 0:
        os.environ["WANDB_WATCH"] = wandb_watch
    if len(wandb_log_model) > 0:
        os.environ["WANDB_LOG_MODEL"] = wandb_log_model

    wandb_run_id_file = os.path.join(output_dir, "wandb_run_id.txt")

    if resume_from_checkpoint is not None and wandb_last_run_id is not None:
        # Explicit wandb_last_run_id provided
        if int(os.environ["RANK"]) == 0:
            wandb_run = wandb.init(
                project=os.environ["WANDB_PROJECT"],
                id=wandb_last_run_id,
                resume="must",
            )
    elif resume_from_checkpoint is not None and os.path.exists(wandb_run_id_file):
        # Auto-resume wandb from saved run id file
        if int(os.environ["RANK"]) == 0:
            with open(wandb_run_id_file, "r") as f:
                saved_wandb_run_id = f.read().strip()
            if saved_wandb_run_id:
                print(f"Auto-resuming wandb run: {saved_wandb_run_id}")
                wandb_run = wandb.init(
                    project=os.environ["WANDB_PROJECT"],
                    id=saved_wandb_run_id,
                    resume="must",
                )

    tokenizer = AutoTokenizer.from_pretrained(base_model)
    tokenizer.padding_side = "left"  # Allow batched inference
    tokenizer.init_kwargs["padding_side"] = tokenizer.padding_side
    tokenizer.add_special_tokens({"pad_token": "[PAD]"})
    tokenizer.add_special_tokens(
        {
            "additional_special_tokens": [
                "<SIL>",
                "[SEP_1]",
                "[SEP_2]",
                "<CAP>",
                "</CAP>",
                "<PCAP>",
                "</PCAP>",
            ]
        },
        replace_additional_special_tokens=False,
    )
    # add prosody tokens
    num_tks = [f"<|num_tk_{i}|>" for i in range(n_prs_bins)]
    tokenizer.add_special_tokens(
        {"additional_special_tokens": num_tks}, replace_additional_special_tokens=False
    )

    tokenizer.save_pretrained(os.path.join(output_dir, "tokenizer"))

    generate_and_tokenize_prompt = GenerateTokenizePrompt(
        tokenizer, n_prs_bins, train_on_inputs
    )

    if data_path.endswith(".json") or data_path.endswith(".jsonl"):
        data = load_dataset("json", data_files=data_path)

    if disable_tqdm:
        disable_progress_bar()
    if val_set_size > 0:
        train_val = data["train"].train_test_split(
            test_size=val_set_size, shuffle=True, seed=training_seed
        )
        train_data = train_val["train"].map(
            generate_and_tokenize_prompt.process_prompt,
            load_from_cache_file=True,
            num_proc=num_proc,
        )

        ##########################
        val_data = train_val["test"].map(
            generate_and_tokenize_prompt.process_prompt,
            load_from_cache_file=True,
            num_proc=num_proc,
        )
        all_ntokens_val = [len_data for len_data in val_data["num_tokens"]]
        if int(os.environ.get("RANK", 0)) == 0:
            print("Max number of valid tokens: ", max(all_ntokens_val))
    else:
        train_data = data["train"].map(
            generate_and_tokenize_prompt.process_prompt,
            load_from_cache_file=True,
            num_proc=num_proc,
        )

        if data_val_path.endswith(".json") or data_val_path.endswith(".jsonl"):
            data_val = load_dataset("json", data_files=data_val_path)
            val_data = data_val["train"].map(
                generate_and_tokenize_prompt.process_prompt,
                load_from_cache_file=True,
                num_proc=num_proc,
            )
            all_ntokens_val = [len_data for len_data in val_data["num_tokens"]]
            assert max(all_ntokens_val) < cutoff_len
            if int(os.environ.get("RANK", 0)) == 0:
                print("Max number of valid tokens: ", max(all_ntokens_val))

    all_ntokens = [len_data for len_data in train_data["num_tokens"]]

    if int(os.environ.get("RANK", 0)) == 0:
        print("Max number of train tokens: ", max(all_ntokens))
    if max(all_ntokens) > cutoff_len:
        pct = np.sum(np.array(all_ntokens) > cutoff_len) / len(all_ntokens) * 100
        print(f"{pct:.4f}% overlength train tokens")
        train_data = train_data.filter(
            lambda x: x["num_tokens"] < cutoff_len,
            load_from_cache_file=True,
            num_proc=num_proc,
        )
    if max(all_ntokens_val) > cutoff_len:
        pct = (
            np.sum(np.array(all_ntokens_val) > cutoff_len) / len(all_ntokens_val) * 100
        )
        print(f"{pct:.4f}% overlength valid tokens")
        val_data = val_data.filter(
            lambda x: x["num_tokens"] < cutoff_len,
            load_from_cache_file=True,
            num_proc=num_proc,
        )


    len_tokenizer = len(tokenizer)
    qwen_config = AutoConfig.from_pretrained(base_model)
    qwen_config.num_start_id = len_tokenizer - n_prs_bins
    qwen_config.sil_token_id = tokenizer.convert_tokens_to_ids("<SIL>")
    qwen_config.sep1_token_id = tokenizer.convert_tokens_to_ids("[SEP_1]")
    qwen_config.sep2_token_id = tokenizer.convert_tokens_to_ids("[SEP_2]")
    qwen_config.invalid_num_id = tokenizer.convert_tokens_to_ids(
        f"<|num_tk_{n_prs_bins - 1}|>"
    )
    qwen_config.lambda_num = 1

    qwen_config.save_pretrained(output_dir)
    model = ModelForCausalLM.from_pretrained(
        base_model,
        config=qwen_config,
        load_in_8bit=False,
        torch_dtype=torch.bfloat16,
        device_map=device_map,
        attn_implementation=attn_implementation,
    )

    model.resize_token_embeddings(len_tokenizer)

    config = LoraConfig(
        r=lora_r,
        lora_alpha=lora_alpha,
        target_modules=lora_target_modules,
        modules_to_save=["embed_tokens", "lm_head"],
        lora_dropout=lora_dropout,
        bias="none",
        task_type="CAUSAL_LM",
        use_rslora=True,
    )
    model = get_peft_model(model, config)

    if resume_from_checkpoint and ddp:
        # Patch safe_load_file to load to CPU first, avoiding GPU conflicts
        original_safe_load_file = safetensors_torch.load_file

        def safe_load_file_to_cpu(filename, device="cpu"):
            """Always load safetensors to CPU first in multi-GPU setting"""
            # Force load to CPU to avoid CUDA conflicts
            return original_safe_load_file(filename, device="cpu")

        # Apply the patch
        safetensors_torch.load_file = safe_load_file_to_cpu
        save_and_load.safe_load_file = safe_load_file_to_cpu

        if int(os.environ.get("RANK", 0)) == 0:
            print("Applied safetensors CPU loading patch for multi-GPU compatibility")

    if int(os.environ.get("RANK", 0)) == 0:
        model.print_trainable_parameters()  # Be more transparent about the % of trainable params.

    if not ddp and torch.cuda.device_count() > 1:
        # keeps Trainer from trying its own DataParallelism when more than 1 gpu is available
        model.is_parallelizable = True
        model.model_parallel = True

    augmented_train_dataset = AugTextDataset(
        data=train_data,
        tokenizer=tokenizer,
        text_field="input_cur",
        caption_before_prob=0.3,
        caption_after_prob=0.3,
        max_length=cutoff_len,
        seed=1638,
    )

    augmented_val_dataset = AugTextDataset(
        data=val_data,
        tokenizer=tokenizer,
        text_field="input_cur",
        caption_before_prob=0.3,
        caption_after_prob=0.3,
        max_length=cutoff_len,
        seed=1638,
    )

    trainer = Trainer(
        model=model,
        train_dataset=augmented_train_dataset,
        eval_dataset=augmented_val_dataset,
        args=TrainingArguments(
            per_device_train_batch_size=micro_batch_size,
            per_device_eval_batch_size=micro_batch_size,
            gradient_accumulation_steps=gradient_accumulation_steps,
            num_train_epochs=num_epochs,
            bf16=True,
            logging_steps=logging_steps,
            lr_scheduler_type="cosine",
            optim="adamw_torch",
            learning_rate=learning_rate,
            warmup_ratio=warmup_ratio,
            eval_strategy="steps",
            save_strategy="steps",
            eval_steps=eval_steps,
            save_steps=save_steps,
            weight_decay=weight_decay,
            dataloader_num_workers=8,
            output_dir=output_dir,
            save_total_limit=save_total_limit,
            load_best_model_at_end=False,
            ddp_find_unused_parameters=False,
            group_by_length=group_by_length,
            report_to="wandb" if use_wandb else "none",
            run_name=wandb_run_name if use_wandb else None,
            remove_unused_columns=True,
            disable_tqdm=disable_tqdm,
            log_on_each_node=False,
            length_column_name="num_tokens",
            seed=training_seed,
            gradient_checkpointing=gradient_checkpointing,
            gradient_checkpointing_kwargs={"use_reentrant": False},
        ),
        data_collator=Seq2SeqCollatorIgnoreNumTokens(
            tokenizer, pad_to_multiple_of=8, return_tensors="pt", padding=True
        ),
        callbacks=[
            cb
            for cb in [
                TimeLoggingCallback(),
                DelayedCheckpointCallback(save_start_steps),
                SaveWandbRunIdCallback(output_dir) if use_wandb else None,
            ]
            if cb is not None
        ],
    )
    model.config.use_cache = False

    trainer.train(resume_from_checkpoint=resume_from_checkpoint)

    model.save_pretrained(output_dir)


if __name__ == "__main__":
    fire.Fire(train)
