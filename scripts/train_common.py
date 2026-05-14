from __future__ import annotations

import argparse
import inspect
from pathlib import Path
from typing import Any

import torch
import yaml
from peft import LoraConfig
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--model_name_or_path", type=str, required=True)
    parser.add_argument("--sft_adapter_path", type=str, default=None)
    parser.add_argument(
        "--smoke-test",
        action="store_true",
        help="Quick sanity run: keep only 10 train / 4 eval samples, cap to a few "
        "optimizer steps, and write to <output_dir>_smoke instead of <output_dir>.",
    )
    return parser.parse_args()


def load_config(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as f:
        return yaml.safe_load(f)


SMOKE_TRAIN_SAMPLES = 10
SMOKE_EVAL_SAMPLES = 4
SMOKE_MAX_STEPS = 4


def apply_smoke_overrides(config: dict[str, Any]) -> dict[str, Any]:
    """Mutate a loaded config in place so training finishes in a couple minutes."""
    config["output_dir"] = config["output_dir"].rstrip("/") + "_smoke"
    config["num_train_epochs"] = 1
    config["save_steps"] = SMOKE_MAX_STEPS
    config["eval_steps"] = max(1, SMOKE_MAX_STEPS // 2)
    config["logging_steps"] = 1
    config["save_total_limit"] = 1
    config["_max_steps"] = SMOKE_MAX_STEPS
    config["_gradient_accumulation_steps_override"] = 1
    config["gradient_accumulation_steps"] = 1
    return config


def maybe_subset_dataset(dataset, smoke: bool):
    if not smoke:
        return dataset
    train = dataset["train"].select(range(min(SMOKE_TRAIN_SAMPLES, len(dataset["train"]))))
    eval_split = dataset["eval"].select(range(min(SMOKE_EVAL_SAMPLES, len(dataset["eval"]))))
    dataset["train"] = train
    dataset["eval"] = eval_split
    return dataset


# Some TRL versions renamed kwargs (e.g. SFTConfig.max_seq_length -> max_length,
# SFTTrainer.tokenizer -> processing_class). Map old name -> new name; only applied
# when the new name is accepted and the old isn't.
_KWARG_ALIASES = {
    "max_seq_length": "max_length",
    "tokenizer": "processing_class",
}


def adapt_kwargs(cls, kwargs: dict[str, Any]) -> dict[str, Any]:
    """Drop kwargs the constructor doesn't accept; translate known renamed kwargs."""
    accepted = set(inspect.signature(cls.__init__).parameters)
    out: dict[str, Any] = {}
    for key, value in kwargs.items():
        if key in accepted:
            out[key] = value
            continue
        new_key = _KWARG_ALIASES.get(key)
        if new_key and new_key in accepted and new_key not in kwargs:
            out[new_key] = value
    return out


def _target_modules(config: dict[str, Any]):
    raw = config["lora_target_modules"]
    if isinstance(raw, str):
        return raw
    return list(raw)


def make_lora_config(config: dict[str, Any]) -> LoraConfig:
    return LoraConfig(
        r=int(config["lora_r"]),
        lora_alpha=int(config["lora_alpha"]),
        lora_dropout=float(config["lora_dropout"]),
        target_modules=_target_modules(config),
        bias="none",
        task_type="CAUSAL_LM",
    )


def make_quantization_config(config: dict[str, Any]) -> BitsAndBytesConfig | None:
    if not config.get("use_4bit", False):
        return None
    return BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.bfloat16 if config.get("bf16", True) else torch.float16,
        bnb_4bit_use_double_quant=True,
    )


def load_tokenizer(model_name_or_path: str):
    tokenizer = AutoTokenizer.from_pretrained(
        model_name_or_path,
        trust_remote_code=True,
        local_files_only=True,
    )
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"
    return tokenizer


def load_model(model_name_or_path: str, config: dict[str, Any]):
    dtype = torch.bfloat16 if config.get("bf16", True) else torch.float16
    return AutoModelForCausalLM.from_pretrained(
        model_name_or_path,
        trust_remote_code=True,
        local_files_only=True,
        quantization_config=make_quantization_config(config),
        dtype=dtype,
        device_map="auto",
    )
