from __future__ import annotations

from datasets import load_dataset
from trl import SFTConfig, SFTTrainer

from train_common import (
    adapt_kwargs,
    apply_smoke_overrides,
    load_config,
    load_model,
    load_tokenizer,
    make_lora_config,
    maybe_subset_dataset,
    parse_args,
)


def format_messages(example, tokenizer):
    text = tokenizer.apply_chat_template(
        example["messages"],
        tokenize=False,
        add_generation_prompt=False,
    )
    return {"text": text}


def main() -> None:
    args = parse_args()
    config = load_config(args.config)
    if args.smoke_test:
        config = apply_smoke_overrides(config)

    tokenizer = load_tokenizer(args.model_name_or_path)
    model = load_model(args.model_name_or_path, config)

    data_files = {
        "train": config["dataset_path"],
        "eval": config["eval_dataset_path"],
    }
    dataset = load_dataset("json", data_files=data_files)
    dataset = maybe_subset_dataset(dataset, args.smoke_test)
    dataset = dataset.map(
        lambda row: format_messages(row, tokenizer),
        remove_columns=["messages"],
    )

    sft_kwargs = dict(
        output_dir=config["output_dir"],
        num_train_epochs=config["num_train_epochs"],
        per_device_train_batch_size=config["per_device_train_batch_size"],
        per_device_eval_batch_size=config["per_device_eval_batch_size"],
        gradient_accumulation_steps=config["gradient_accumulation_steps"],
        learning_rate=config["learning_rate"],
        warmup_ratio=config["warmup_ratio"],
        logging_steps=config["logging_steps"],
        save_steps=config["save_steps"],
        eval_steps=config["eval_steps"],
        save_total_limit=config["save_total_limit"],
        eval_strategy="steps",
        save_strategy="steps",
        bf16=config.get("bf16", True),
        gradient_checkpointing=config.get("gradient_checkpointing", True),
        report_to="none",
        remove_unused_columns=True,
        max_seq_length=config["max_seq_length"],
        dataset_text_field="text",
        packing=False,
    )
    if args.smoke_test:
        sft_kwargs["max_steps"] = config["_max_steps"]

    training_args = SFTConfig(**adapt_kwargs(SFTConfig, sft_kwargs))

    trainer_kwargs = dict(
        model=model,
        tokenizer=tokenizer,
        args=training_args,
        train_dataset=dataset["train"],
        eval_dataset=dataset["eval"],
        peft_config=make_lora_config(config),
    )
    trainer = SFTTrainer(**adapt_kwargs(SFTTrainer, trainer_kwargs))
    trainer.train()
    trainer.save_model(config["output_dir"])
    tokenizer.save_pretrained(config["output_dir"])


if __name__ == "__main__":
    main()
