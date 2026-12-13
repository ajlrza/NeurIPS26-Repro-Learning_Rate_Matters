import torch
from transformers import Trainer, TrainingArguments


def tokenize_function(ds, tokenizer):

    full_text = [
        prompt + gold
        for prompt, gold in zip(ds["instruction"], ds["output"])
    ]

    tokenized = tokenizer(
        full_text,
        padding="max_length",
        truncation=True,
        max_length=512,
    )

    tokenized["labels"] = [list(ids) for ids in tokenized["input_ids"]]

    return tokenized


def train_run(model, lr, method, ds, tokenizer, seed) -> str:

    trainer: Trainer = Trainer(
        model=model,
        args=TrainingArguments(
            output_dir=f"./{method}_{lr}_seed{seed}_training_output",
            num_train_epochs=1,
            per_device_train_batch_size=4,
            gradient_accumulation_steps=16,
            optim="adamw_torch",
            bf16=True,
            lr_scheduler_type="cosine",
            warmup_ratio=0.03,
            weight_decay=0.0,
            save_strategy="no",
            learning_rate=lr,
            seed=seed,
        ),
        train_dataset=ds,
        processing_class=tokenizer,
    )

    trainer.train()
    trainer.save_model(f"./trained_models/Qwen3-0.6B-Base_{lr}_{method}_seed{seed}")

    return f"./trained_models/Qwen3-0.6B-Base_{lr}_{method}_seed{seed}"   
