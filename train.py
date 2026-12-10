import torch
from transformers import Trainer, TrainingArguments

def tokenize_function(ds, tokenizer):
    return tokenizer(
        ds["instruction"],
        padding="max_length",
        truncation=True,
        max_length=512,
    )

def train(model, lr, method, ds, tokenizer) -> str:
    
    optimizer: torch.optim.AdamW = torch.optim.AdamW(
        model.parameters(),
    )

    trainer: Trainer = Trainer(
        model=model,
        args=TrainingArguments(   
            output_dir=f"./{method}_{lr}_training_output",
            num_train_epochs=1,
            # Table 7 lists 64 batch size per LoRA Method
            per_device_train_batch_size=4,
            gradient_accumulation_steps=16,
            optim="adamw_torch",   
            bf16=True,
            lr_scheduler_type="cosine",
            warmup_ratio=0.03, 
            weight_decay=0.0, 
            save_strategy="no",
            learning_rate=lr
        ),
        train_dataset=ds,
        processing_class=tokenizer,
    )

    train_result = trainer.train()
    trainer.save_model(f"./trained_models/Qwen3-0.6B-Base_{lr}_{method}")

    return f"./trained_models/Qwen3-0.6B-Base_{lr}_{method}"     