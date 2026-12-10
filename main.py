import numpy as np

import (
    torch, 
    json, 
    random, 
    subprocess, 
    sys
)

from datasets import load_dataset

from transformers import (
    AutoModelForCausalLM, 
    AutoTokenizer, 
    peft, 
    set_seed, 
)

from peft import (
    get_peft_method,
    PeftModel
)

import deepspeed

from .lora import lora_configurer
from .train import train, tokenize_function
from .utils import json_logger, eval

# -----------------------------------


# As the task proposes, we seed everything with 3
random.seed(3)
np.random.seed(3)
set_seed(3)

MODEL_NAME = "Qwen/Qwen3-0.6B-Base"
MODEL = AutoModelForCausalLM.from_pretrained(
    "Qwen/Qwen3-0.6B-Base", 
    attn_implementation="flash_attention_2",
    dtype=torch.bfloat16, 
    device_map="auto"
)

TOKENIZER = AutoTokenizer.from_pretrained(MODEL_NAME)
TOKENIZER.pad_token_id = TOKENIZER.eos_token_id

MATH_DS = load_dataset("fxmeng/pissa-dataset", data_dir="metamath", split="train[:100000]")
GSM_DS = load_dataset("fxmeng/pissa-dataset", data_dir="metamath", split="test[:100000]")

MATH_DS = MATH_DS.map(
    lambda train_ds: {
        "instruction": (
            "Below is an instruction that describes a task. "
            "Write a response that appropriately completes the request.\n\n"
            f"### Instruction:\n{train_ds['instruction']}\n\n"
            "### Response:\n"
        )
    },
    batched=True
)

MATH_DS = MATH_DS.map(tokenize_function, batched=True)

"""
The AdamW optimizer config uses the committed config json from
the official repository.

The learning rate used is from the Table 7 claim

"https://github.com/yuang-lee/lr-matters-lora/blob/main/run-lora/configs/ds_config_zero3.json"

"""

LR = [2.00e-06, 3.56e-06, 6.32e-06, 1.12e-05, 2.00e-05, 3.56e-05, 
    6.32e-05, 1.12e-04, 2.00e-04, 3.56e-04, 6.32e-04, 1.12e-03, 2.00e-03,
]

def method_run(rate):

    # [LoRA result, DoRA result]
    method_result = None

    for method in ["LoRA", "DoRA"]:

        method_result.append(train(
            model=get_peft_model(MODEL, lora_configurer(method)),
            lr=rate,
            method=method,
            ds=MATH_DS
        ))

    return method_result

def pipeline() -> dict[str, tuple[PeftModel, PeftModel]]:

    # {"2.00e-06": (LoRAModel, DoRAModel)}
    trained_models: dict[str, tuple[PeftModel, PeftModel]] = {}

    for rate in LR:
        
        lr_trained_models = method_run(rate)

        if rate not in trained_models:
            trained_models[rate] = None
        elif rate in trained_models:
            trained_models[rate] = (lr_trained_models[0], lr_trained_models[1])

    return trained_models

if __name__ == "main": 

    trained_models = pipeline()

    # {"2.00e-06": {LoRAModel: (21.48, 0.53), DoRAModel: (36.84, 0.86))}
    eval_accuracy_result: dict[str, dict[str, tuple[float, float]]] = {}

    for lr_correspondence, peft_models in trained_models.items():

        if lr_correspondence in LR:

            LoRAModel, DoRAModel = peft_models

            got_lorapeft = PeftModel.from_pretrained(MODEL, LoRAModel)
            got_dorapeft = PeftModel.from_pretrained(MODEL, DoRAModel)

            if lr_correspondence not in trained_models:
                trained_models[lr_correspondence] = None
            elif lr_correspondence in trained_models:
                trained_models[lr_correspondence] = (
                    eval(got_lorapeft, TOKENIZER, GSM_DS),
                    eval(got_dorapeft, TOKENIZER, GSM_DS)
                )

    print(eval_accuracy_result)