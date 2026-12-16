import torch
import random
import statistics
import numpy as np

from dataclasses import dataclass
from datasets import load_dataset

from transformers import AutoModelForCausalLM, AutoTokenizer, set_seed

from peft import (
    get_peft_model,
    PeftModel,
)

from train import (
    train_run,
    tokenize_function,
)

from lora import lora_configurer

from utils import (
    eval,
    get_score,
)

# -----------------------------------------------------------------------------------------

random.seed(3)
np.random.seed(3)
set_seed(3)

LR: list[complex] = [2.00e-06, 3.56e-06, 6.32e-06, 1.12e-05, 2.00e-05, 3.56e-05,
        6.32e-05, 1.12e-04, 2.00e-04, 3.56e-04, 6.32e-04, 1.12e-03, 2.00e-03,
    ]

@dataclass
class EvalResult:
    method:             str
    best_lr:            float
    mean:               float
    std:                float

@dataclass
class Accuracies:
    GSM8K:              float
    Math:               float
    Score:              float

@dataclass
class MethodResults:
    seed:               int
    adapter_path:       str

@dataclass
class TrainedModels:
    LoRA:               list[MethodResults]   # trained LoRA per seed
    DoRA:               list[MethodResults]   # trained DoRA per seed

SEEDS = [3, 42, 7]

MODEL_NAME = "Qwen/Qwen3-0.6B-Base"
MODEL = AutoModelForCausalLM.from_pretrained(
    MODEL_NAME,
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

MATH_DS = MATH_DS.map(tokenize_function, batched=True, fn_kwargs={"tokenizer": TOKENIZER})

# -----------------------------------------------------------------------------------------

def method_train_pipeline(model, rate, ds, tokenizer) -> TrainedModels:

    method_result: TrainedModels = TrainedModels(LoRA=[], DoRA=[])

    for method in ["LoRA", "DoRA"]:

        for seed in SEEDS:

            adapter_path = train_run(model, rate, method, ds, tokenizer, seed)
            train_result = MethodResults(seed=seed, adapter_path=adapter_path)

            if method == "LoRA":
                method_result.LoRA.append(train_result)
            elif method == "DoRA":
                method_result.DoRA.append(train_result)

    return method_result


def learning_rate_pipeline() -> dict[complex, TrainedModels]:

    # {rate: TrainedModels}
    trained_models: dict[complex, TrainedModels] = {}

    for rate in LR:
        trained_models[rate] = method_train_pipeline(MODEL, rate, MATH_DS, TOKENIZER)

    return trained_models


if __name__ == "__main__":     

    trained_models: dict[complex, TrainedModels] = learning_rate_pipeline()

    summary: dict[str, dict[float, tuple[float, float]]] = {"LoRA": {}, "DoRA": {}}

    for learning_rate in LR:

        seed_scores: dict[str, list[float]] = {"LoRA": [], "DoRA": []}

        for method in ["LoRA", "DoRA"]:

            config_list: list[MethodResults] = getattr(trained_models[learning_rate], method)

            for config in config_list:

                peft_adapter = PeftModel.from_pretrained(MODEL, config.adapter_path)

                eval_out = eval(
                    peft_adapter,
                    TOKENIZER,
                    GSM_DS,
                    f"./{method}_{learning_rate}_{config.seed}_response.jsonl",
                )

                seed_scores[method].append(get_score(learning_rate, method, GSM_DS, eval_out)["score"])

                del peft_adapter
                torch.cuda.empty_cache()

        lora_scores = seed_scores["LoRA"]
        dora_scores = seed_scores["DoRA"]

        summary["LoRA"][learning_rate] = (
            round(statistics.mean(lora_scores), 2),
            round(statistics.stdev(lora_scores), 2) if len(lora_scores) > 1 else 0.0,
        )

        summary["DoRA"][learning_rate] = (
            round(statistics.mean(dora_scores), 2),
            round(statistics.stdev(dora_scores), 2) if len(dora_scores) > 1 else 0.0,
        )

    results: list[EvalResult] = []

    for method, rate_scores in summary.items():

        best_rate = max(rate_scores, key=lambda rate: rate_scores[rate][0])
        best_mean, best_std = rate_scores[best_rate]

        results.append(EvalResult(
            method=method,
            best_lr=best_rate,
            mean=best_mean,
            std=best_std,
        ))

        print(f"{method}: best LR = {best_rate}, score = {best_mean} ± {best_std}")

    lora_result = [r for r in results if r.method == "LoRA"][0]
    dora_result = [r for r in results if r.method == "DoRA"][0]

    gap = abs(lora_result.mean - dora_result.mean)
    print(f"LoRA vs DoRA peak gap = {gap:.2f} points (claim threshold = 0.43)")
    print("within 0.43 — consistent with the claim" if gap <= 0.43 else "exceeds 0.43 — diverges from the claim")
