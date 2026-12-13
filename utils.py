import orjson
import torch

from typing import Literal
from dataclasses import dataclass

from test_acc import (
    process_math_results,
    extract_answer_number,
)

from main import Accuracies

def get_score(
    lr,
    method: Literal["DoRA", "LoRA"],
    test_gsm_ds,
    results: list[dict[Literal["type", "query", "output", "answer"], any]],
    ) -> Accuracies:

    scores: dict[str, list[bool]] = {"gsm8k": [], "math": []}

    for row in results:

        if row["type"] == "gsm8k":

            predicted = extract_answer_number(row["output"])
            scores["gsm8k"].append(
                predicted is not None and float(predicted) == float(row["answer"])
            )

        elif row["type"] == "math":

            scores["math"].append(process_math_results(row["output"], row["answer"]))

    gsm8k_acc = 100.0 * sum(scores["gsm8k"]) / len(scores["gsm8k"])
    math_acc = 100.0 * sum(scores["math"]) / len(scores["math"])

    return Accuracies(
        GSM8K   = round(gsm8k_acc, 2),
        Math    = round(math_acc, 2),
        Score   = round((gsm8k_acc + math_acc) / 2, 2)
    )


def eval(model, tokenizer, gsm_ds, output_file=None) -> list[dict[Literal["type", "query", "output", "answer"], any]]:

    model.eval()

    # --Boilerplate written by ML Intern--
    # --Boilerplate evaluated by me--

    tokenizer.padding_side = "left"

    prompts_all = gsm_ds["instruction"]
    answers_all = gsm_ds["output"]
    types_all = gsm_ds["type"]
    n = len(prompts_all)

    results: list[dict[Literal["type", "query", "output", "answer"], any]] = []      

    for row in range(0, n, 16):

        prompts = prompts_all[row:row + 16]

        inputs = tokenizer(prompts, return_tensors="pt", padding=True).to(model.device)

        with torch.no_grad():
            out = model.generate(
                **inputs,
                max_new_tokens=1024,
                do_sample=False,
                pad_token_id=tokenizer.pad_token_id,
            )

        texts = tokenizer.batch_decode(
            out[:, inputs["input_ids"].shape[1]:], skip_special_tokens=True
        )

        for prompt, completion, gold, task_type in zip(
            prompts, texts,
            answers_all[row:row + 16],
            types_all[row:row + 16],
            strict=True
        ):
            results.append({
                "type": task_type,
                "query": prompt,
                "output": completion,
                "answer": gold,
            })

    tokenizer.padding_side = "right"

    if output_file is not None:
        with open(output_file, "w", encoding="utf-8") as f:
            for row in results:
                f.write(orjson.dumps(row, ensure_ascii=False).decode("utf-8") + "\n")

    return results
