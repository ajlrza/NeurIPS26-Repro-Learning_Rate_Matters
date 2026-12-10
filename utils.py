import orjson, torch

from test_acc import (
    strip_string,
    is_equiv,
    process_math_results,
    is_number,
    extract_answer_number,
)

def compare(results):

    LoraAccuracies: dict[complex, tuple[float, float]] = {
        2.00e-06: (21.48, 0.53),
        3.56e-06: (24.52, 0.44),
        6.32e-06: (31.94, 0.58),
        1.12e-05: (43.07, 1.16),
        2.00e-05: (48.37, 0.19),
        3.56e-05: (48.81, 0.14),
        6.32e-05: (49.27, 0.34),
        1.12e-04: (49.46, 0.56),
        2.00e-04: (49.60, 0.18),
        3.56e-04: (48.95, 0.20),
        6.32e-04: (47.08, 0.22),
        1.12e-03: (40.76, 0.96),
        2.00e-03: (1.27, 0.15),
    }

    DoraAccuracies: dict[complex, tuple[float, float]] = {
        2.00e-06: (36.84, 0.86),
        3.56e-06: (38.19, 1.74),
        6.32e-06: (39.29, 0.36),
        1.12e-05: (44.72, 0.96),
        2.00e-05: (48.09, 0.74),
        3.56e-05: (49.01, 0.44),
        6.32e-05: (49.25, 0.33),
        1.12e-04: (49.45, 0.25),
        2.00e-04: (49.33, 0.45),
        3.56e-04: (49.32, 0.71),
        6.32e-04: (46.92, 0.28),
        1.12e-03: (40.24, 0.62),
        2.00e-03: (10.14, 15.64),
    }


def eval(model, tokenizer, gsm_ds) -> dict[str, tuple[float, float]]:

    model.eval() 

    # --Boilerplate written by ML Intern--

    # Decoder-only batched generation REQUIRES left padding;
    # Qwen's tokenizer defaults to right, which corrupts padded rows.
    tokenizer.padding_side = "left"

    prompts_all   = gsm_ds["instruction"]   
    answers_all   = gsm_ds["output"]        # bare gold answer
    types_all     = gsm_ds["type"]          # "gsm8k" / "math"
    n             = len(prompts_all)

    results = []
    for start in range(0, n, 16):
        prompts = prompts_all[start:start + 16]
        inputs = tokenizer(prompts, return_tensors="pt", padding=True).to(model.device)
        with torch.no_grad():
            out = model.generate(
                **inputs,
                max_new_tokens=1024,   
                do_sample=False,                 
                pad_token_id=tokenizer.pad_token_id,
            )
        # drop the prompt tokens so only the completion is decoded
        texts = tokenizer.batch_decode(
            out[:, inputs["input_ids"].shape[1]:], skip_special_tokens=True
        )

        for prompt, completion, gold, task_type in zip(
            prompts, texts,
            answers_all[start:start + 16],
            types_all[start:start + 16],
        ):
            results.append({
                "type": task_type,
                "query": prompt,
                "output": completion,
                "answer": gold,         
            })

    tokenizer.padding_side = "right"     
   
    with open("results.json", "w", encoding="utf-8") as f:
        for row in results:
            f.write(orjson.dumps(row, ensure_ascii=False) + "\n")