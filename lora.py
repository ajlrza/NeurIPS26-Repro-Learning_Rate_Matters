from peft import (
    LoraConfig, 
    get_peft_model, 
    PeftModel
)


def lora_configurer(method, init=True):

    if method == "DoRA":

        return LoraConfig(
            task_type="CAUSAL_LM",
            target_modules=["q_proj", "k_proj", "v_proj", "o_proj",
                "gate_proj", "up_proj", "down_proj"],
            r=128,
            lora_alpha=128,
            use_dora=True,
            lora_dropout=0.0,
            bias="None",
            init_lora_weights=True 
        )

    return LoraConfig(
        task_type="CAUSAL_LM",
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj",
            "gate_proj", "up_proj", "down_proj"],
        r=128,
        lora_alpha=128,
        lora_dropout=0.0,
        bias="None",
        init_lora_weights=True 
    )