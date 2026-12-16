# LOGS

## December 9, 2026 -

Scaffolded the project with assistance from ML-intern. I mainly used it
to extract what I needed to build the project structure; offloading the 
menial tasks on to it so I can allocate my time better to the codebase.
There were things I wasn't familiar with regarding the paper I chose, but 
ML intern clarified for me; whether it matters or not for the task I claimed.
The codebase is mostly written by me, evaluated by ML intern and Gemini both from
paper's content and any runtime errors. I am still unfamiliar with HuggingFace ecosystem and it's overall API so I also 
had Gemini and ML intern explain to me snippets and documentations that I need to reproduce the claim.

## December 10, 2026 -

Continuing my scaffolding yesterday, I forgot to mention I had ML intern create a reproducibility checklist for me
so I could track how far am I in completing it, it helps me to clear my mind and focus on important things.
So far, I just have to implement a bit of HuggingFace library into the codebase and wire things
together so I could do a smoke run

1:38 PM - Too much inferencing on ML intern would eventually drain my credits, so I'm gonna just use it for menial tasks.

3:40 PM - 

took a short break, now I'm back and decided to reduce the scope for reason being: 1. I want the project to be owned by me, and the codebase explainable 
instead of relying purely on ML intern. Sounds counterintuitive for the hackathon purpose but it's all purely for building muscle in scientific workflows, building a
mental model and debug if any agent messes up. And also for write-up purposes, I want to know what is going on in the codebase. I've also began scaffolding the evaluation 
pipeline. The evaluation pipeline would consist of importing the same scorer that the authors used from their file, so I'm adding that file in the huggingface space.
The scorer is central to the claim, so it is required. How it goes is that, I created a dictionary data structure for LoRA and DoRA accuracies, with the keys being
equal to the learning rate column. The mental map for the dict is {learning_rate: accuracy}, which is similar to the table -> e.g {2.00e-06: (21.48, 0.53)} it is in
tuple format to preserve the standard deviation.

9:15 PM - 

I wasn't able to journal my earlier changes in the project but so far, I asked ML intern to write down boilerplate code for me in terms of
inferencing. But to my surprise, the code was actually a bit convoluted, in a way it could've been simplified instead. I notice this in most models.
Either it's a skill issue of mine, or I code simply. Still, I didn't copy everything from what it generated and I still made sure the code is up
to my vision and my architecture for the project. What was copied: inferencing and logging. I didn't specify what code ML intern should generate so
it assumed a complete evaluation pipeline from inference-score-log. I didn't copy the entire thing because I wanted to learn, which also delays my
hackathon submission unfortunately. Even so, I modified the code and hardcoded batch size and max_new_tokens instead since the paper's repository already dictated it, no need to pass
different parameters on to the function, same goes for output file, I hardcoded it to ```"results.json"``` since my plan is the entire pipeline will b.
run once only. Not much have I added or modified into it, but for now I modified a bit. The eval function inferences on the test set from "fxmeng/pissa-dataset", 
and is not yet scored by the paper's scripts. Lastly, the ```main.py``` is almost complete in orchestrating the scripts together, and I added type hints as well.
I will add dataclasses in the future since I prefer them over generic dictionary data structures.

## December 12, 2026 - 

Wasn't able to journal yesterday since I had other priorities. In fact, I believe this is a great use-case with agents assisting you with daily tasks,
as a second information retriever. Though, I wouldn't rely much since exercising the brain for information retrieval is still the best if you want to
avoid atrophy. With that said, the main pipeline now contains the wiring for the inference-evaluate pipeline via imported methods. I designed it this way
for compaction vvv :
```python
(
get_score(lr_correspondence, "LoRA", GSM_DS, eval(got_lorapeft, TOKENIZER, GSM_DS)),
get_score(lr_correspondence, "DoRA", GSM_DS, eval(got_dorapeft, TOKENIZER, GSM_DS))
)
```

This is the inner function from the learning rate loop, the design itself revolves around the listed learning rate from Table 7 so I built the
architecture around it by looping the output of ```pipeline```. More details will be in the write-up, but long story short the data model is
inspired by the row x column nature of Table 7 where on the Y axis is the method, and the X axis is the learning rate except that they are bundled
together as one vvv:

```python
{
"2.00e-06": {
    LoRAModel: (21.48, 0.53),
    DoRAModel: (36.84, 0.86)
  }
}
```

![image](https://cdn-uploads.huggingface.co/production/uploads/68ca9f0b20f136bdc144d359/FUP-djc7QKX-CLt7KngH9.png)

10:16 PM -

I had finally decided earlier in the morning to let it finish the 3O% of the script - eval and scoring. The problem I had is that, I
still lacked the mental model for it, so I allowed ML-Intern to increment and told it casually not to re-write and instead code in my own
style. It did follow it but, I had to actually refactor and evaluate it against my design choice. I did catch a few where I had to change
a few parts from what it generated. What I changed from ML intern's code:

`main.py`

* **Imports:** Added `from typing import Literal`, changed `from train import train, tokenize_function` to `from train import train_run, tokenize_function`, and separated `lora_configurer` and `eval, get_score` into individual import blocks.
* **Dataclasses:** Replaced `MethodResult` with `EvalResult`, `Accuracies`, `MethodResults`, `TrainedModels`, and `Summary` so runs, adapter paths, and accuracy scores use dataclasses instead of plain dicts/tuples.
* **`train_run`:** Removed the function from `main.py` (expecting it from `train`) and changed the call in `method_run` to pass `model, rate, method, ds, tokenizer, seed`.
* **`method_run`:** Changed signature to `(model, rate, ds, tokenizer) -> TrainedModels`, initialized `TrainedModels(LoRA=None, DoRA=None)`, wrapped each adapter path in `MethodResults(seed=seed, adapter_path=adapter_path)`, and assigned `.LoRA` / `.DoRA` instead of returning nested dicts.
* **`pipeline`:** Changed return annotation to `dict[str, TrainedModels]` and keyed `trained_models` with `str[rate]` instead of `rate`.
* **Entry point (`__main__`):**
* Changed `if __name__ == "__main__":` to `if __name__ == "main":`.
* Added `scores = {}` and `eval_accuracy_result: dict[str, EvalResult] = {}`, renamed loop variables to `learning_rate, peft_models`, and added `if learning_rate in LR:`.
* Changed evaluation to load `lora_peft_adapter` and `dora_peft_adapter` per seed, pass `eval(...)` inline to `get_score(...)`, append to `seed_scores["LoRA"]` and `seed_scores["DoRA"]`, and compute `summary["LoRA"]` and `summary["DoRA"]`.
* Removed the `best_rate` selection, `MethodResult` summary, and `0.43` peak-gap check; replaced output with `print(eval_accuracy_result)` and trailing standalone type annotations (`method`, `best_lr`, `mean`, `std`).


`utils.py`

* **Imports:** Added `from dataclasses import dataclass` and `from main import Accuracies`.
* **`get_score`:**
* Removed the `LoraAccuracies` and `DoraAccuracies` dictionaries.
* Changed the return type from `dict[str, float]` to `Accuracies` and returned `Accuracies(GSM8K=..., Math=..., Score=...)` instead of a dict.
* **`eval`:**
* Changed return and `results` type annotations from `list[dict[str, str]]` to `list[dict[Literal["type", "query", "output", "answer"], any]]`.
* Removed the intern's inline comments.

I decided to let Gemini to sum up my changes rather than in sentence format for directness and clarity, but overall I grounded its changes on
my project design where I also had to understand its code thoroughly. It did fairly well in using my own mental model, except that it also
had its own design choice.

Overall, it is a nice teamwork with an AI agent where I still exercise my human judgment and evaluation, albeit you
really have to filter the noise of having to read a huge paragraph, and reverse-engineer the intent behind what the 
agent generated. ```main.py``` is 85% done but I'll take a break today. 

## December 13, 2026 -

Yesterday I wasn't able to fully complete the codebase since it was already late at night and I was going through constant refactoring. I had to refactor
because I had a different data model as what ML intern generated, and it also had to comply with the architecture I chose once again. Today however, I went through
approximately ~2.5 hours session of refactoring and re-architecting the loop strcture around the main.py pipeline from training -> inferencing -> evaluating, I had to make
sure that the data path flows correctly and is aligned to my mental model, otherwise it'd be hard to debug if I just run what ML intern wrote. I mainly re-architected 
```main.py``` from scratch, replacing ML intern's structure. I also impemented dataclasses to organize the codebase and avoid numerous dictionaries: ```EvalResult``` dataclass, ```MethodResults``` dataclass, ```Accuracies``` dataclass.
The ```main.py``` pipeline used to iterate over dictionary items 3 times starting, with the ```pipeline()``` being the outermost loop which is now ```learning_rate_pipeline```.
I borrowed its original structure and refactored to it the same 3-loop structure but anchoring the entire loop to the learning rate list such that 
per each learning rate completed, 1x LoRA Adapter & 1x DoRA adapter are both trained and evaluated per seed: [3, 42, 7].

## December 15, 2026 -

I decided not to work on the reproducing yesterday since the hackathon was extended until today. I have to say that all is well now, the codebase is complete,
and I attempted to do smoke run yesterday in Kaggle first by choice to save up credits. But that's when I encountered bottlenecks both from the GPU architecture
provided by Kaggle as well as the session storage which was caused by my own oversight. **1**. During my attempt in smoke runs, the attention implementation I had
was ```flash_attention2``` which is from the paper itself. But, I was using the Turing architecture; specifically T4. I ran on to it, and saw on the error mentioning
flash_attention2 so I wondered if there was a mismatch in the configuration and realized that it is the GPU architecture I was using after finding out about
"compute capabilities". So I switched to ```sdpa``` for smoke run purposes only. **2**. Once everything is well, I realized the model training steps were too slow, 
in a way that there were a lot of rows to be trained on, and I further realized the economics on how the learning rate - N=13 would be iterated on the 2 methods per N=3 seeds - [3, 42, 7] 

![image](https://cdn-uploads.huggingface.co/production/uploads/68ca9f0b20f136bdc144d359/RQ-YFy60e4ehC3otIGP54.png)
While trying to debug **2** on this day, I was listening to a Japanese VTuber
perform ASMR, so I'm surprised I'm able to debug all throughout while absorbing unfamiliar language in my brain.

And then a new one again, today **3** - adapter_config.json cannot be found on a given directory path. This one was a bit intuitive for me, but my intuition followed
a few steps -> the error was trying to search for a json file for "adapter_config" -> I had worked with it before, from SFTTrainer -> from the error traces I noticed
that they weren't from my code, none pointed to my code and rather on the dependencies so it's not coming from my logic -> Since there were no errors pointing
to my own code, and instead I saw "PEFT" so I thought, LoRA? -> and I tried connecting the dots "no error traces pointing to my code" + "can't find json config"
+ "experience with SFTTrainer" + "the error traces points to a code mentioning PEFT" = LoRA configuration was not instantiated in training. I'm surprised ML
intern did not catch this one until I'd run into such an error.


## December 16, 2026 -
**Personal Takeaway:** AI agents are helpful in mundane, and labor tasks that are deterministic and are not open-ended by nature. Ambiguity
creates hard-to-trace actions from AI agents therefore prompting must be specific and direct. Handing out everything to agents will
introduce technical debts and delay. Therefore verification is important before another prompting and task-handoff to agents. I noticed
these in: 1. coding tasks, 2. problem-solving, and 3. collaboration. They have their own agendas and at times may fail to pick up
nuances or contexts coming from the human unless explicitly stated. Vibe-coding is also a trap for inexperienced people, to learn
how to drive one must learn how to steer a vehicle - same goes with agents. Letting it code for you without knowing how to code
is something most people tend to encourage. And with my first-hand experience, I feel that programming from scratch and problem-solving
without AI assistance matters more than ever.

**What I learned**: Workflow in reproducing papers, LoRA methods, architecting experiment pipelines, GPU architectures, managing memory, literature analysis relative
to codebase.
