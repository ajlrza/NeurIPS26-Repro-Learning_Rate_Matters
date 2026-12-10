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
