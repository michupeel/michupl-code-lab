# Research protocol

Test whether a specialized 4B model can exceed the pinned Qwen3.8-27B reference on at least three independent coding benchmarks, halve time to successful completion at comparable accuracy, and support inference within 8 GiB VRAM under an explicit context and quantization budget. Treat tool use, repository repair and error recovery as separate measured outcomes. Report null and negative results.

## Adaptive Failure Training

Evaluate the base model, uniform-sampling SFT, static category-balanced SFT and adaptive SFT. Match post-training arms on dataset size, processed and supervised token budgets, LoRA configuration, learning rate, optimizer steps, seeds and evaluation conditions. The base model establishes the zero-training reference. Track diagnostics under an untrained probe set throughout the experiment. Keep final holdout contents and outcomes out of selection and tuning.

Classify failures by implementation, missing edge cases, syntax, test failure, navigation, malformed tool calls, context interpretation, multi-file consistency, regressions, fabricated dependencies, early exit, loops, failed recovery and excess token use. Lock annotation rules and tie breaking before comparing arms. Report sample counts and uncertainty per category. Predefine sampling bounds and audit which records change probability across rounds.

## Data and scheduling

Start with execution-verified SFT. Include repository tasks, focused implementations and repair trajectories under frozen tests. Audit the tests for false positives and false negatives. Preserve tool exchanges and verify the model-specific loss mask. Budget up to 1,000–2,000 examples for the first substantive experiment after a technical smoke.

For later distillation, log the teacher model and revision, output-use terms, candidate generation budgets, rejection reasons and test evidence. Delay RLVR and GRPO until SFT, reward quality and execution isolation are measured. Track rollout cost, length bias and reward hacking in that phase.

## Evaluation

Freeze paired task IDs, harness, tools, token limit, timeouts, attempts and execution environment. Use each model's native template and record engine, quantization, hardware, reasoning and sampling. Report quality-first and deployment-first experiments independently. Include failures in time reporting with timeout and failure counts. Report uncertainty with paired resampling where the number of tasks permits it. Use a fresh public-date-filtered holdout and disclose unknown training cutoffs and coverage gaps.
