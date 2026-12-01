# Related work

The DeepSeek-Coder family includes a 1.3B coding model and demonstrates small-scale coding specialization during pretraining. CodeRL uses test feedback for reinforcement learning and resampling. SWE-Gym provides executable repository problems and agent trajectories, and SWE-Gym-Verified studies false positives and false negatives in test-based rewards. These motivate tests with independently audited verdicts. [DeepSeek-Coder](https://arxiv.org/abs/2401.14196) · [CodeRL](https://arxiv.org/abs/2207.01780) · [SWE-Gym](https://arxiv.org/abs/2412.21139) · [SWE-Gym-Verified](https://arxiv.org/abs/2611.30207)

QLoRA studies low-memory adapter training with quantized frozen weights. DeepSeekMath describes GRPO for language-model reinforcement learning. Adaptive Data Scheduling studies feedback-driven selection in LLM reinforcement learning. These results motivate distinct ablations for memory, adaptive SFT, and later reinforcement learning. [QLoRA](https://arxiv.org/abs/2305.14314) · [DeepSeekMath](https://arxiv.org/abs/2402.03300) · [Adaptive Data Scheduling](https://arxiv.org/abs/2606.22305)

LiveCodeBench uses publication windows as a control for evaluating recent tasks. We will measure repository and chronological overlap and report limitations of unknown pretraining corpora. [LiveCodeBench](https://arxiv.org/abs/2403.07974)

This initial review establishes relevant prior work on feedback-driven selection. A novelty claim for Adaptive Failure Training would require a dedicated review of dynamic curricula, hard-example mining, replay, and supervised distillation.
