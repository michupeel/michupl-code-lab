# Roadmap

| Milestone | Evidence required |
| --- | --- |
| v0.1.1 | Phases 001 and 002 completed. Research foundation, CPU pipeline and Spark label compatibility through the installed Studio data components. |
| v0.2.0 | Released. Technical Spark QLoRA smoke completed through an isolated runner reusing Unsloth Desktop components (not native Studio training). |
| Phase 004 | Complete. Full deployment-first HumanEval+/MBPP+ baselines and a private 139-record execution-reproduced pilot. |
| Phase 005 | EXP-002 completed on RTX 3090. E2 selected on frozen dev; full EvalPlus and 12-record within-repository holdout completed. No significant benchmark gain; changes await PR review. |
| v0.3.0 | Candidate release after Phase 005 PR review and merge. Release notes must state uncertain benchmark outcomes; no weights or dataset are included. |
| v0.4.0 | Budget-matched comparison of adaptive failure sampling against static controls |
| v0.5.0 | Verified teacher lineage, generation and rejection sampling |
| v0.6.0 | Execution reward audit, RLVR cost and reward hacking analysis |
| v0.7.0 | Repository, tool use and coding harness evaluation |
| v1.0.0 | Reviewed weights, adapters, GGUF, dataset and benchmark reports with reproduction instructions |

The Phase 003 smoke passed on RTX 3090. Phase 004 completed the paired deployment baseline and prepared the local 139-record pilot. Phase 005 completed EXP-002 with a 2,048-token context and selected E2 only by the frozen 11-record dev rule. All splits are from TheAlgorithms/Python; the measured holdout is within-repository, not unseen-repository generalization. Public benchmark changes versus base were small and statistically uncertain. The phase did not achieve the Qwen baseline or justify another training run. Model and dataset artifacts remain local. [Phase 003 report](reports/phase-003-spark-gpu-training.md) | [Phase 004 baseline](reports/phase-004-baseline-evaluation.md) | [Phase 005 report](reports/exp-002-first-verified-sft.md) | [Training protocol](docs/TRAINING_PROTOCOL.md)
