# Roadmap

| Milestone | Evidence required |
| --- | --- |
| v0.1.1 | Phases 001 and 002 completed. Research foundation, CPU pipeline and Spark label compatibility through the installed Studio data components. |
| v0.2.0 | Technical Spark QLoRA smoke completed; release awaits review. Verified 1024/8192 training, saved adapter reload and GPU generation. No quality gain or benchmark result is claimed. |
| v0.3.0 | Licensed execution-verified pilot dataset and paired pre/post-SFT evaluation |
| v0.4.0 | Budget-matched comparison of adaptive failure sampling against static controls |
| v0.5.0 | Verified teacher lineage, generation and rejection sampling |
| v0.6.0 | Execution reward audit, RLVR cost and reward hacking analysis |
| v0.7.0 | Repository, tool use and coding harness evaluation |
| v1.0.0 | Reviewed weights, adapters, GGUF, dataset and benchmark reports with reproduction instructions |

The Phase 003 smoke passed on RTX 3090. Next: resolve the dataset license candidate, assemble a small execution-verified pilot, then run a controlled SFT and paired baseline. The 8,192-token eager-attention probe nearly filled VRAM, so it is a capacity result rather than a recommended default context. [Phase 003 report](reports/phase-003-spark-gpu-training.md) · [Training protocol](docs/TRAINING_PROTOCOL.md)
