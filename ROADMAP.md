# Roadmap

| Milestone | Evidence required |
| --- | --- |
| v0.1.1 | Phases 001 and 002 completed. Research foundation, CPU pipeline and Spark label compatibility through the installed Studio data components. |
| v0.2.0 | Released. Technical Spark QLoRA smoke completed through an isolated runner reusing Unsloth Desktop components (not native Studio training). |
| Phase 004 | Full deployment-first HumanEval+/MBPP+ baselines and a 139-record local pilot prepared. Spark is faster but trails Qwen in measured accuracy. No SFT has run. |
| v0.3.0 | Review and approve EXP-002, then run licensed execution-verified SFT and paired pre/post evaluation |
| v0.4.0 | Budget-matched comparison of adaptive failure sampling against static controls |
| v0.5.0 | Verified teacher lineage, generation and rejection sampling |
| v0.6.0 | Execution reward audit, RLVR cost and reward hacking analysis |
| v0.7.0 | Repository, tool use and coding harness evaluation |
| v1.0.0 | Reviewed weights, adapters, GGUF, dataset and benchmark reports with reproduction instructions |

The Phase 003 smoke passed on RTX 3090. Phase 004 completed the paired deployment-first baseline and built a 139-record local pilot from Apache-2.0 data with independently replayed visible tests; source-hidden tests remain unverified. The pilot is single-file algorithm repair data, not repository-agent work. Use 2,048 tokens as the proposed initial context (maximum pilot example is 1,581); 8,192 nearly exhausted VRAM. EXP-002 remains unapproved and unrun. [Phase 003 report](reports/phase-003-spark-gpu-training.md) · [Phase 004 baseline](reports/phase-004-baseline-evaluation.md) · [Training protocol](docs/TRAINING_PROTOCOL.md)
