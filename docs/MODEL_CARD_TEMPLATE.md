# michupl/Code-4B model card template

## Identity and attribution

Record the release tag, immutable Hugging Face revision, each artifact type, its byte count and SHA-256, and its license. Attribute the SparkLLM team and list the exact base checkpoint, tokenizer revision and template digest. Review the upstream Apache-2.0 attribution and notices independently of the project code license. Link the dataset card and source license inventory. [Spark base checkpoint](https://huggingface.co/XHToken/Spark-X2.6-4B)

## Intended use

Describe the coding tasks and deployment conditions actually tested. Document tool-call syntax, reasoning mode, context, supported inference engine, supported quantizations and measured memory requirements. Describe contexts that need human review and known failure modes.

## Training and reproduction

Provide the experiment ID, run manifest, code SHA, dataset and split fingerprints, recorded environment, exact launch settings, trained and supervised token counts, random seeds, checkpoints, peak memory, duration, and adapter merge and quantization procedure with exact tool versions. Include instructions to verify SHA-256 checksums before loading artifacts.

## Evaluation and limitations

Report baseline and candidate together with official harness and data revisions, settings, sample sizes, confidence intervals, resource metrics, regressions and negative results. Distinguish diagnostic subsets from complete runs. Document temporal, repository, problem, solution and test overlap checks, and limits imposed by unknown pretraining data. State the runtime and permissions under which any agent results were observed.

## Publication inventory

Publish only reviewed artifacts. Accompany each public adapter, merged checkpoint and GGUF release with its own immutable identity, linkage to the exact training manifest, checksums, applicable license and attribution. Record any publication restrictions and the practical hardware verified for each format.
