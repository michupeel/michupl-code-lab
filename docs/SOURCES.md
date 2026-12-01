# Technical sources

The following sources were checked on 2026-12-01. Version-free documentation is a moving reference and is paired with release, revision, or installed version evidence in the discovery reports.

| Source | Version or revision | Scope |
| --- | --- | --- |
| [Unsloth repository](https://github.com/unslothai/unsloth/tree/ab27b9b550eb060c3f2006d21c4cebeecd9f597e), [releases](https://github.com/unslothai/unsloth/releases), [documentation](https://unsloth.ai/docs) | Desktop `v0.1.926-beta`, source `ab27b9b550eb060c3f2006d21c4cebeecd9f597e` | Native Desktop, Studio server, Core model loader, MCP, training and export routes. |
| [Unsloth Desktop and Studio](https://unsloth.ai/docs/desktop), [Studio quickstart](https://unsloth.ai/docs/new/studio/start), [API guide](https://unsloth.ai/docs/basics/api) | Desktop `v0.1.926-beta`, installed backend OpenAPI `2026.11.13` | Local UI and inference contracts. Live training and export routes were discovered via the installed schema. |
| [XHToken Spark-X2.6-4B model card](https://huggingface.co/XHToken/Spark-X2.6-4B), [Hub artifact metadata](https://huggingface.co/api/models/XHToken/Spark-X2.6-4B?blobs=true) | `dd52a1a7b18996b0cece79bdbd41a4404e12d00f` | Architecture, original weights, attribution, custom code, tokenizer, and tool serialization. |
| [XHToken Spark-X2.6-4B-GGUF](https://huggingface.co/XHToken/Spark-X2.6-4B-GGUF), [Hub artifact metadata](https://huggingface.co/api/models/XHToken/Spark-X2.6-4B-GGUF?blobs=true) | `9d716770ac7477776de5f891f70cdf98b003a5cd` | Publisher's inference quantizations. |
| [XHToken Spark-X2.6 source repository](https://github.com/XHToken/Spark-X2.6/tree/a24ca4e6366f60b8e14211af50dfbd75d089be5c) | `a24ca4e6366f60b8e14211af50dfbd75d089be5c` | Publisher integration notes and inference instructions. |
| [Qwen3.8-27B](https://huggingface.co/Qwen/Qwen3.8-27B), [Hub artifact metadata](https://huggingface.co/api/models/Qwen/Qwen3.8-27B?blobs=true) | `37561816e66b5b9153b1b64c10968c18c1e6f4a0` | Reference checkpoint and licensing. |
| [Unsloth Qwen3.8-27B-GGUF metadata](https://huggingface.co/api/models/unsloth/Qwen3.8-27B-GGUF/revision/4ca720788d1e01f1bff70c033e0d0028fd02e502?blobs=true) | `4ca720788d1e01f1bff70c033e0d0028fd02e502` | Local quantization files matched against the corresponding Hub snapshot sizes. |
| [Qwen3.5-4B](https://huggingface.co/Qwen/Qwen3.5-4B), [Hub artifact metadata](https://huggingface.co/api/models/Qwen/Qwen3.5-4B?blobs=true) | `851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a` | Contingency checkpoint and licensing. |
| [Transformers](https://github.com/huggingface/transformers/tree/v5.25.0), [Spark publisher's cited version](https://github.com/huggingface/transformers/tree/v4.57.1) | Upstream `5.25.0`; Spark target `4.57.1`; local tokenizer test `4.57.6` | Model loaders, tokenizer templates, causal model loss, and quantization integration. |
| [TRL](https://github.com/huggingface/trl/tree/v1.19.0), [PEFT](https://github.com/huggingface/peft/tree/v0.22.0) | Upstream TRL `1.19.0` and PEFT `0.22.0` | SFT and preference optimization libraries, PEFT wrappers and adapter management. Installed Studio versions are tracked separately. |
