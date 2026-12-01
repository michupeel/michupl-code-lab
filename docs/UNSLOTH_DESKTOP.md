# Unsloth Desktop and Studio

Checked on 2026-12-01. Desktop is the native application. Studio provides its training and inference UI and FastAPI backend. Core supplies Python model and training helpers. The upstream release for this review was Desktop `v0.1.926-beta` at `ab27b9b550eb060c3f2006d21c4cebeecd9f597e`. [Desktop](https://unsloth.ai/docs/desktop) · [Studio](https://unsloth.ai/docs/new/studio/start) · [Release](https://github.com/unslothai/unsloth/releases/tag/v0.1.926-beta)

## Local installation

| Status | Surface | Evidence |
| --- | --- | --- |
| VERIFIED | Windows Desktop | Running executable reported product and file version `0.1.926-beta`. |
| VERIFIED | Studio backend | Loopback `GET /api/health` returned 200 and `healthy`. The installed `GET /openapi.json` reported `2026.11.13`. |
| VERIFIED | Backend package metadata | Torch `2.10.0+cu130`, Transformers `5.5.4`, TRL `0.23.1`, PEFT `0.18.1`, bitsandbytes `0.50.1`, FlashAttention `2.8.4`, Unsloth and Unsloth Zoo `2026.11.13`, Triton Windows `3.6.0.post26`. The stored installer manifest reported `pip_check_ok: false`. Package metadata and the historical installer flag do not establish import or kernel health. |
| VERIFIED | Studio-native training routes | OpenAPI exposes `POST /api/train/start`, `GET /api/train/status`, `GET /api/train/metrics`, and `POST /api/train/token-preview`. Anonymous status returned 401. Token preview uses a tokenizer subprocess in the inspected local source. |
| VERIFIED | OpenAI-compatible fine-tuning | Installed OpenAPI exposes job listing, creation, events, checkpoints, pause, resume, and cancel under `/v1/fine_tuning/jobs`. Anonymous listing returned 401. `FineTuningJobCreate` requires `model` and `training_file`. Keep experiments on the native route until parameter mapping is verified. |
| VERIFIED | Inference route discovery | Installed OpenAPI exposes `/v1/models`, `/v1/chat/completions`, `/v1/responses`, and `/v1/messages`. Anonymous model listing returned 401. Model generation and harness behavior remain unverified. |
| VERIFIED | Export routes | Installed OpenAPI exposes `/api/export/export/lora`, `/api/export/export/merged`, and `/api/export/export/gguf`. Spark artifact generation, reload, and equivalence remain unverified. |
| BLOCKED | Authenticated integration | The discovery requests used no credentials. A scoped owner-authorized integration is needed to confirm status, format preview, configuration validation, and subsequent Spark runtime behavior. |

On an already running local installation, use the loopback address advertised by Studio. Inspect `GET /api/health` and the `info.version`, paths, and component schemas from `GET /openapi.json`. Record status codes and the public version data. Health responses can include installation identifiers.

## Studio MCP

Upstream ships a separate streamable HTTP Studio MCP server at `/mcp` alongside the inbound MCP-client features in Desktop and the GitBook documentation MCP. The Studio MCP owner switch and per-tool controls are installation-wide. The source requires an appropriate Studio bearer API key and excludes keyless calls, UI sessions, and workflow keys. An anonymous JSON-RPC ping to the installed loopback `/mcp/` returned 401. The pinned server source returns 404 to anonymous clients when the owner switch is off, so the installed response is consistent with an enabled authentication gate. The live authenticated catalog and grants remain **UNVERIFIED**. [Server](https://github.com/unslothai/unsloth/blob/ab27b9b550eb060c3f2006d21c4cebeecd9f597e/studio/backend/mcp_server.py) · [Gate](https://github.com/unslothai/unsloth/blob/ab27b9b550eb060c3f2006d21c4cebeecd9f597e/studio/backend/studio_mcp/gate.py) · [Owner controls](https://github.com/unslothai/unsloth/blob/ab27b9b550eb060c3f2006d21c4cebeecd9f597e/studio/backend/utils/mcp_access.py)

The checked source registers `studio_status()`, model listing, dataset operations, training status and history, training admission, and artifact exports. The LLM tool signature is `start_training(config: dict, kind: "llm" | "diffusion" = "llm", validate_only: bool = False)`. The config is validated against `TrainingStartRequest` and the validation path starts no training. The pinned source says the validity check can perform model preflight, so start live discovery with `tools/list` and `studio_status`. The export tool requires `checkpoint`, `format`, and `save_directory`, with `gguf`, `merged`, `lora`, or `base` formats. It also exposes an explicit Hub push option. [Status tool](https://github.com/unslothai/unsloth/blob/ab27b9b550eb060c3f2006d21c4cebeecd9f597e/studio/backend/studio_mcp/tools/status.py) · [Training tools](https://github.com/unslothai/unsloth/blob/ab27b9b550eb060c3f2006d21c4cebeecd9f597e/studio/backend/studio_mcp/tools/training.py) · [Export tool](https://github.com/unslothai/unsloth/blob/ab27b9b550eb060c3f2006d21c4cebeecd9f597e/studio/backend/studio_mcp/tools/export.py)

Use the bundled server with an authenticated loopback MCP client. Inspect the live tool schema before adding any mutating tool. Keep credentials and client configuration outside the repository. This discovery changed no owner settings or key grants.

## Training path

1. Try Studio's native Training UI and its tokenizer preview with a synthetic text conversation.
2. The installed `TrainingStartRequest` supports `trust_remote_code`, `approved_remote_code_fingerprint`, `model_snapshot_path`, `gpu_ids`, `load_in_4bit`, `target_modules`, `gradient_checkpointing`, `max_steps`, `train_on_completions`, and `packing`. It has no public `model_revision` property. Verify that the chosen path binds the exact staged snapshot and preserves its tokenizer and source before enabling trusted code.
3. For Spark, the checked route source documents no remote-code toggle on the Training page. Auto trust requires both an explicit model-default setting and a trusted first-party namespace. The pinned trust source lists Unsloth and NVIDIA. The explicit API and MCP options still require an authenticated test and approval of the exact remote-code fingerprint. [Training route](https://github.com/unslothai/unsloth/blob/ab27b9b550eb060c3f2006d21c4cebeecd9f597e/studio/backend/routes/training.py) · [Request definitions](https://github.com/unslothai/unsloth/blob/ab27b9b550eb060c3f2006d21c4cebeecd9f597e/studio/backend/models/training.py) · [Trust rule](https://github.com/unslothai/unsloth/blob/ab27b9b550eb060c3f2006d21c4cebeecd9f597e/studio/backend/utils/security/trusted_org.py)
4. If Studio cannot bind and load the reviewed Spark snapshot, assess the same revision in an isolated environment using Unsloth Core, then the Transformers, TRL, and PEFT stack. Record the attempted route, actual error, backend version, requirements, and selected route as experiment data. The managed Desktop installation stays separate from fallback dependency resolution.

[Technical discovery](TECHNICAL_DISCOVERY.md) documents the Spark-specific gates.
