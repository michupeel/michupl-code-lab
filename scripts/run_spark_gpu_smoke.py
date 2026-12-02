"""Run the approved Spark QLoRA smoke on the Unsloth Desktop CUDA stack.

The isolated venv selects Transformers 4.57.1 and adds the Desktop site-packages
directory at runtime to reuse its Torch/CUDA, bitsandbytes and PEFT installs.
Set MCL_UNSLOTH_SITE_PACKAGES to that directory before launching this script.
"""

# ruff: noqa: E402, I001

from __future__ import annotations

import gc
import hashlib
import inspect
import json
import os
import sys
import threading
import time
import traceback
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
managed_site = os.environ.get("MCL_UNSLOTH_SITE_PACKAGES")
if not managed_site:
    raise SystemExit("Set MCL_UNSLOTH_SITE_PACKAGES to reuse the Unsloth Desktop packages")
sys.path.append(managed_site)

import torch
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
from safetensors.torch import load_file
from torch.utils.data import Dataset
from transformers import (
    AutoModelForCausalLM,
    BitsAndBytesConfig,
    Trainer,
    TrainerCallback,
    TrainingArguments,
)

from michupl_code_lab.spark_masking import (
    encode_example,
    load_templates,
    load_tokenizer,
    verify_collated_batch,
)

SOURCE_SNAPSHOT = ROOT / "artifacts/spark-snapshots/dd52a1a7b18996b0cece79bdbd41a4404e12d00f"
SNAPSHOT = Path(os.environ.get("MCL_SPARK_MODEL_PATH", SOURCE_SNAPSHOT))
TEMPLATE_PATCH = ROOT / "configs/training/spark-template-v1.json"
SMOKE_DIR = ROOT / "artifacts/spark-smoke"
OUTPUT = ROOT / "artifacts/local/exp-001-smoke"
TARGETS = ["q_k_v_proj", "g_proj", "out_proj", "gate_proj", "up_proj", "down_proj"]
REMOTE_CODE_HASHES = {
    "configuration_spark.py": "02218597240490f490659b184052db940b08163ff9c3af7b7e59323f6f963722",
    "modeling_spark.py": "9cf0d1ad2b54b9f7088792779ddd8b5cb4d4fe63bfea054da7f2dd16362bcaf4",
}
TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "read_note",
            "description": "Read a synthetic test note by name",
            "parameters": {
                "type": "object",
                "properties": {"name": {"type": "string"}},
                "required": ["name"],
            },
        },
    }
]


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def atomic_json(path: Path, value: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2) + "\n", encoding="utf-8")
    temporary.replace(path)


def source_rows(path: Path) -> list[dict[str, list[int]]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]


class RowDataset(Dataset):
    def __init__(self, rows: list[dict[str, list[int]]]):
        self.rows = rows

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, index: int) -> dict[str, list[int]]:
        row = self.rows[index]
        return {key: row[key] for key in ("input_ids", "attention_mask", "labels")}


class Telemetry:
    def __init__(self) -> None:
        self.samples: list[dict[str, float]] = []
        self.done = threading.Event()
        self.thread = threading.Thread(target=self._sample, daemon=True)

    def _sample(self) -> None:
        import subprocess

        while not self.done.is_set():
            try:
                result = subprocess.run(
                    [
                        "nvidia-smi",
                        "--query-gpu=utilization.gpu,power.draw,temperature.gpu,memory.used",
                        "--format=csv,noheader,nounits",
                        "-i",
                        "0",
                    ],
                    capture_output=True,
                    text=True,
                    check=True,
                    timeout=4,
                )
                values = [
                    float(value.strip()) for value in result.stdout.splitlines()[0].split(",")
                ]
                self.samples.append(
                    dict(
                        zip(
                            (
                                "utilization_percent",
                                "power_watts",
                                "temperature_c",
                                "memory_used_mib",
                            ),
                            values,
                            strict=True,
                        )
                    )
                )
            except (OSError, subprocess.SubprocessError, ValueError, IndexError):
                pass
            self.done.wait(1.0)

    def start(self) -> None:
        self.thread.start()

    def stop(self) -> None:
        self.done.set()
        if self.thread.ident is not None:
            self.thread.join(timeout=5)

    def summary(self) -> dict[str, dict[str, float] | int]:
        keys = ("utilization_percent", "power_watts", "temperature_c", "memory_used_mib")
        return {
            "sample_count": len(self.samples),
            **{
                key: {
                    "mean": sum(item[key] for item in self.samples) / len(self.samples),
                    "peak": max(item[key] for item in self.samples),
                }
                for key in keys
                if self.samples
            },
        }


class StepMetrics(TrainerCallback):
    def __init__(self) -> None:
        self.gradient_norms: list[float] = []
        self.logs: list[dict] = []

    def on_pre_optimizer_step(self, args, state, control, model=None, **kwargs):  # noqa: ANN001
        squared = 0.0
        for parameter in model.parameters():
            if parameter.grad is not None:
                if not torch.isfinite(parameter.grad).all():
                    raise FloatingPointError("Non-finite gradient before optimizer step")
                squared += float(parameter.grad.detach().float().square().sum().item())
        norm = squared**0.5
        if not torch.isfinite(torch.tensor(norm)):
            raise FloatingPointError("Non-finite gradient norm before optimizer step")
        self.gradient_norms.append(norm)

    def on_log(self, args, state, control, logs=None, **kwargs):  # noqa: ANN001
        if logs:
            self.logs.append(dict(logs))


class GuardedTrainer(Trainer):
    def __init__(self, *args, expected_rows, pad_token_id, required_length=None, **kwargs):
        super().__init__(*args, **kwargs)
        self.expected_rows = expected_rows
        self.pad_token_id = pad_token_id
        self.required_length = required_length
        self.batch_checks: list[dict] = []

    def validate_batch(self, inputs: dict[str, torch.Tensor]) -> None:
        if set(("input_ids", "labels", "attention_mask")) - inputs.keys():
            raise ValueError("Trainer batch is missing required language-model tensors")
        if any(
            value.device.type != "cuda" or value.device.index != 0
            for value in inputs.values()
            if isinstance(value, torch.Tensor)
        ):
            raise ValueError("Actual trainer batch is not entirely on the RTX 3090")
        cpu_batch = {
            key: inputs[key].detach().cpu().tolist()
            for key in ("input_ids", "labels", "attention_mask")
        }
        stats = verify_collated_batch(
            cpu_batch,
            self.expected_rows,
            pad_token_id=self.pad_token_id,
            required_length=self.required_length,
        )
        payload = json.dumps(cpu_batch, separators=(",", ":")).encode()
        stats["batch_sha256_int"] = int(hashlib.sha256(payload).hexdigest(), 16)
        self.batch_checks.append(stats)

    def training_step(self, model, inputs, num_items_in_batch=None):
        self.validate_batch(inputs)
        loss = super().training_step(model, inputs, num_items_in_batch)
        if not torch.isfinite(loss).all():
            raise FloatingPointError("Non-finite loss in actual trainer step")
        for parameter in model.parameters():
            if parameter.grad is not None and not torch.isfinite(parameter.grad).all():
                raise FloatingPointError("Non-finite gradient in actual trainer step")
        values = [sample.get("temperature_c", 0) for sample in GPU_TELEMETRY.samples[-3:]]
        if values and max(values) >= 82:
            raise RuntimeError("RTX 3090 temperature reached the 82 C training guard")
        return loss


GPU_TELEMETRY = Telemetry()


def representative_long_row(tokenizer, template: str) -> dict[str, list[int]]:
    answer = "def solution(values):\n    total = 0\n"
    answer += "".join("    total += 0  # synthetic adapter load\n" for _ in range(24))
    answer += "    return total"

    def encode(repetitions: int) -> dict[str, list[int]]:
        messages = [
            {
                "role": "user",
                "content": "Implement a deterministic sum operation.\n" + "context " * repetitions,
            },
            {"role": "assistant", "content": answer},
        ]
        return encode_example(tokenizer, template, messages, max_length=8192)

    low, high = 0, 12_000
    while low <= high:
        repetitions = (low + high) // 2
        try:
            row = encode(repetitions)
        except ValueError as error:
            if "exceeds the token budget" not in str(error):
                raise
            row = None
        length = len(row["input_ids"]) if row else 8193
        if length == 8192:
            supervised = sum(label != -100 for label in row["labels"])
            if supervised <= 3:
                raise ValueError(
                    "Representative long completion did not create enough supervised tokens"
                )
            return row
        if length < 8192:
            low = repetitions + 1
        else:
            high = repetitions - 1
    raise ValueError("Could not construct an exact 8,192-token representative synthetic example")


def load_base() -> torch.nn.Module:
    quantization = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=True,
        bnb_4bit_compute_dtype=torch.bfloat16,
    )
    model = AutoModelForCausalLM.from_pretrained(
        SNAPSHOT,
        trust_remote_code=True,
        local_files_only=True,
        dtype=torch.bfloat16,
        quantization_config=quantization,
        device_map={"": "cuda:0"},
        attn_implementation="eager",
        low_cpu_mem_usage=True,
    )
    loaded_code = Path(inspect.getfile(type(model)))
    expected_code_hash = json.loads(
        (SNAPSHOT / "mcl-overlay-manifest.json").read_text(encoding="utf-8")
    )["overlay_modeling_spark_sha256"]
    if sha256(loaded_code) != expected_code_hash:
        raise RuntimeError(
            "Transformers loaded a different Spark remote-code file than the checksummed overlay"
        )
    if {str(parameter.device) for parameter in model.parameters()} != {"cuda:0"}:
        raise RuntimeError("Model parameters are not exclusively on RTX 3090")
    if any(
        isinstance(module, torch.nn.Linear) and module.weight.device.type != "cuda"
        for module in model.modules()
    ):
        raise RuntimeError("A linear model tensor was not placed on CUDA")
    return model


def make_trainer(
    model, rows, *, output_dir, max_steps, accumulation, callbacks, required_length=None
):
    dataset = RowDataset(rows)
    arguments = TrainingArguments(
        output_dir=str(output_dir),
        max_steps=max_steps,
        per_device_train_batch_size=1,
        gradient_accumulation_steps=accumulation,
        learning_rate=2e-5,
        lr_scheduler_type="cosine",
        warmup_ratio=0.0,
        optim="adamw_8bit",
        bf16=True,
        gradient_checkpointing=True,
        gradient_checkpointing_kwargs={"use_reentrant": False},
        logging_strategy="steps",
        logging_steps=1,
        logging_first_step=True,
        save_strategy="no",
        report_to="none",
        seed=42,
        data_seed=42,
        remove_unused_columns=False,
        dataloader_num_workers=0,
        dataloader_pin_memory=False,
        max_grad_norm=1.0,
        use_cpu=False,
    )
    return GuardedTrainer(
        model=model,
        args=arguments,
        train_dataset=dataset,
        callbacks=callbacks,
        expected_rows=rows,
        pad_token_id=2,
        required_length=required_length,
    )


def adapter_manifest(adapter_dir: Path) -> dict:
    weights = adapter_dir / "adapter_model.safetensors"
    tensors = load_file(weights, device="cpu")
    bad = [name for name, value in tensors.items() if not torch.isfinite(value).all()]
    if bad:
        raise FloatingPointError(f"Non-finite adapter tensors: {bad[:3]}")
    return {
        "files": {
            path.name: sha256(path) for path in sorted(adapter_dir.iterdir()) if path.is_file()
        },
        "weight_sha256": sha256(weights),
        "tensor_count": len(tensors),
        "tensor_shapes": {name: list(value.shape) for name, value in tensors.items()},
        "finite": True,
    }


def generate(model, tokenizer, *, tools=None) -> dict:
    request = (
        "Call the read_note function now with name daily. Return exactly one function call and no prose."
        if tools
        else "What does this function call return?\n\ndef add(a, b):\n    return a + b\n"
    )
    messages = [{"role": "user", "content": request}]
    encoded = tokenizer.apply_chat_template(
        messages,
        tools=tools,
        enable_thinking=False,
        add_generation_prompt=True,
        return_tensors="pt",
    ).to("cuda:0")
    with torch.inference_mode():
        tokens = model.generate(encoded, max_new_tokens=64, do_sample=False, use_cache=True)
    generated = tokens[0, encoded.shape[-1] :]
    text = tokenizer.decode(generated, skip_special_tokens=False)
    expected_tool = (
        "<tool_call>read_note<arg_key>name</arg_key><arg_value>daily</arg_value></tool_call>"
    )
    return {
        "token_ids": generated.detach().cpu().tolist(),
        "text": text,
        "tool_call_schema_valid": expected_tool in text,
    }


def run() -> dict:
    if not torch.cuda.is_available() or torch.cuda.get_device_name(0) != "NVIDIA GeForce RTX 3090":
        raise RuntimeError("The isolated process must expose RTX 3090 as its only CUDA device")
    if not torch.cuda.is_bf16_supported():
        raise RuntimeError("RTX 3090 BF16 support was not detected")
    for name, digest in REMOTE_CODE_HASHES.items():
        if sha256(SOURCE_SNAPSHOT / name) != digest:
            raise ValueError(f"Pinned remote code checksum mismatch: {name}")
    if not SNAPSHOT.is_dir():
        raise FileNotFoundError(f"Spark model directory not found: {SNAPSHOT}")
    _, template = load_templates(SNAPSHOT, TEMPLATE_PATCH)
    tokenizer = load_tokenizer(SNAPSHOT)
    rows = source_rows(SMOKE_DIR / "short.jsonl")
    three_token_row = source_rows(SMOKE_DIR / "long.jsonl")[0]
    representative_row = representative_long_row(tokenizer, template)
    if len(rows) != 16:
        raise ValueError(f"EXP-001A requires 16 examples, found {len(rows)}")

    result = {
        "model_revision": "dd52a1a7b18996b0cece79bdbd41a4404e12d00f",
        "gpu": torch.cuda.get_device_name(0),
        "gpu_capability": list(torch.cuda.get_device_capability(0)),
        "versions": {},
        "optimizer_steps": 0,
        "runs": [],
    }
    import bitsandbytes
    import peft
    import transformers

    result["versions"] = {
        "torch": torch.__version__,
        "transformers": transformers.__version__,
        "peft": peft.__version__,
        "bitsandbytes": bitsandbytes.__version__,
    }

    model = load_base()
    quantized = [module for module in model.modules() if module.__class__.__name__ == "Linear4bit"]
    if len(quantized) != 216 or any(module.weight.quant_type != "nf4" for module in quantized):
        raise RuntimeError(
            "The loaded base is not fully NF4-quantized across expected linear modules"
        )
    if any(module.compute_dtype != torch.bfloat16 for module in quantized):
        raise RuntimeError("NF4 modules are not using BF16 compute")
    model.config.use_cache = False
    model = prepare_model_for_kbit_training(
        model,
        use_gradient_checkpointing=True,
        gradient_checkpointing_kwargs={"use_reentrant": False},
    )
    model = get_peft_model(
        model,
        LoraConfig(
            r=32,
            lora_alpha=64,
            lora_dropout=0.05,
            target_modules=TARGETS,
            bias="none",
            task_type="CAUSAL_LM",
        ),
    )
    trainable = [
        (name, parameter) for name, parameter in model.named_parameters() if parameter.requires_grad
    ]
    trainable_count = sum(parameter.numel() for _, parameter in trainable)
    actual_targets = sorted(
        {
            name.split(".lora_A.", maxsplit=1)[0].split(".")[-1]
            for name, _ in model.named_parameters()
            if ".lora_A." in name
        }
    )
    target_module_count = sum(1 for name, _ in model.named_parameters() if ".lora_A." in name)
    if actual_targets != sorted(TARGETS) or target_module_count != 216 or not trainable_count:
        raise RuntimeError(
            f"Unexpected LoRA targets or trainable count: {actual_targets}, {target_module_count}"
        )
    if any(parameter.device.type != "cuda" for _, parameter in trainable):
        raise RuntimeError("Trainable LoRA parameters are not on CUDA")
    layer_dtype = model.base_model.model.model.layers[0].self_attn.q_k_v_proj.base_layer
    if getattr(layer_dtype, "compute_dtype", None) != torch.bfloat16:
        raise RuntimeError("Local NF4 activation-dtype correction is not present on the model")
    result["trainable_parameters"] = trainable_count
    result["target_modules"] = actual_targets
    result["target_module_count"] = target_module_count
    result["quantized_modules"] = len(quantized)
    result["gradient_checkpointing"] = bool(model.base_model.model.model.gradient_checkpointing)
    result["compute_dtype"] = "bfloat16"
    result["quantization"] = "nf4_double_quant"
    initial_lora = {name: parameter.detach().cpu().clone() for name, parameter in trainable}

    callback = StepMetrics()
    trainer = make_trainer(
        model,
        rows,
        output_dir=OUTPUT / "a-1024",
        max_steps=2,
        accumulation=8,
        callbacks=[callback],
    )
    real_batch = next(iter(trainer.get_train_dataloader()))
    trainer.validate_batch({key: value.to("cuda:0") for key, value in real_batch.items()})
    result["actual_batch_preflight"] = trainer.batch_checks[-1]
    result["actual_batch_input_shape"] = list(real_batch["input_ids"].shape)
    print(
        "preflight",
        json.dumps(
            {
                "shape": result["actual_batch_input_shape"],
                "labels_non_ignored": int(real_batch["labels"].ne(-100).sum()),
                "trainable_parameters": trainable_count,
                "targets": actual_targets,
                "cuda": sorted({str(parameter.device) for parameter in model.parameters()}),
            }
        ),
        flush=True,
    )
    GPU_TELEMETRY.start()
    torch.cuda.reset_peak_memory_stats(0)
    started = time.perf_counter()
    short_error = None
    try:
        short_output = trainer.train()
    except BaseException:
        short_error = traceback.format_exc()
        raise
    finally:
        elapsed = time.perf_counter() - started
    short_supervised = sum(item["supervised_tokens"] for item in trainer.batch_checks[1:])
    result["runs"].append(
        {
            "id": "EXP-001A-1024",
            "optimizer_steps": trainer.state.global_step,
            "batch_checks": len(trainer.batch_checks),
            "supervised_tokens": short_supervised,
            "processed_tokens": sum(item["input_tokens"] for item in trainer.batch_checks[1:]),
            "loss_logs": [item["loss"] for item in callback.logs if "loss" in item],
            "pre_clip_gradient_norms": [
                item["grad_norm"] for item in callback.logs if "grad_norm" in item
            ],
            "post_clip_gradient_norms": callback.gradient_norms,
            "peak_allocated_gib": torch.cuda.max_memory_allocated(0) / 2**30,
            "peak_reserved_gib": torch.cuda.max_memory_reserved(0) / 2**30,
            "supervised_tokens_per_second": short_supervised / elapsed,
            "processed_tokens_per_second": sum(
                item["input_tokens"] for item in trainer.batch_checks[1:]
            )
            / elapsed,
            "wall_seconds": elapsed,
            "trainer_metrics": short_output.metrics,
            "exception": short_error,
        }
    )
    result["optimizer_steps"] += trainer.state.global_step
    if trainer.state.global_step != 2 or len(callback.gradient_norms) != 2:
        raise RuntimeError("EXP-001A did not complete exactly two optimizer steps")
    if any(parameter.device.type != "cuda" for parameter in model.parameters()):
        raise RuntimeError("A model parameter left CUDA during training")

    OUTPUT.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(OUTPUT / "adapter")
    result["adapter_after_a"] = adapter_manifest(OUTPUT / "adapter")
    changed = sum(
        int(not torch.equal(initial_lora[name], parameter.detach().cpu()))
        for name, parameter in trainable
    )
    if not changed:
        raise RuntimeError("No trainable adapter parameter changed after EXP-001A")
    result["changed_trainable_tensors_after_a"] = changed

    long_runs = [
        ("EXP-001B-8192-3-token", three_token_row),
        ("EXP-001B-8192-representative", representative_row),
    ]
    long_trainer = None
    for run_id, row in long_runs:
        callback = StepMetrics()
        long_trainer = make_trainer(
            model,
            [row],
            output_dir=OUTPUT / run_id,
            max_steps=1,
            accumulation=1,
            callbacks=[callback],
            required_length=8192,
        )
        batch = next(iter(long_trainer.get_train_dataloader()))
        long_trainer.validate_batch({key: value.to("cuda:0") for key, value in batch.items()})
        stats = long_trainer.batch_checks[-1]
        started = time.perf_counter()
        torch.cuda.reset_peak_memory_stats(0)
        run_error = None
        try:
            long_output = long_trainer.train()
        except torch.cuda.OutOfMemoryError:
            run_error = traceback.format_exc()
            result["runs"].append(
                {
                    "id": run_id,
                    "sequence_length": 8192,
                    "supervised_tokens": stats["supervised_tokens"],
                    "processed_tokens": stats["input_tokens"],
                    "optimizer_steps": long_trainer.state.global_step,
                    "peak_allocated_gib": torch.cuda.max_memory_allocated(0) / 2**30,
                    "peak_reserved_gib": torch.cuda.max_memory_reserved(0) / 2**30,
                    "exception": run_error,
                }
            )
            result["long_sequence_oom"] = True
            model.save_pretrained(OUTPUT / "adapter")
            result["adapter"] = adapter_manifest(OUTPUT / "adapter")
            del long_trainer
            long_trainer = None
            gc.collect()
            torch.cuda.empty_cache()
            break
        except BaseException:
            run_error = traceback.format_exc()
            raise
        finally:
            elapsed = time.perf_counter() - started
        if long_trainer.state.global_step != 1 or len(callback.gradient_norms) != 1:
            raise RuntimeError(f"{run_id} did not complete one valid optimizer step")
        result["runs"].append(
            {
                "id": run_id,
                "sequence_length": 8192,
                "supervised_tokens": stats["supervised_tokens"],
                "processed_tokens": stats["input_tokens"],
                "optimizer_steps": long_trainer.state.global_step,
                "loss_logs": [item["loss"] for item in callback.logs if "loss" in item],
                "pre_clip_gradient_norms": [
                    item["grad_norm"] for item in callback.logs if "grad_norm" in item
                ],
                "post_clip_gradient_norms": callback.gradient_norms,
                "peak_allocated_gib": torch.cuda.max_memory_allocated(0) / 2**30,
                "peak_reserved_gib": torch.cuda.max_memory_reserved(0) / 2**30,
                "supervised_tokens_per_second": stats["supervised_tokens"] / elapsed,
                "processed_tokens_per_second": stats["input_tokens"] / elapsed,
                "wall_seconds": elapsed,
                "trainer_metrics": long_output.metrics,
                "exception": run_error,
            }
        )
        result["optimizer_steps"] += long_trainer.state.global_step
        result["adapter_after_a"] = None
        model.save_pretrained(OUTPUT / "adapter")
        result["adapter"] = adapter_manifest(OUTPUT / "adapter")
        del long_trainer
        gc.collect()
        torch.cuda.empty_cache()

    if result["optimizer_steps"] > 10:
        raise RuntimeError("Smoke test exceeded the authorized ten optimizer-step limit")
    model.save_pretrained(OUTPUT / "adapter")
    result["adapter"] = adapter_manifest(OUTPUT / "adapter")
    result["changed_trainable_tensors"] = sum(
        int(not torch.equal(initial_lora[name], parameter.detach().cpu()))
        for name, parameter in trainable
    )
    if not result["changed_trainable_tensors"]:
        raise RuntimeError("No adapter parameter changed")

    result["telemetry"] = GPU_TELEMETRY.summary()
    GPU_TELEMETRY.stop()
    del trainer, model, trainable, initial_lora
    gc.collect()
    torch.cuda.empty_cache()
    from verify_spark_adapter_reload import verify as verify_saved_adapter

    result["adapter_reload_verification"] = verify_saved_adapter()
    atomic_json(OUTPUT / "result.json", result)
    print("result", json.dumps(result, default=str), flush=True)
    return result


if __name__ == "__main__":
    try:
        run()
    except BaseException:
        GPU_TELEMETRY.stop()
        error = traceback.format_exc()
        OUTPUT.mkdir(parents=True, exist_ok=True)
        atomic_json(OUTPUT / "failure.json", {"exception": error, "timestamp": time.time()})
        print("FAILED", error, flush=True)
        raise
