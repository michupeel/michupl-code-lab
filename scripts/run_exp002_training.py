"""Run the pinned EXP-002 Spark QLoRA training on RTX 3090.

The model and source dataset are local, ignored research artifacts. This runner
reuses the verified Unsloth Desktop CUDA package set and Transformers 4.57.1.
It writes private checkpoints and evaluations under artifacts/local/exp-002.
"""

# ruff: noqa: E402, I001

from __future__ import annotations

import ast
import hashlib
import json
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
managed_site = os.environ.get("MCL_UNSLOTH_SITE_PACKAGES")
if not managed_site:
    raise SystemExit("Set MCL_UNSLOTH_SITE_PACKAGES to the Unsloth Desktop site-packages")
sys.path.append(managed_site)

import torch
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
from transformers import TrainerCallback, TrainingArguments

import run_spark_gpu_smoke as verified
from michupl_code_lab.spark_masking import encode_example, load_templates, load_tokenizer

DATASET = ROOT / "artifacts/local/dataset-pilot/michupl-code-lab-pilot-139.jsonl"
BASELINE = ROOT / "artifacts/local/exp-002/dev-base-generations.jsonl"
OUTPUT = ROOT / "artifacts/local/exp-002"
DATASET_SHA256 = "0f721bb0ceace38ccad7569b4a05a0c9378a6d232a38226cdc4156bca8f2b310"
MODEL_REVISION = "dd52a1a7b18996b0cece79bdbd41a4404e12d00f"
TARGETS = ["q_k_v_proj", "g_proj", "out_proj", "gate_proj", "up_proj", "down_proj"]
SEED = 42
MAX_LENGTH = 2048
EPOCHS = 3
ACCUMULATION = 8


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def write_json(path: Path, value: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    temporary.replace(path)


def read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]


def make_rows(tokenizer, template: str) -> tuple[list[dict], list[dict]]:
    raw = read_jsonl(DATASET)
    if sha256(DATASET) != DATASET_SHA256:
        raise ValueError("EXP-002 pilot dataset SHA-256 does not match the approved manifest")
    if len(raw) != 139:
        raise ValueError(f"Expected 139 pilot rows, found {len(raw)}")
    splits = {
        name: [row for row in raw if row["split"] == name]
        for name in ("train", "validation", "held_out")
    }
    if tuple(map(len, (splits["train"], splits["validation"], splits["held_out"]))) != (
        116,
        11,
        12,
    ):
        raise ValueError("The approved 116/11/12 split changed")
    encoded: dict[str, list[dict]] = {name: [] for name in splits}
    for split, source_rows in splits.items():
        for row in source_rows:
            item = encode_example(
                tokenizer,
                template,
                row["messages"],
                max_length=MAX_LENGTH,
                enable_thinking=False,
            )
            if len(item["input_ids"]) > MAX_LENGTH or len(item["input_ids"]) != len(item["labels"]):
                raise ValueError(f"Invalid sequence or labels for {row['id']}")
            if (
                sum(label != -100 for label in item["labels"])
                != row["token_counts"]["supervised_assistant"]
            ):
                raise ValueError(
                    f"Supervised token count differs from dataset manifest for {row['id']}"
                )
            item.update(
                {"id": row["id"], "messages": row["messages"], "provenance": row["provenance"]}
            )
            encoded[split].append(item)
    baseline_by_id = {row["id"]: row for row in read_jsonl(BASELINE)}
    if set(baseline_by_id) != {row["id"] for row in encoded["validation"]}:
        raise ValueError("Frozen base dev predictions do not match validation task IDs")
    for row in encoded["validation"]:
        baseline = baseline_by_id[row["id"]]
        prompt = tokenizer.apply_chat_template(
            row["messages"][:-1],
            chat_template=template,
            enable_thinking=False,
            add_generation_prompt=True,
            return_tensors="pt",
        )
        if int(prompt.shape[-1]) != baseline["prompt_tokens"]:
            raise ValueError(f"Prompt tokenization differs from the frozen base for {row['id']}")
        if len(baseline["tests"]) != baseline["test_count"]:
            raise ValueError(f"Frozen test payload is incomplete for {row['id']}")
    return encoded["train"], encoded["validation"]


def adapter_info(adapter_dir: Path) -> dict:
    from safetensors.torch import load_file

    weights = adapter_dir / "adapter_model.safetensors"
    tensors = load_file(weights, device="cpu")
    nonfinite = [name for name, tensor in tensors.items() if not torch.isfinite(tensor).all()]
    if nonfinite:
        raise FloatingPointError(f"Adapter contains nonfinite tensors: {nonfinite[:5]}")
    return {
        "sha256": sha256(weights),
        "files": {
            file.name: sha256(file) for file in sorted(adapter_dir.iterdir()) if file.is_file()
        },
        "tensor_count": len(tensors),
        "tensor_shapes": {name: list(tensor.shape) for name, tensor in tensors.items()},
        "finite": True,
    }


def token_weighted_eval_loss(model, rows: list[dict]) -> dict:
    model.eval()
    total_loss = 0.0
    total_tokens = 0
    with torch.inference_mode():
        for row in rows:
            ids = torch.tensor([row["input_ids"]], device="cuda:0")
            labels = torch.tensor([row["labels"]], device="cuda:0")
            attention = torch.ones_like(ids)
            supervised = int(labels.ne(-100).sum())
            output = model(input_ids=ids, attention_mask=attention, labels=labels, use_cache=False)
            loss = float(output.loss.float().item())
            if not torch.isfinite(torch.tensor(loss)):
                raise FloatingPointError("Nonfinite validation loss")
            total_loss += loss * supervised
            total_tokens += supervised
    if not total_tokens:
        raise ValueError("Validation set has no supervised tokens")
    model.train()
    return {"token_weighted_loss": total_loss / total_tokens, "supervised_tokens": total_tokens}


def eval_generation(model, tokenizer, rows: list[dict], epoch: int) -> dict:
    baseline_by_id = {row["id"]: row for row in read_jsonl(BASELINE)}
    generations: list[dict] = []
    start_all = time.perf_counter()
    model.eval()
    for row in rows:
        expected = baseline_by_id[row["id"]]
        prompt_messages = row["messages"][:-1]
        encoded = tokenizer.apply_chat_template(
            prompt_messages,
            chat_template=verified.load_templates(verified.SNAPSHOT, verified.TEMPLATE_PATCH)[1],
            enable_thinking=False,
            add_generation_prompt=True,
            return_tensors="pt",
        ).to("cuda:0")
        if int(encoded.shape[-1]) != expected["prompt_tokens"]:
            raise ValueError(
                f"Dev prompt tokenization differs from frozen baseline for {row['id']}"
            )
        started = time.perf_counter()
        with torch.inference_mode():
            tokens = model.generate(
                encoded,
                max_new_tokens=1024,
                do_sample=False,
                use_cache=True,
                pad_token_id=tokenizer.pad_token_id,
            )
        elapsed = time.perf_counter() - started
        output = tokens[0, encoded.shape[-1] :]
        code = tokenizer.decode(output, skip_special_tokens=True)
        finish = "length" if output.numel() >= 1024 else "eos"
        try:
            ast.parse(code)
            syntax_valid = True
        except SyntaxError:
            syntax_valid = False
        generations.append(
            {
                "id": row["id"],
                "program_id": expected["program_id"],
                "repo": expected["repo"],
                "source_path": expected["source_path"],
                "prompt_tokens": int(encoded.shape[-1]),
                "completion_tokens": int(output.numel()),
                "generation_seconds": elapsed,
                "finish_reason": finish,
                "syntax_parse": syntax_valid,
                "code": code,
                "test_count": expected["test_count"],
                "tests": expected["tests"],
                "epoch": epoch,
            }
        )
    model.train()
    path = OUTPUT / "checkpoints" / f"EXP-002-E{epoch}" / "dev-generations.jsonl"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in generations), encoding="utf-8"
    )
    return {
        "generation_file": str(path.relative_to(ROOT)),
        "generation_sha256": sha256(path),
        "generation_count": len(generations),
        "completion_tokens": sum(row["completion_tokens"] for row in generations),
        "generation_seconds": sum(row["generation_seconds"] for row in generations),
        "wall_seconds": time.perf_counter() - start_all,
        "syntax_valid": sum(row["syntax_parse"] for row in generations),
        "length_hits": sum(row["finish_reason"] == "length" for row in generations),
    }


class EpochCapture(TrainerCallback):
    def __init__(self, tokenizer, dev_rows):
        self.tokenizer = tokenizer
        self.dev_rows = dev_rows
        self.records: list[dict] = []
        self.epoch_start = time.perf_counter()
        self.telemetry_start = 0

    def on_epoch_begin(self, args, state, control, model=None, **kwargs):
        self.epoch_start = time.perf_counter()
        self.telemetry_start = len(verified.GPU_TELEMETRY.samples)
        torch.cuda.reset_peak_memory_stats(0)
        return control

    def on_epoch_end(self, args, state, control, model=None, **kwargs):
        epoch = int(round(state.epoch or 0))
        if epoch not in (1, 2, 3):
            raise RuntimeError(f"Unexpected epoch boundary: {state.epoch}")
        checkpoint = OUTPUT / "checkpoints" / f"EXP-002-E{epoch}"
        model.save_pretrained(checkpoint)
        checksum = adapter_info(checkpoint)
        peak_allocated = torch.cuda.max_memory_allocated(0) / 2**30
        peak_reserved = torch.cuda.max_memory_reserved(0) / 2**30
        training_epoch_seconds = time.perf_counter() - self.epoch_start
        validation_loss = token_weighted_eval_loss(model, self.dev_rows)
        generated = eval_generation(model, self.tokenizer, self.dev_rows, epoch)
        relevant_logs = [
            item
            for item in state.log_history
            if item.get("epoch", 0) > epoch - 1 and item.get("epoch", 0) <= epoch
        ]
        metrics = {
            "epoch": epoch,
            "global_optimizer_steps": state.global_step,
            "adapter": checksum,
            "validation": validation_loss,
            "generation": generated,
            "training_logs": relevant_logs,
            "peak_allocated_gib_before_validation": peak_allocated,
            "peak_reserved_gib_before_validation": peak_reserved,
            "training_epoch_seconds": training_epoch_seconds,
            "training_input_tokens_per_second": 80990 / training_epoch_seconds,
            "training_supervised_tokens_per_second": 35726 / training_epoch_seconds,
            "epoch_wall_seconds_including_dev_evaluation": time.perf_counter() - self.epoch_start,
            "gpu_telemetry": summarize_telemetry(
                verified.GPU_TELEMETRY.samples[self.telemetry_start :]
            ),
        }
        self.records.append(metrics)
        write_json(OUTPUT / "checkpoints" / f"EXP-002-E{epoch}" / "metrics.json", metrics)
        print(
            json.dumps(
                {
                    "checkpoint": epoch,
                    "step": state.global_step,
                    "loss": validation_loss,
                    "dev_generation": generated,
                },
                ensure_ascii=False,
            ),
            flush=True,
        )
        return control


def summarize_telemetry(samples: list[dict]) -> dict:
    keys = ("utilization_percent", "power_watts", "temperature_c", "memory_used_mib")
    return {
        "sample_count": len(samples),
        **{
            key: {
                "mean": sum(item[key] for item in samples) / len(samples),
                "peak": max(item[key] for item in samples),
            }
            for key in keys
            if samples
        },
    }


class Exp002Trainer(verified.GuardedTrainer):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.accumulation_records: list[dict] = []

    def training_step(self, model, inputs, num_items_in_batch=None):
        local_supervised = int(inputs["labels"].ne(-100).sum().item())
        expected = (
            int(num_items_in_batch.item())
            if torch.is_tensor(num_items_in_batch)
            else num_items_in_batch
        )
        if expected is None:
            raise RuntimeError("Trainer did not provide token count for gradient accumulation")
        self.accumulation_records.append(
            {
                "optimizer_step_index": self.state.global_step,
                "microbatch_supervised_tokens": local_supervised,
                "trainer_accumulation_supervised_tokens": int(expected),
            }
        )
        return super().training_step(model, inputs, num_items_in_batch)


def run() -> dict:
    if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
        raise RuntimeError("Runner must expose only one CUDA device")
    if torch.cuda.get_device_name(0) != "NVIDIA GeForce RTX 3090":
        raise RuntimeError("CUDA device 0 is not the approved RTX 3090")
    if not torch.cuda.is_bf16_supported():
        raise RuntimeError("RTX 3090 BF16 support unavailable")
    for name, digest in verified.REMOTE_CODE_HASHES.items():
        if sha256(verified.SOURCE_SNAPSHOT / name) != digest:
            raise ValueError(f"Pinned remote code checksum mismatch: {name}")
    _, template = load_templates(verified.SNAPSHOT, verified.TEMPLATE_PATCH)
    tokenizer = load_tokenizer(verified.SNAPSHOT)
    train_rows, dev_rows = make_rows(tokenizer, template)
    supervised_tokens = sum(sum(label != -100 for label in row["labels"]) for row in train_rows)
    input_tokens = sum(len(row["input_ids"]) for row in train_rows)

    from transformers import __version__ as transformers_version
    import bitsandbytes
    import peft

    result = {
        "experiment": "EXP-002",
        "status": "RUNNING",
        "model": "XHToken/Spark-X2.6-4B",
        "model_revision": MODEL_REVISION,
        "dataset_sha256": sha256(DATASET),
        "dataset_id": "rmems/execution-verified-repair-trajectories",
        "dataset_revision": "6fbad1985168ec17a0e3ed40c9a2f3a0088bfaa3",
        "license": "Apache-2.0 dataset; MIT upstream TheAlgorithms/Python",
        "split_limitation": "All splits are from TheAlgorithms/Python; function and module isolated only.",
        "split_counts": {"train": 116, "dev": 11, "holdout": 12},
        "train_input_tokens": input_tokens,
        "train_supervised_tokens": supervised_tokens,
        "expected_optimizer_steps_per_epoch": 15,
        "expected_optimizer_steps_total": 45,
        "configuration": {
            "method": "QLoRA NF4 double quantization",
            "compute_dtype": "bfloat16",
            "max_seq_length": MAX_LENGTH,
            "lora_r": 16,
            "lora_alpha": 32,
            "lora_dropout": 0.05,
            "learning_rate": 1e-5,
            "batch_size": 1,
            "gradient_accumulation_steps": ACCUMULATION,
            "epochs": EPOCHS,
            "gradient_checkpointing": True,
            "optimizer": "adamw_8bit",
            "scheduler": "cosine",
            "warmup_ratio": 0.03,
            "seed": SEED,
            "packing": False,
            "max_grad_norm": 0.3,
            "target_modules": TARGETS,
        },
        "versions": {
            "torch": torch.__version__,
            "transformers": transformers_version,
            "peft": peft.__version__,
            "bitsandbytes": bitsandbytes.__version__,
        },
        "gpu": torch.cuda.get_device_name(0),
        "actual_supervised_tokens_per_row": [
            sum(label != -100 for label in row["labels"]) for row in train_rows
        ],
    }
    OUTPUT.mkdir(parents=True, exist_ok=True)
    write_json(OUTPUT / "training-start.json", result)

    model = verified.load_base()
    quantized = [module for module in model.modules() if module.__class__.__name__ == "Linear4bit"]
    if len(quantized) != 216 or any(module.weight.quant_type != "nf4" for module in quantized):
        raise RuntimeError("NF4 quantization validation failed")
    if any(module.compute_dtype != torch.bfloat16 for module in quantized):
        raise RuntimeError("NF4 compute dtype is not BF16")
    model.config.use_cache = False
    model = prepare_model_for_kbit_training(
        model,
        use_gradient_checkpointing=True,
        gradient_checkpointing_kwargs={"use_reentrant": False},
    )
    model = get_peft_model(
        model,
        LoraConfig(
            r=16,
            lora_alpha=32,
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
    if not trainable_count or any(
        parameter.device != torch.device("cuda:0") for _, parameter in trainable
    ):
        raise RuntimeError("Trainable LoRA parameters are not on RTX 3090")
    actual_targets = sorted(
        {name.split(".lora_A.", 1)[0].split(".")[-1] for name, _ in trainable if ".lora_A." in name}
    )
    if actual_targets != sorted(TARGETS):
        raise RuntimeError(f"Unexpected active target modules: {actual_targets}")
    result.update(
        {
            "trainable_parameters": trainable_count,
            "actual_target_modules": actual_targets,
            "target_module_count": sum(".lora_A." in name for name, _ in trainable),
        }
    )
    initial = {name: parameter.detach().cpu().clone() for name, parameter in trainable}

    metrics_callback = verified.StepMetrics()
    epoch_callback = EpochCapture(tokenizer, dev_rows)
    arguments = TrainingArguments(
        output_dir=str(OUTPUT / "trainer-state"),
        num_train_epochs=EPOCHS,
        per_device_train_batch_size=1,
        gradient_accumulation_steps=ACCUMULATION,
        learning_rate=1e-5,
        lr_scheduler_type="cosine",
        warmup_ratio=0.03,
        optim="adamw_8bit",
        bf16=True,
        gradient_checkpointing=True,
        gradient_checkpointing_kwargs={"use_reentrant": False},
        logging_strategy="steps",
        logging_steps=1,
        save_strategy="no",
        report_to="none",
        seed=SEED,
        data_seed=SEED,
        remove_unused_columns=False,
        dataloader_num_workers=0,
        dataloader_pin_memory=False,
        max_grad_norm=0.3,
        use_cpu=False,
    )
    trainer = Exp002Trainer(
        model=model,
        args=arguments,
        train_dataset=verified.RowDataset(train_rows),
        callbacks=[metrics_callback, epoch_callback],
        expected_rows=train_rows,
        pad_token_id=tokenizer.pad_token_id,
    )
    actual_batch = next(iter(trainer.get_train_dataloader()))
    trainer.validate_batch({key: value.to("cuda:0") for key, value in actual_batch.items()})
    result["first_actual_batch"] = trainer.batch_checks[-1]
    result["first_batch_shape"] = list(actual_batch["input_ids"].shape)
    result["first_batch_cuda"] = sorted({str(parameter.device) for parameter in model.parameters()})
    result["optimizer_steps_before_training"] = trainer.state.global_step
    write_json(OUTPUT / "training-preflight.json", result)
    print(
        json.dumps(
            {
                "preflight": result["first_actual_batch"],
                "trainable_parameters": trainable_count,
                "targets": actual_targets,
                "optimizer_steps": trainer.state.global_step,
            },
            ensure_ascii=False,
        ),
        flush=True,
    )

    verified.GPU_TELEMETRY.start()
    started = time.perf_counter()
    try:
        train_result = trainer.train()
    finally:
        verified.GPU_TELEMETRY.stop()
    changed = sum(
        int(not torch.equal(initial[name], parameter.detach().cpu()))
        for name, parameter in trainable
    )
    grouped_steps: dict[int, list[dict]] = {}
    for record in trainer.accumulation_records:
        grouped_steps.setdefault(record["optimizer_step_index"], []).append(record)
    if len(grouped_steps) != 45:
        raise RuntimeError(
            f"Expected token-count records for 45 optimizer steps, got {len(grouped_steps)}"
        )
    for step, records in grouped_steps.items():
        denominators = {record["trainer_accumulation_supervised_tokens"] for record in records}
        if len(denominators) != 1 or sum(
            record["microbatch_supervised_tokens"] for record in records
        ) != next(iter(denominators)):
            raise RuntimeError(
                f"Gradient-accumulation token denominator mismatch at optimizer step {step}"
            )
    result.update(
        {
            "status": "COMPLETED",
            "optimizer_steps": trainer.state.global_step,
            "trainer_log_history": trainer.state.log_history,
            "gradient_norms": metrics_callback.gradient_norms,
            "train_metrics": train_result.metrics,
            "training_wall_seconds": time.perf_counter() - started,
            "changed_trainable_tensors": changed,
            "gpu_telemetry": verified.GPU_TELEMETRY.summary(),
            "epoch_results": epoch_callback.records,
            "actual_batch_checks": trainer.batch_checks,
            "gradient_accumulation_token_counts": [
                {
                    "optimizer_step": step,
                    "microbatches": len(records),
                    "supervised_tokens": sum(
                        record["microbatch_supervised_tokens"] for record in records
                    ),
                    "trainer_denominator": records[0]["trainer_accumulation_supervised_tokens"],
                }
                for step, records in sorted(grouped_steps.items())
            ],
            "peak_allocated_gib": torch.cuda.max_memory_allocated(0) / 2**30,
            "peak_reserved_gib": torch.cuda.max_memory_reserved(0) / 2**30,
        }
    )
    if trainer.state.global_step != 45:
        raise RuntimeError(f"Expected 45 optimizer steps, got {trainer.state.global_step}")
    if len(epoch_callback.records) != EPOCHS or changed == 0:
        raise RuntimeError("Missing epoch checkpoints or adapter parameters did not change")
    if any(parameter.device.type != "cuda" for parameter in model.parameters()):
        raise RuntimeError("Model placement changed away from CUDA")
    write_json(OUTPUT / "training-result.json", result)
    print(
        json.dumps(
            {
                "status": result["status"],
                "steps": result["optimizer_steps"],
                "wall_seconds": result["training_wall_seconds"],
                "peak_allocated_gib": result["peak_allocated_gib"],
                "changed_tensors": changed,
            },
            ensure_ascii=False,
        ),
        flush=True,
    )
    return result


if __name__ == "__main__":
    try:
        run()
    except BaseException as error:
        write_json(
            OUTPUT / "training-failure.json", {"type": type(error).__name__, "error": str(error)}
        )
        raise
