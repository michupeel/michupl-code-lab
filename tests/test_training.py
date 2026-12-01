import json
from pathlib import Path

import pytest

from michupl_code_lab.training import validate_config, validate_mask

FIXTURES = Path(__file__).resolve().parents[1] / "configs" / "training"


def test_config_records_a_pinned_baseline():
    config = validate_config(FIXTURES / "exp-001.json")
    assert config["model"] == "XHToken/Spark-X2.6-4B"
    assert config["max_seq_length"] == 8192
    assert config["lora_target_modules"] == []


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("model_revision", "main"),
        ("seed", True),
        ("compute_dtype", "float16"),
        ("lora_dropout", 1.0),
        ("learning_rate", float("nan")),
        ("lora_target_modules", ["q_proj", "q_proj"]),
    ],
)
def test_config_rejects_invalid_baseline_settings(tmp_path, field, value):
    config = json.loads((FIXTURES / "exp-001.json").read_text(encoding="utf-8"))
    config[field] = value
    target = tmp_path / "bad.json"
    target.write_text(json.dumps(config), encoding="utf-8")

    with pytest.raises(ValueError, match=field):
        validate_config(target)


def test_mask_counts_only_supervised_tokens():
    assert validate_mask(FIXTURES / "synthetic-mask.json") == {
        "tokens": 7,
        "supervised_tokens": 2,
        "masked_tokens": 5,
    }


@pytest.mark.parametrize(("index", "label"), [(1, 10), (2, -100), (3, 30), (6, 0)])
def test_mask_detects_wrong_training_labels(tmp_path, index, label):
    fixture = json.loads((FIXTURES / "synthetic-mask.json").read_text(encoding="utf-8"))
    fixture["labels"][index] = label
    path = tmp_path / "bad-mask.json"
    path.write_text(json.dumps(fixture), encoding="utf-8")

    with pytest.raises(ValueError, match=f"index {index}"):
        validate_mask(path)
