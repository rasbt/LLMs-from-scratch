# Copyright (c) Sebastian Raschka under Apache License 2.0 (see LICENSE.txt).
# Source for "Build a Large Language Model From Scratch"
#   - https://www.manning.com/books/build-a-large-language-model-from-scratch
# Code: https://github.com/rasbt/LLMs-from-scratch

# File for internal use (unit tests)

import importlib.util
import runpy
import sys
import types
from pathlib import Path

import pytest
import torch

THIS_DIR = Path(__file__).resolve().parent


def load_additional_experiments_module(monkeypatch):
    # Stub out gpt_download so that importing the script does not require
    # TensorFlow; the tests below do not download any weights.
    gpt_download_stub = types.ModuleType("gpt_download")
    gpt_download_stub.download_and_load_gpt2 = None
    monkeypatch.setitem(sys.modules, "gpt_download", gpt_download_stub)
    monkeypatch.syspath_prepend(str(THIS_DIR))

    script_path = THIS_DIR / "additional_experiments.py"
    spec = importlib.util.spec_from_file_location("additional_experiments", script_path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def small_cfg():
    return {
        "vocab_size": 50,
        "context_length": 8,
        "emb_dim": 16,
        "n_heads": 2,
        "n_layers": 2,
        "drop_rate": 0.0,
        "qkv_bias": True,
    }


@pytest.mark.parametrize("alternative", [False, True])
def test_replace_linear_with_lora_wraps_all_linear_layers(monkeypatch, alternative):
    module = load_additional_experiments_module(monkeypatch)
    expected_cls = module.LinearWithLoRAMerged if alternative else module.LinearWithLoRA

    torch.manual_seed(123)
    model = module.GPTModel(small_cfg())
    num_linear_layers = sum(isinstance(m, torch.nn.Linear) for m in model.modules())
    module.replace_linear_with_lora(model, rank=2, alpha=2, alternative=alternative)

    lora_layers = [m for m in model.modules()
                   if isinstance(m, (module.LinearWithLoRA, module.LinearWithLoRAMerged))]
    assert len(lora_layers) == num_linear_layers
    assert all(type(m) is expected_cls for m in lora_layers)


def test_ignore_index_argument_reaches_the_loss(monkeypatch, tmp_path):
    load_additional_experiments_module(monkeypatch)
    import previous_chapters

    class TinyGPTModel(previous_chapters.GPTModel):
        def __init__(self, cfg, **kwargs):
            super().__init__({**cfg, "n_heads": 2, "n_layers": 1}, **kwargs)

    used = set()
    cross_entropy = torch.nn.functional.cross_entropy

    def recording_cross_entropy(*args, **kwargs):
        used.add(kwargs["ignore_index"])
        return cross_entropy(*args, **kwargs)

    monkeypatch.setattr(previous_chapters, "GPTModel", TinyGPTModel)
    monkeypatch.setattr(torch.nn.functional, "cross_entropy", recording_cross_entropy)
    monkeypatch.chdir(tmp_path)
    for name in ("train", "validation", "test"):
        Path(f"{name}.csv").write_text("Label,Text\n0,hello\n1,win a prize\n", encoding="utf-8")
    monkeypatch.setattr(sys, "argv", [
        "additional_experiments.py", "--weights", "random", "--trainable_layers", "last_layer",
        "--context_length", "4", "--batch_size", "2", "--num_epochs", "1", "--ignore_index", "50256",
    ])

    runpy.run_path(str(THIS_DIR / "additional_experiments.py"), run_name="__main__")

    assert used == {50256}
