# Copyright (c) Sebastian Raschka under Apache License 2.0 (see LICENSE.txt).
# Source for "Build a Large Language Model From Scratch"
#   - https://www.manning.com/books/build-a-large-language-model-from-scratch
# Code: https://github.com/rasbt/LLMs-from-scratch

# File for internal use (unit tests)

import sys
import types
from pathlib import Path

import pytest
import torch

from llms_from_scratch.utils import import_definitions_from_notebook


@pytest.fixture
def get_gpu_model(monkeypatch):
    # Stub out thop so that the tests don't require the extra package
    thop_stub = types.ModuleType("thop")
    thop_stub.profile = None
    monkeypatch.setitem(sys.modules, "thop", thop_stub)
    return import_definitions_from_notebook(Path(__file__).resolve().parent, "flops-analysis.ipynb").get_gpu_model


@pytest.mark.parametrize(
    ("device_name", "expected"),
    [
        ("NVIDIA H100 PCIe", "H100"),
        ("NVIDIA A100-SXM4-40GB", "A100"),
        ("A100-SXM4-40GB", "A100"),
        ("GRID A100D-80C", "A100"),
        ("NVIDIA A10G", "A10G"),
        ("NVIDIA L4", "L4"),
        ("Tesla T4", "T4"),
        ("NVIDIA GeForce RTX 3080", "RTX_3080"),
        ("NVIDIA GeForce RTX 3090", "RTX_3090"),
        # Different cards that are not in the table
        ("NVIDIA L40S", "Unknown"),
        ("NVIDIA T400 4GB", "Unknown"),
        ("NVIDIA RTX A1000 Laptop GPU", "Unknown"),
        ("NVIDIA Vera Rubin NVL4-280C", "Unknown"),
        ("NVIDIA GeForce RTX 3080 Ti", "Unknown"),
        ("NVIDIA GeForce RTX 3080 Laptop GPU", "Unknown"),
    ],
)
def test_get_gpu_model(get_gpu_model, monkeypatch, device_name, expected):
    flops_per_second = dict.fromkeys(["H100", "L4", "T4", "A10G", "A100", "RTX_3080", "RTX_3090"])
    monkeypatch.setattr(torch.cuda, "get_device_name", lambda device=None: device_name)
    assert get_gpu_model(flops_per_second) == expected


def test_get_gpu_model_with_added_entry(get_gpu_model, monkeypatch):
    # Readers are asked to add their GPU, and some names contain special characters
    model = "RTX Spark N1X (5120-core Blackwell RTX GPU)"
    monkeypatch.setattr(torch.cuda, "get_device_name", lambda device=None: f"NVIDIA {model}")
    assert get_gpu_model({"RTX_3090": None, model: None}) == model
