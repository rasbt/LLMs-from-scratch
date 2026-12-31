# Copyright (c) Sebastian Raschka under Apache License 2.0 (see LICENSE.txt).
# Source for "Build a Large Language Model From Scratch"
#   - https://www.manning.com/books/build-a-large-language-model-from-scratch
# Code: https://github.com/rasbt/LLMs-from-scratch

import sys
from pathlib import Path

import pytest
import torch

from llms_from_scratch.utils import import_definitions_from_notebook


@pytest.fixture
def import_notebook_defs():
    nb_dir = Path(__file__).resolve().parents[1]
    if str(nb_dir) not in sys.path:
        sys.path.insert(0, str(nb_dir))

    mod = import_definitions_from_notebook(nb_dir, "qwen3.5-plus-kv-cache.ipynb")
    return mod


@pytest.fixture
def cfg():
    return {
        "vocab_size": 100,
        "context_length": 40,
        "emb_dim": 32,
        "n_heads": 4,
        "n_layers": 4,
        "hidden_dim": 64,
        "head_dim": 8,
        "qk_norm": True,
        "n_kv_groups": 2,
        "rope_base": 1_000_000.0,
        "partial_rotary_factor": 1.0,
        "rms_norm_eps": 1e-6,
        "linear_conv_kernel_dim": 4,
        "linear_key_head_dim": 8,
        "linear_value_head_dim": 16,
        "linear_num_key_heads": 2,
        "linear_num_value_heads": 4,
        "layer_types": ["linear_attention", "linear_attention", "linear_attention", "full_attention"],
        "dtype": torch.float32,
    }


@torch.inference_mode()
@pytest.mark.parametrize("chunks", [[1] * 40, [5] + [1] * 35, [10, 30], [3, 3, 10, 24], [1, 1, 1, 8, 29]])
def test_cached_logits_match_full_forward(cfg, chunks, import_notebook_defs):
    torch.manual_seed(123)
    model = import_notebook_defs.Qwen3_5Model(cfg).eval()
    x = torch.randint(0, cfg["vocab_size"], (2, cfg["context_length"]))
    full = model(x)

    model.reset_kv_cache()
    cache = import_notebook_defs.KVCache(cfg["n_layers"])
    outs, start = [], 0
    for n in chunks:
        outs.append(model(x[:, start:start + n], cache=cache))
        start += n

    torch.testing.assert_close(torch.cat(outs, dim=1), full, rtol=1e-4, atol=1e-4)
