# Copyright (c) Sebastian Raschka under Apache License 2.0 (see LICENSE.txt).
# Source for "Build a Large Language Model From Scratch"
#   - https://www.manning.com/books/build-a-large-language-model-from-scratch
# Code: https://github.com/rasbt/LLMs-from-scratch

# File for internal use (unit tests)

from pathlib import Path

import pytest
import torch

from llms_from_scratch.utils import import_definitions_from_notebook


GPT_CONFIG = {
    "vocab_size": 50,
    "context_length": 16,
    "emb_dim": 32,
    "n_heads": 4,
    "n_layers": 2,
    "drop_rate": 0.0,
    "qkv_bias": True,
}


@pytest.mark.parametrize("load_fn_name", ["load_sequentially_with_meta", "load_individual_weights"])
def test_meta_device_loading_matches_saved_model(load_fn_name, monkeypatch, tmp_path):
    nb = import_definitions_from_notebook(Path(__file__).resolve().parent, "memory-efficient-state-dict.ipynb")

    torch.manual_seed(123)
    saved_model = nb.GPTModel(GPT_CONFIG)
    saved_model.eval()

    # Save the weights in the two formats the notebook uses
    monkeypatch.chdir(tmp_path)
    torch.save(saved_model.state_dict(), "model.pth")
    Path("model_parameters").mkdir()
    for name, param in saved_model.state_dict().items():
        torch.save(param, f"model_parameters/{name}.pt")

    # The notebook functions don't return the model, so we record it here
    loaded_models = []

    class RecordedGPTModel(nb.GPTModel):
        def to_empty(self, *args, **kwargs):
            model = super().to_empty(*args, **kwargs)
            # The memory is uninitialized; use nan so that missing values are always noticed
            for tensor in model.state_dict().values():
                tensor.fill_(torch.nan)
            loaded_models.append(model)
            return model

    nb.GPTModel = RecordedGPTModel
    nb.BASE_CONFIG = GPT_CONFIG
    nb.device = torch.device("cpu")

    getattr(nb, load_fn_name)()
    loaded_model, = loaded_models
    loaded_model.eval()

    # Includes the causal mask, which is a buffer and not a parameter
    loaded_state_dict = loaded_model.state_dict()
    for name, param in saved_model.state_dict().items():
        assert torch.equal(loaded_state_dict[name], param), f"{name} was not loaded"

    token_ids = torch.tensor([[1, 2, 3, 4]])
    with torch.no_grad():
        assert torch.allclose(loaded_model(token_ids), saved_model(token_ids))
