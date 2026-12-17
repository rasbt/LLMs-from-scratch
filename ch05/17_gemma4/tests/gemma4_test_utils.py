# Copyright (c) Sebastian Raschka under Apache License 2.0 (see LICENSE.txt).
# Source for "Build a Large Language Model From Scratch"
#   - https://www.manning.com/books/build-a-large-language-model-from-scratch
# Code: https://github.com/rasbt/LLMs-from-scratch

import torch


def add_unused_shared_kv_weights(model, hf_state):
    # Transformers omits the unused K/V weights in shared layers, but the
    # official checkpoints include them and the notebook loader expects them.
    hf_state = dict(hf_state)
    for layer_idx, block in enumerate(model.blocks):
        if block.att.is_kv_shared_layer:
            for name in ("k_proj", "v_proj", "k_norm"):
                key = f"model.layers.{layer_idx}.self_attn.{name}.weight"
                if key not in hf_state:
                    hf_state[key] = getattr(block.att, name).weight.detach().clone()
    return hf_state


def register_scaled_embedding_hook(model, traces):
    # Transformers scales inside the embedding layer. The notebook scales its output.
    scale = model.cfg["emb_dim"] ** 0.5

    def _record(_, __, output):
        traces["embedding"] = (output * scale).detach().to(torch.float32).cpu()

    return model.tok_emb.register_forward_hook(_record)
