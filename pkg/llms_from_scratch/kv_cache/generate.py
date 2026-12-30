# Copyright (c) Sebastian Raschka under Apache License 2.0 (see LICENSE.txt).
# Source for "Build a Large Language Model From Scratch"
#   - https://www.manning.com/books/build-a-large-language-model-from-scratch
# Code: https://github.com/rasbt/LLMs-from-scratch

import warnings

from ..generate import trim_input_tensor  # noqa: F401
from .utils import KVCache
import torch


def generate_text_simple(model, idx, max_new_tokens, context_size=None, use_cache=True):
    if max_new_tokens == 0:
        return idx

    model.eval()
    ctx_len = context_size or model.cfg["context_length"]

    with torch.no_grad():
        if use_cache:
            cache = KVCache(n_layers=model.cfg["n_layers"])
            model.reset_kv_cache()
            logits = model(idx[:, -ctx_len:], cache=cache)

            for step in range(max_new_tokens):
                next_idx = logits[:, -1].argmax(dim=-1, keepdim=True)
                idx = torch.cat([idx, next_idx], dim=1)
                if step + 1 < max_new_tokens:  # Skips the forward pass after the last token is generated
                    logits = model(next_idx, cache=cache)
        else:
            for _ in range(max_new_tokens):
                logits = model(idx[:, -ctx_len:], cache=None)
                next_idx = logits[:, -1].argmax(dim=-1, keepdim=True)
                idx = torch.cat([idx, next_idx], dim=1)

    return idx


def generate_text_simple_stream(model, token_ids, max_new_tokens, eos_token_id=None, context_size=None):
    # context_size is accepted for backward compatibility and has no effect.
    if context_size is not None:
        warnings.warn(
            "context_size is ignored by this streaming generator. Prompts are not "
            "truncated; the model's configured context limit still applies.",
            stacklevel=2,
        )

    if max_new_tokens == 0:
        return

    model.eval()

    with torch.no_grad():
        cache = KVCache(n_layers=model.cfg["n_layers"])
        model.reset_kv_cache()

        # Prime the cache with the initial context
        logits = model(token_ids, cache=cache)

    for step in range(max_new_tokens):
        next_token = torch.argmax(logits[:, -1], dim=-1, keepdim=True)

        if eos_token_id is not None and torch.all(next_token == eos_token_id):
            break

        # Keep yield outside torch.no_grad() so the caller's gradient mode stays unchanged.
        yield next_token

        # Feed only the new token to the model; cache handles history
        if step + 1 < max_new_tokens:  # Skips the forward pass after the last token is generated
            with torch.no_grad():
                logits = model(next_token, cache=cache)
