# Copyright (c) Sebastian Raschka under Apache License 2.0 (see LICENSE.txt).
# Source for "Build a Large Language Model From Scratch"
#   - https://www.manning.com/books/build-a-large-language-model-from-scratch
# Code: https://github.com/rasbt/LLMs-from-scratch

import importlib
import sys
import types
from contextlib import contextmanager
from pathlib import Path

import pytest
import torch

from gemma4_test_utils import add_unused_shared_kv_weights
from llms_from_scratch.utils import import_definitions_from_notebook


def get_tiny_test_config(dtype=torch.float32):
    return {
        "vocab_size": 257,
        "vocab_size_per_layer_input": 257,
        "context_length": 64,
        "emb_dim": 32,
        "n_heads": 4,
        "n_layers": 3,
        "hidden_dim": 64,
        "head_dim": 8,
        "global_head_dim": 12,
        "qk_norm": True,
        "n_kv_heads": 2,
        "n_kv_groups": 2,
        "num_global_kv_heads": None,
        "rope_local_base": 10_000.0,
        "rope_global_base": 1_000_000.0,
        "rope_global_type": "proportional",
        "rope_global_partial_rotary_factor": 0.25,
        "sliding_window": 4,
        "layer_types": ["sliding_attention", "full_attention", "full_attention"],
        "dtype": dtype,
        "query_pre_attn_scalar": 1.0,
        "hidden_size_per_layer_input": 8,
        "num_kv_shared_layers": 1,
        "use_double_wide_mlp": True,
        "attention_k_eq_v": False,
        "final_logit_softcap": 30.0,
        "tie_word_embeddings": False,
        "layer_norm_eps": 1e-6,
        "pad_token_id": 0,
    }


@pytest.fixture
def import_notebook_defs():
    nb_dir = Path(__file__).resolve().parents[1]
    mod = import_definitions_from_notebook(nb_dir, "standalone-gemma4.ipynb")
    return mod


@pytest.fixture
def dummy_input():
    torch.manual_seed(123)
    return torch.randint(0, 100, (1, 8))


@pytest.fixture
def dummy_cfg_base():
    return get_tiny_test_config(dtype=torch.float32)


def get_tiny_kv_shared_sliding_config(dtype=torch.float32):
    # Like the tiny config above, but a sliding-window layer is also KV-shared, and the
    # test prompts below are longer than the sliding window
    cfg = get_tiny_test_config(dtype=dtype)
    cfg["n_layers"] = 4
    cfg["layer_types"] = ["sliding_attention", "full_attention", "sliding_attention", "full_attention"]
    cfg["num_kv_shared_layers"] = 2
    return cfg


@contextmanager
def gemma4_transformers_module():
    transformers = None
    try:
        transformers = importlib.import_module("transformers")
    except Exception:
        pass
    if hasattr(transformers, "Gemma4ForCausalLM") and hasattr(transformers, "Gemma4TextConfig"):
        # Yield outside of the try block so that failures in the test are not turned into skips
        yield transformers
        return

    repo_root = Path(__file__).resolve().parents[3]
    transformers_src = repo_root / "temp" / "gemma-4" / "transformers-main" / "src"
    if not transformers_src.exists():
        pytest.skip("Local Gemma 4 Transformers source not found")

    saved_path = list(sys.path)
    saved_modules = {
        name: module
        for name, module in list(sys.modules.items())
        if name == "transformers" or name.startswith("transformers.")
    }

    for name in list(saved_modules):
        sys.modules.pop(name, None)

    sys.path.insert(0, str(transformers_src))
    dummy_dep_module = types.ModuleType("transformers.dependency_versions_check")
    dummy_dep_module.dep_version_check = lambda *args, **kwargs: None
    sys.modules["transformers.dependency_versions_check"] = dummy_dep_module

    try:
        transformers = importlib.import_module("transformers")
        if not hasattr(transformers, "Gemma4ForCausalLM") or not hasattr(transformers, "Gemma4TextConfig"):
            pytest.skip("Gemma 4 is unavailable in the current Transformers environment")
        yield transformers
    finally:
        for name in list(sys.modules):
            if name == "transformers" or name.startswith("transformers."):
                sys.modules.pop(name, None)
        sys.modules.update(saved_modules)
        sys.path[:] = saved_path


@torch.inference_mode()
def test_dummy_gemma4_forward(dummy_cfg_base, dummy_input, import_notebook_defs):
    torch.manual_seed(123)
    model = import_notebook_defs.Gemma4DenseModel(dummy_cfg_base)
    out = model(dummy_input)
    assert out.shape == (1, dummy_input.size(1), dummy_cfg_base["vocab_size"])


@torch.inference_mode()
def test_dummy_gemma4_forward_without_explicit_n_kv_groups(dummy_cfg_base, dummy_input, import_notebook_defs):
    torch.manual_seed(123)
    cfg = dict(dummy_cfg_base)
    cfg.pop("n_kv_groups")
    cfg.pop("qk_norm")
    cfg.pop("query_pre_attn_scalar")
    model = import_notebook_defs.Gemma4DenseModel(cfg)
    out = model(dummy_input)
    assert out.shape == (1, dummy_input.size(1), cfg["vocab_size"])


@pytest.mark.parametrize(
    ("model_size", "expected"),
    [
        (
            "E2B",
            {
                "emb_dim": 1536,
                "hidden_dim": 6144,
                "n_layers": 35,
                "n_kv_heads": 1,
                "global_head_dim": 512,
                "num_kv_shared_layers": 20,
                "use_double_wide_mlp": True,
                "full_attention_layers": 7,
            },
        ),
        (
            "E4B",
            {
                "emb_dim": 2560,
                "hidden_dim": 10240,
                "n_layers": 42,
                "n_kv_heads": 2,
                "global_head_dim": 512,
                "num_kv_shared_layers": 18,
                "use_double_wide_mlp": False,
                "full_attention_layers": 7,
            },
        ),
    ],
)
def test_gemma4_named_configs(import_notebook_defs, model_size, expected):
    cfg = import_notebook_defs.get_gemma4_dense_config(model_size, dtype=torch.float32)
    for key, value in expected.items():
        if key == "full_attention_layers":
            assert cfg["layer_types"].count("full_attention") == value
        else:
            assert cfg[key] == value
    assert len(cfg["layer_types"]) == cfg["n_layers"]
    assert cfg["layer_types"][-1] == "full_attention"


@torch.inference_mode()
def test_gemma4_generation_helper_runs(dummy_cfg_base, dummy_input, import_notebook_defs):
    torch.manual_seed(123)
    model = import_notebook_defs.Gemma4DenseModel(dummy_cfg_base)
    token_ids = dummy_input[:, :4]

    generated = list(
        import_notebook_defs.generate_text_basic_stream(
            model=model,
            token_ids=token_ids,
            max_new_tokens=3,
            eos_token_id=None,
        )
    )

    assert len(generated) == 3
    for token in generated:
        assert token.shape == (1, 1)
        assert 0 <= int(token.item()) < dummy_cfg_base["vocab_size"]


@pytest.mark.parametrize("nb_name", ["standalone-gemma4.ipynb", "standalone-gemma4-plus-kvcache.ipynb"])
def test_gemma4_chat_template_uses_turn_start_token(tmp_path, nb_name):
    tokenizers = pytest.importorskip("tokenizers")

    # Tiny stand-in for the Gemma 4 tokenizer.json with the same special-token ids
    specials = ["<pad>", "<eos>", "<bos>", "<|turn>", "<turn|>"]
    ids = {"<pad>": 0, "<eos>": 1, "<bos>": 2, "<|turn>": 105, "<turn|>": 106}
    vocab = {**ids, "[UNK]": 3, "user": 4, "model": 5, "Hi": 6, "Hello": 7, "\n": 8}
    tok = tokenizers.Tokenizer(tokenizers.models.WordLevel(vocab, unk_token="[UNK]"))
    tok.pre_tokenizer = tokenizers.pre_tokenizers.Split("\n", behavior="isolated")
    tok.add_special_tokens(specials)
    tok_path = tmp_path / "tokenizer.json"
    tok.save(str(tok_path))

    nb_dir = Path(__file__).resolve().parents[1]
    mod = import_definitions_from_notebook(nb_dir, nb_name)
    tokenizer = mod.GemmaTokenizer(str(tok_path))

    messages = [
        {"role": "user", "content": "Hi"},
        {"role": "assistant", "content": "Hello"},
        {"role": "user", "content": "Hi"},
    ]
    text = tokenizer.apply_chat_template(messages, add_generation_prompt=True)
    # Matches the official Gemma 4 chat template: turns open with <|turn> and close with <turn|>
    assert text == (
        "<bos><|turn>user\nHi<turn|>\n"
        "<|turn>model\nHello<turn|>\n"
        "<|turn>user\nHi<turn|>\n"
        "<|turn>model\n"
    )

    token_ids = tokenizer.apply_chat_template(messages[:1], tokenize=True, add_generation_prompt=True)
    assert token_ids == [2, 105, 4, 8, 6, 106, 8, 105, 5, 8]
    assert tokenizer.turn_token_id == 106


@torch.inference_mode()
def test_gemma4_equivalence_with_transformers(import_notebook_defs):
    with gemma4_transformers_module() as transformers:
        cfg = get_tiny_test_config(dtype=torch.float32)
        model = import_notebook_defs.Gemma4DenseModel(cfg)

        hf_cfg = transformers.Gemma4TextConfig(
            vocab_size=cfg["vocab_size"],
            vocab_size_per_layer_input=cfg["vocab_size_per_layer_input"],
            hidden_size=cfg["emb_dim"],
            intermediate_size=cfg["hidden_dim"],
            num_hidden_layers=cfg["n_layers"],
            num_attention_heads=cfg["n_heads"],
            num_key_value_heads=cfg["n_kv_heads"],
            num_global_key_value_heads=cfg["num_global_kv_heads"],
            head_dim=cfg["head_dim"],
            global_head_dim=cfg["global_head_dim"],
            max_position_embeddings=cfg["context_length"],
            sliding_window=cfg["sliding_window"],
            layer_types=cfg["layer_types"],
            hidden_size_per_layer_input=cfg["hidden_size_per_layer_input"],
            num_kv_shared_layers=cfg["num_kv_shared_layers"],
            use_double_wide_mlp=cfg["use_double_wide_mlp"],
            attention_k_eq_v=cfg["attention_k_eq_v"],
            final_logit_softcapping=cfg["final_logit_softcap"],
            hidden_activation="gelu_pytorch_tanh",
            tie_word_embeddings=cfg["tie_word_embeddings"],
            rms_norm_eps=cfg["layer_norm_eps"],
            attention_bias=False,
            attention_dropout=0.0,
            rope_parameters={
                "sliding_attention": {
                    "rope_type": "default",
                    "rope_theta": cfg["rope_local_base"],
                },
                "full_attention": {
                    "rope_type": cfg["rope_global_type"],
                    "rope_theta": cfg["rope_global_base"],
                    "partial_rotary_factor": cfg["rope_global_partial_rotary_factor"],
                },
            },
            attn_implementation="eager",
            torch_dtype=torch.float32,
        )
        hf_model = transformers.Gemma4ForCausalLM(hf_cfg)

        hf_state = add_unused_shared_kv_weights(model, hf_model.state_dict())
        import_notebook_defs.load_weights_into_gemma4_dense(model, cfg, hf_state)

        x = torch.randint(0, cfg["vocab_size"], (2, cfg["context_length"]), dtype=torch.long)
        ours_logits = model(x)
        theirs_logits = hf_model(x, use_cache=False).logits
        torch.testing.assert_close(ours_logits, theirs_logits, rtol=1e-5, atol=1e-5)


def test_gemma4_kvcache_masks_only_store_new_rows():
    nb_dir = Path(__file__).resolve().parents[1]
    kv_defs = import_definitions_from_notebook(nb_dir, "standalone-gemma4-plus-kvcache.ipynb")
    model = kv_defs.Gemma4DenseModel(get_tiny_kv_shared_sliding_config())

    # Three more tokens after a prefill longer than the sliding window.
    masks = model._create_masks(cur_len=3, device="cpu", pos_start=10, pos_end=13)
    for mask in masks:
        assert mask.shape == (3, 13)
        # A slice of a square mask has the right shape but retains all 13 rows.
        assert mask.untyped_storage().nbytes() == mask.numel() * mask.element_size()


@torch.inference_mode()
@pytest.mark.parametrize("chunk_size", [1, 3])
def test_gemma4_kvcache_matches_non_cached_model(chunk_size):
    nb_dir = Path(__file__).resolve().parents[1]
    ref_defs = import_definitions_from_notebook(nb_dir, "standalone-gemma4.ipynb")
    kv_defs = import_definitions_from_notebook(nb_dir, "standalone-gemma4-plus-kvcache.ipynb")

    cfg = get_tiny_kv_shared_sliding_config()
    torch.manual_seed(123)
    ref_model = ref_defs.Gemma4DenseModel(cfg).eval()
    kv_model = kv_defs.Gemma4DenseModel(cfg).eval()
    kv_model.load_state_dict(ref_model.state_dict())

    x = torch.randint(1, cfg["vocab_size"], (2, 16), dtype=torch.long)
    expected = ref_model(x)

    torch.testing.assert_close(kv_model(x), expected, rtol=1e-5, atol=1e-5)

    # Prefill (longer than the sliding window) plus single- or multi-token decoding
    cache = kv_defs.KVCache(n_layers=cfg["n_layers"])
    kv_model.reset_kv_cache()
    cached_logits = [kv_model(x[:, :10], cache=cache)]
    for i in range(10, x.size(1), chunk_size):
        cached_logits.append(kv_model(x[:, i:i + chunk_size], cache=cache))
    torch.testing.assert_close(torch.cat(cached_logits, dim=1), expected, rtol=1e-5, atol=1e-5)


@torch.inference_mode()
@pytest.mark.parametrize("nb_name", ["standalone-gemma4.ipynb", "standalone-gemma4-plus-kvcache.ipynb"])
def test_gemma4_kv_sharing_equivalence_with_transformers(nb_name):
    with gemma4_transformers_module() as transformers:
        cfg = get_tiny_kv_shared_sliding_config()
        nb_defs = import_definitions_from_notebook(Path(__file__).resolve().parents[1], nb_name)
        model = nb_defs.Gemma4DenseModel(cfg).eval()

        hf_cfg = transformers.Gemma4TextConfig(
            vocab_size=cfg["vocab_size"],
            vocab_size_per_layer_input=cfg["vocab_size_per_layer_input"],
            hidden_size=cfg["emb_dim"],
            intermediate_size=cfg["hidden_dim"],
            num_hidden_layers=cfg["n_layers"],
            num_attention_heads=cfg["n_heads"],
            num_key_value_heads=cfg["n_kv_heads"],
            num_global_key_value_heads=cfg["num_global_kv_heads"],
            head_dim=cfg["head_dim"],
            global_head_dim=cfg["global_head_dim"],
            max_position_embeddings=cfg["context_length"],
            sliding_window=cfg["sliding_window"],
            layer_types=cfg["layer_types"],
            hidden_size_per_layer_input=cfg["hidden_size_per_layer_input"],
            num_kv_shared_layers=cfg["num_kv_shared_layers"],
            use_double_wide_mlp=cfg["use_double_wide_mlp"],
            attention_k_eq_v=cfg["attention_k_eq_v"],
            final_logit_softcapping=cfg["final_logit_softcap"],
            hidden_activation="gelu_pytorch_tanh",
            tie_word_embeddings=cfg["tie_word_embeddings"],
            rms_norm_eps=cfg["layer_norm_eps"],
            attention_bias=False,
            attention_dropout=0.0,
            rope_parameters={
                "sliding_attention": {
                    "rope_type": "default",
                    "rope_theta": cfg["rope_local_base"],
                },
                "full_attention": {
                    "rope_type": cfg["rope_global_type"],
                    "rope_theta": cfg["rope_global_base"],
                    "partial_rotary_factor": cfg["rope_global_partial_rotary_factor"],
                },
            },
            attn_implementation="eager",
            torch_dtype=torch.float32,
        )
        hf_model = transformers.Gemma4ForCausalLM(hf_cfg).eval()
        hf_state = add_unused_shared_kv_weights(model, hf_model.state_dict())
        nb_defs.load_weights_into_gemma4_dense(model, cfg, hf_state)

        x = torch.randint(1, cfg["vocab_size"], (2, 16), dtype=torch.long)
        theirs_logits = hf_model(x, use_cache=False).logits
        torch.testing.assert_close(model(x), theirs_logits, rtol=1e-5, atol=1e-5)

        if hasattr(nb_defs, "KVCache"):
            cache = nb_defs.KVCache(n_layers=cfg["n_layers"])
            model.reset_kv_cache()
            cached_logits = [model(x[:, :10], cache=cache)]
            for i in range(10, x.size(1)):
                cached_logits.append(model(x[:, i:i + 1], cache=cache))
            torch.testing.assert_close(torch.cat(cached_logits, dim=1), theirs_logits, rtol=1e-5, atol=1e-5)


def test_gemma4_only_fills_missing_kv_weights_in_shared_layers(import_notebook_defs):
    cfg = get_tiny_kv_shared_sliding_config()
    model = import_notebook_defs.Gemma4DenseModel(cfg)
    key = "model.layers.2.self_attn.k_proj.weight"
    supplied = torch.ones_like(model.blocks[2].att.k_proj.weight)

    state = add_unused_shared_kv_weights(model, {key: supplied})

    # Preserve checkpoint weights and leave missing source-layer weights for the loader to flag.
    torch.testing.assert_close(state[key], supplied)
    assert "model.layers.2.self_attn.v_proj.weight" in state
    assert "model.layers.0.self_attn.v_proj.weight" not in state


@torch.inference_mode()
@pytest.mark.parametrize("size", ["e2b", "e4b"])
def test_gemma4_layer_debugger_matches_transformers(size, import_notebook_defs, dummy_input):
    with gemma4_transformers_module():
        debugger = importlib.import_module(f"test_{size}.gemma4_{size}_layer_debugger")
        cfg = get_tiny_kv_shared_sliding_config()
        ours, hf_model = debugger.build_gemma4_pair(import_notebook_defs, cfg)
        differences = debugger.layerwise_differences(ours, hf_model, dummy_input)

        # Check the scaled embeddings and each shared layer, even when the final logits agree.
        expected = {"embedding", "final_norm", "logits"}
        expected.update(f"block_{i}" for i in range(cfg["n_layers"]))
        assert {diff["name"] for diff in differences} == expected
        assert all(diff["status"] == "ok" for diff in differences), debugger.format_report(differences)


@torch.inference_mode()
def test_gemma4_loader_supports_multimodal_checkpoint_prefix(import_notebook_defs):
    with gemma4_transformers_module() as transformers:
        cfg = get_tiny_test_config(dtype=torch.float32)
        cfg["tie_word_embeddings"] = True
        model = import_notebook_defs.Gemma4DenseModel(cfg)

        hf_cfg = transformers.Gemma4TextConfig(
            vocab_size=cfg["vocab_size"],
            vocab_size_per_layer_input=cfg["vocab_size_per_layer_input"],
            hidden_size=cfg["emb_dim"],
            intermediate_size=cfg["hidden_dim"],
            num_hidden_layers=cfg["n_layers"],
            num_attention_heads=cfg["n_heads"],
            num_key_value_heads=cfg["n_kv_heads"],
            num_global_key_value_heads=cfg["num_global_kv_heads"],
            head_dim=cfg["head_dim"],
            global_head_dim=cfg["global_head_dim"],
            max_position_embeddings=cfg["context_length"],
            sliding_window=cfg["sliding_window"],
            layer_types=cfg["layer_types"],
            hidden_size_per_layer_input=cfg["hidden_size_per_layer_input"],
            num_kv_shared_layers=cfg["num_kv_shared_layers"],
            use_double_wide_mlp=cfg["use_double_wide_mlp"],
            attention_k_eq_v=cfg["attention_k_eq_v"],
            final_logit_softcapping=cfg["final_logit_softcap"],
            hidden_activation="gelu_pytorch_tanh",
            tie_word_embeddings=cfg["tie_word_embeddings"],
            rms_norm_eps=cfg["layer_norm_eps"],
            attention_bias=False,
            attention_dropout=0.0,
            rope_parameters={
                "sliding_attention": {
                    "rope_type": "default",
                    "rope_theta": cfg["rope_local_base"],
                },
                "full_attention": {
                    "rope_type": cfg["rope_global_type"],
                    "rope_theta": cfg["rope_global_base"],
                    "partial_rotary_factor": cfg["rope_global_partial_rotary_factor"],
                },
            },
            attn_implementation="eager",
            torch_dtype=torch.float32,
        )
        hf_model = transformers.Gemma4ForCausalLM(hf_cfg)

        prefixed_state = {}
        for key, value in add_unused_shared_kv_weights(model, hf_model.state_dict()).items():
            if key.startswith("model."):
                prefixed_state[f"model.language_model.{key[len('model.') :]}"] = value

        num_loaded = import_notebook_defs.load_weights_into_gemma4_dense(model, cfg, prefixed_state)
        assert num_loaded > 0

        x = torch.randint(0, cfg["vocab_size"], (2, cfg["context_length"]), dtype=torch.long)
        ours_logits = model(x)
        theirs_logits = hf_model(x, use_cache=False).logits
        torch.testing.assert_close(ours_logits, theirs_logits, rtol=1e-5, atol=1e-5)


@torch.inference_mode()
def test_gemma4_pretrained_e2b_it_checkpoint_generates_coherent_text():
    checkpoint_dir = Path(__file__).resolve().parents[1] / "gemma-4-E2B-it"
    weights_path = checkpoint_dir / "model.safetensors"
    tokenizer_path = checkpoint_dir / "tokenizer.json"

    if not weights_path.exists() or not tokenizer_path.exists():
        pytest.skip("Local Gemma 4 E2B-it checkpoint not found")

    from safetensors.torch import load_file
    from tokenizers import Tokenizer

    notebook_dir = Path(__file__).resolve().parents[1]
    root_notebook_defs = import_definitions_from_notebook(notebook_dir, "standalone-gemma4.ipynb")

    cfg = root_notebook_defs.get_gemma4_dense_config("E2B", dtype=torch.float32)
    model = root_notebook_defs.Gemma4DenseModel(cfg)
    num_loaded = root_notebook_defs.load_weights_into_gemma4_dense(model, cfg, load_file(weights_path))
    assert num_loaded == 601

    tokenizer = Tokenizer.from_file(str(tokenizer_path))
    if hasattr(tokenizer, "compile"):
        tokenizer = tokenizer.compile()
    prompt = "<bos><|turn>user\nWhat is the capital of France?<turn|>\n<|turn>model\n"
    token_ids = torch.tensor([tokenizer.encode(prompt).ids], dtype=torch.long)

    generated = []
    for token in root_notebook_defs.generate_text_basic_stream(
        model=model,
        token_ids=token_ids,
        max_new_tokens=8,
        eos_token_id=tokenizer.token_to_id("<turn|>"),
    ):
        generated.append(int(token.item()))

    response = tokenizer.decode(generated, skip_special_tokens=True)
    assert response == "The capital of France is **Paris**."


@torch.inference_mode()
def test_gemma4_plus_kvcache_pretrained_e2b_it_checkpoint_generates_coherent_text():
    checkpoint_dir = Path(__file__).resolve().parents[1] / "gemma-4-E2B-it"
    weights_path = checkpoint_dir / "model.safetensors"
    tokenizer_path = checkpoint_dir / "tokenizer.json"

    if not weights_path.exists() or not tokenizer_path.exists():
        pytest.skip("Local Gemma 4 E2B-it checkpoint not found")

    from safetensors.torch import load_file
    from tokenizers import Tokenizer

    notebook_dir = Path(__file__).resolve().parents[1]
    kv_notebook_defs = import_definitions_from_notebook(notebook_dir, "standalone-gemma4-plus-kvcache.ipynb")

    cfg = kv_notebook_defs.get_gemma4_dense_config("E2B", dtype=torch.float32)
    model = kv_notebook_defs.Gemma4DenseModel(cfg)
    num_loaded = kv_notebook_defs.load_weights_into_gemma4_dense(model, cfg, load_file(weights_path))
    assert num_loaded == 601

    tokenizer = Tokenizer.from_file(str(tokenizer_path))
    if hasattr(tokenizer, "compile"):
        tokenizer = tokenizer.compile()
    prompt = "<bos><|turn>user\nWhat is the capital of France?<turn|>\n<|turn>model\n"
    token_ids = torch.tensor([tokenizer.encode(prompt).ids], dtype=torch.long)

    generated = []
    for token in kv_notebook_defs.generate_text_basic_stream(
        model=model,
        token_ids=token_ids,
        max_new_tokens=8,
        eos_token_id=tokenizer.token_to_id("<turn|>"),
    ):
        generated.append(int(token.item()))

    response = tokenizer.decode(generated, skip_special_tokens=True)
    assert response == "The capital of France is **Paris**."
