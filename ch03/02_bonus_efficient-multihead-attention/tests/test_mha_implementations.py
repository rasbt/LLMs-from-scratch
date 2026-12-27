from pathlib import Path
from unittest.mock import Mock
import torch
import pytest


from llms_from_scratch.utils import import_definitions_from_notebook


@pytest.fixture
def import_notebook_defs():
    nb_dir = Path(__file__).resolve().parents[1]
    mod = import_definitions_from_notebook(nb_dir, "mha-implementations.ipynb")
    return mod


def copy_weights(from_mha, to_mha):
    with torch.no_grad():
        to_mha.W_query.copy_(from_mha.W_query.weight.T)
        to_mha.W_key.copy_(from_mha.W_key.weight.T)
        to_mha.W_value.copy_(from_mha.W_value.weight.T)

        to_mha.out_proj.weight.copy_(from_mha.out_proj.weight)
        to_mha.out_proj.bias.copy_(from_mha.out_proj.bias)


@pytest.mark.parametrize(
    "d_in,d_out,batch,seq_len,num_heads,seed",
    [
        (768, 768, 2, 4, 12, 123),  # d_in == d_out
        (768, 1536, 2, 4, 12, 456),  # d_in != d_out
        (1024, 512, 2, 4, 8, 789),   # d_in > d_out
    ],
)
def test_mha_einsum_matches_ch03(d_in, d_out, batch, seq_len, num_heads, seed, import_notebook_defs):
    torch.manual_seed(seed)

    x = torch.randn(batch, seq_len, d_in)

    mha_linear = import_notebook_defs.Ch03_MHA(
        d_in=d_in,
        d_out=d_out,
        context_length=seq_len,
        dropout=0.0,
        num_heads=num_heads,
        qkv_bias=False,
    ).eval()

    mha_einsum = import_notebook_defs.MHAEinsum(
        d_in=d_in,
        d_out=d_out,
        context_length=seq_len,
        dropout=0.0,
        num_heads=num_heads,
        qkv_bias=False,
    ).eval()

    copy_weights(mha_linear, mha_einsum)

    out_linear = mha_linear(x)
    out_einsum = mha_einsum(x)

    assert out_linear.shape == out_einsum.shape == torch.Size([batch, seq_len, d_out])
    assert torch.allclose(out_linear, out_einsum, atol=1e-5)


def test_sdpa_without_flash_does_not_attend_to_future_tokens(import_notebook_defs):
    torch.manual_seed(123)

    model = import_notebook_defs.MHAPyTorchSDPAWithoutFlash(
        d_in=12,
        d_out=12,
        context_length=4,
        dropout=0.0,
        num_heads=3,
        qkv_bias=False,
    ).eval()

    x = torch.randn(1, 4, 12)
    x_with_changed_future = x.clone()
    x_with_changed_future[:, 2:] += 10

    out = model(x)
    out_with_changed_future = model(x_with_changed_future)

    assert torch.allclose(out[:, :2], out_with_changed_future[:, :2], atol=1e-5)


@torch.no_grad()
def test_flex_attention_reuses_causal_masks(monkeypatch, import_notebook_defs):
    flex = pytest.importorskip("torch.nn.attention.flex_attention")
    create_mask = Mock(wraps=flex.create_block_mask)
    # The notebook imports the FlexAttention functions only on CUDA.
    monkeypatch.setattr(import_notebook_defs, "create_block_mask", create_mask, raising=False)
    monkeypatch.setattr(import_notebook_defs, "flex_attention", flex.flex_attention, raising=False)

    model = import_notebook_defs.MHAPyTorchFlexAttention(16, 16, num_heads=2, context_length=16)
    reference = import_notebook_defs.MHAPyTorchScaledDotProduct(16, 16, num_heads=2, context_length=16)
    reference.load_state_dict(model.state_dict())

    for length in (5, 9, 5):
        x = torch.randn(2, length, 16)
        torch.testing.assert_close(model(x), reference(x))

    assert [call.kwargs["Q_LEN"] for call in create_mask.call_args_list] == [5, 9]
