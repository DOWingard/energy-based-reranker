"""Tests for the cross-encoder EBM scorer and its aux heads. All on the tiny
random-init encoder, CPU only.
"""

import pytest
import torch
from transformers import BertConfig

from src.model import CrossEncoderEBM, encode_pair


def _tiny_config(vocab_size):
    cfg = BertConfig(
        hidden_size=32,
        num_hidden_layers=2,
        num_attention_heads=2,
        intermediate_size=64,
        vocab_size=vocab_size,
        max_position_embeddings=64,
        type_vocab_size=2,
        pad_token_id=0,
    )
    cfg.num_labels = 1
    return cfg


def _build(aux_head, tiny_vocab_size, seed=0):
    from src.seeding import seed_everything

    seed_everything(seed)
    return CrossEncoderEBM(backbone="tiny", max_len=32, aux_head=aux_head,
                           config=_tiny_config(tiny_vocab_size))


@pytest.mark.cpu
def test_score_shape(tiny_tokenizer, tiny_vocab_size):
    model = _build("none", tiny_vocab_size)
    enc = encode_pair(tiny_tokenizer, ["the cat", "red mat"], ["the mat", "the cat sat"], max_len=32)
    s = model.score(**enc)
    assert s.shape == (2,)
    assert torch.isfinite(s).all()


@pytest.mark.cpu
def test_encode_pair_format(tiny_tokenizer):
    enc = encode_pair(tiny_tokenizer, ["cat"], ["the mat sat on the cat"], max_len=10)
    tt = enc["token_type_ids"][0].tolist()
    # token_type 0 over [CLS] query [SEP], then 1 over doc segment.
    assert tt[0] == 0  # CLS belongs to the first (query) segment
    assert 0 in tt and 1 in tt
    # the first 0->1 transition then no return to 0 (query precedes doc)
    first_one = tt.index(1)
    assert all(v == 1 for v in tt[first_one:])


@pytest.mark.cpu
def test_encode_pair_truncates_doc_not_query(tiny_tokenizer):
    long_doc = " ".join(["mat"] * 50)
    enc = encode_pair(tiny_tokenizer, ["the cat sat"], [long_doc], max_len=12)
    ids = enc["input_ids"][0]
    tt = enc["token_type_ids"][0]
    # query tokens (segment 0) survive truncation; doc side is the one cut.
    assert (tt == 0).sum() >= 3  # CLS + at least the query words + SEP
    assert ids.shape[0] == 12


@pytest.mark.cpu
def test_encode_pair_handles_overlong_query(tiny_tokenizer):
    # Some BEIR queries (e.g. arguana argument passages) exceed max_len on their
    # own. The fast tokenizer raises under truncation="only_second" because there
    # is no doc room left to truncate; encoding must instead clamp to max_len
    # without crashing so the whole headline subset can be reranked.
    long_query = " ".join(["cat"] * 60)
    enc = encode_pair(tiny_tokenizer, [long_query], ["the mat"], max_len=16)
    assert enc["input_ids"].shape == (1, 16)
    assert torch.isfinite(enc["input_ids"].float()).all()


@pytest.mark.cpu
def test_aux_none_returns_none(tiny_tokenizer, tiny_vocab_size):
    model = _build("none", tiny_vocab_size)
    assert model.has_aux is False
    enc = encode_pair(tiny_tokenizer, ["cat"], ["mat"], max_len=16)
    out = model.aux(enc["input_ids"], enc["attention_mask"])
    assert out is None


@pytest.mark.cpu
@pytest.mark.parametrize("head", ["constant", "linear", "mlp"])
def test_aux_head_shapes(tiny_tokenizer, tiny_vocab_size, head):
    model = _build(head, tiny_vocab_size)
    assert model.has_aux is True
    q_enc = tiny_tokenizer(["the cat", "red mat", "quantum physics"],
                           truncation=True, max_length=16, padding=True, return_tensors="pt")
    out = model.aux(q_enc["input_ids"], q_enc["attention_mask"])
    assert out.shape == (3,)
    assert torch.isfinite(out).all()


@pytest.mark.cpu
def test_constant_head_is_query_independent(tiny_tokenizer, tiny_vocab_size):
    model = _build("constant", tiny_vocab_size)
    q_enc = tiny_tokenizer(["the cat", "quantum physics", "red mat"],
                           truncation=True, max_length=16, padding=True, return_tensors="pt")
    out = model.aux(q_enc["input_ids"], q_enc["attention_mask"])
    # constant head: same scalar for every query regardless of input.
    assert torch.allclose(out, out[0].expand_as(out))


@pytest.mark.cpu
def test_linear_head_is_query_dependent(tiny_tokenizer, tiny_vocab_size):
    model = _build("linear", tiny_vocab_size)
    q_enc = tiny_tokenizer(["the cat sat on mat", "quantum physics mechanics"],
                           truncation=True, max_length=16, padding=True, return_tensors="pt")
    out = model.aux(q_enc["input_ids"], q_enc["attention_mask"])
    # distinct queries -> distinct aux values (head reads the encoding).
    assert not torch.allclose(out[0], out[1])


@pytest.mark.cpu
def test_same_seed_same_init(tiny_vocab_size):
    a = _build("linear", tiny_vocab_size, seed=3)
    b = _build("linear", tiny_vocab_size, seed=3)
    for (na, pa), (nb, pb) in zip(a.named_parameters(), b.named_parameters()):
        assert na == nb
        assert torch.equal(pa, pb)


@pytest.mark.cpu
def test_score_grad_flows(tiny_tokenizer, tiny_vocab_size):
    model = _build("none", tiny_vocab_size)
    enc = encode_pair(tiny_tokenizer, ["the cat"], ["the mat"], max_len=16)
    s = model.score(**enc)
    s.sum().backward()
    grads = [p.grad for p in model.parameters() if p.requires_grad]
    assert all(g is not None for g in grads)
    # at least one encoder param received a non-zero gradient (rep not detached).
    assert any(g.abs().sum() > 0 for g in grads)
