"""Falcon Perception adapter contract (no weights): vocabulary, tasks, postprocess."""

from types import SimpleNamespace

import numpy as np
import pytest
import torch
from PIL import Image

from libreyolo.models.falcon_perception import LibreFalconPerception
from libreyolo.models.falcon_perception import model as fp_model
from libreyolo.models.falcon_perception.generate import Generation

pytestmark = pytest.mark.unit


def _bare(size="600m", task="detect", names=("cat",)):
    lib = LibreFalconPerception.__new__(LibreFalconPerception)
    lib.size = size
    lib.task = task
    lib.names = {i: n for i, n in enumerate(names)}
    lib._user_vocab = True
    lib._custom_prompt = None
    lib.model = SimpleNamespace(args=SimpleNamespace(do_segmentation=size == "600m"))
    return lib


def test_family_metadata():
    assert LibreFalconPerception.FAMILY == "falconperception"
    assert set(LibreFalconPerception.HF_REPOS) == {"300m", "600m"}
    assert set(LibreFalconPerception.HF_REVISIONS) == {"300m", "600m"}
    assert LibreFalconPerception.SUPPORTED_TASKS == ("detect", "segment")
    assert not LibreFalconPerception.TRUST_REMOTE_CODE


def test_query_needs_vocabulary():
    lib = _bare()
    lib._user_vocab = False
    with pytest.raises(ValueError, match="set_classes"):
        lib._queries()
    lib._user_vocab = True
    assert lib._queries() == [(0, "cat")]


def test_300m_rejects_segment():
    lib = _bare("300m")
    with pytest.raises(ValueError, match="no mask head"):
        lib.set_task("segment")
    lib.task = "segment"
    with pytest.raises(ValueError, match="no mask head"):
        lib._preprocess(Image.new("RGB", (32, 32)))


def test_chat_and_train_are_rejected():
    lib = _bare()
    with pytest.raises(NotImplementedError):
        lib.chat("x.jpg", "hi")
    with pytest.raises(NotImplementedError):
        lib.train(data="d.yaml")


def test_postprocess_boxes_masks_and_limits():
    lib = _bare(task="segment", names=("cat", "dog"))
    masks = torch.zeros(2, 4, 4, dtype=torch.bool)
    masks[0, :2, :2] = True
    raw = [
        {"x": 0.5, "y": 0.5}, {"h": 0.5, "w": 0.5},
        {"x": 0.25, "y": 0.25}, {"h": 0.25, "w": 0.25},
    ]
    output = [
        {"class_id": 0, "generation": Generation(tokens=torch.zeros(1), boxes_raw=raw, masks=masks)},
        {"class_id": 1, "generation": Generation(tokens=torch.zeros(1), boxes_raw=raw[:2], masks=masks[:1])},
    ]
    out = lib._postprocess(output, conf_thres=0.0, iou_thres=0.5, original_size=(200, 100))
    assert out["num_detections"] == 3
    assert out["classes"] == [0, 0, 1]
    np.testing.assert_allclose(out["boxes"][0], [50.0, 25.0, 150.0, 75.0])
    assert out["masks"].shape == (3, 100, 200) and out["masks"].dtype == np.uint8
    assert out["masks"][0, :50, :100].all() and not out["masks"][0, 50:].any()

    only_dog = lib._postprocess(
        output, 0.0, 0.5, (200, 100), classes=[1]
    )
    assert only_dog["classes"] == [1]
    assert lib._postprocess(output, 0.0, 0.5, (200, 100), max_det=1)["num_detections"] == 1

    lib.task = "detect"
    assert "masks" not in lib._postprocess(output, 0.0, 0.5, (200, 100))


def test_mask_resize_matches_nearest_and_pads_missing():
    masks = torch.zeros(1, 2, 2, dtype=torch.bool)
    masks[0, 0, 0] = True
    got = fp_model._mask_to_original(masks, 0, 4, 4)
    assert got.shape == (4, 4) and got[:2, :2].all() and got.sum() == 4
    assert fp_model._mask_to_original(masks, 3, 4, 4).sum() == 0
    assert fp_model._mask_to_original(None, 0, 4, 4).shape == (4, 4)


# --- Consolidated from test_falcon_perception_factory.py ---

import pytest

from libreyolo.models.falcon_perception import LibreFalconPerception



def test_factory_aliases_resolve_lazily():
    from libreyolo.models.vlm import _FALCON_ALIASES

    assert _FALCON_ALIASES["falcon-perception"] == "600m"
    assert _FALCON_ALIASES["falcon-perception-300m"] == "300m"
    import libreyolo

    assert libreyolo.LibreFalconPerception is LibreFalconPerception


# --- Consolidated from test_falcon_perception_generate.py ---

from types import SimpleNamespace

import pytest
import torch

from libreyolo.models.falcon_perception.generate import (
    build_prompt_mask,
    generate,
    pair_bbox_entries,
)
from libreyolo.models.falcon_perception.nn import FalconPerception, ModelArgs



def test_prompt_mask_image_block_is_bidirectional():
    # text, [cls, reg, img, img], end_of_image, text
    soi, eoi = 5, 6
    toks = torch.tensor([1, soi, 2, 3, 3, eoi, 4])
    m = build_prompt_mask(toks, soi, eoi)
    assert m[1, 4] and m[2, 3] and m[3, 4] and m[4, 1]  # inside the block, both directions
    assert not m[0, 1]  # text before the image cannot see it
    assert m[5, 1] and m[5, 4]  # eoi is causal and sees the whole block
    assert not m[5, 6] and m[6, 0]  # causal for text
    assert not m[3, 5]  # image tokens do not see the end-of-image token


def test_pair_bbox_entries():
    raw = [{"x": 0.5, "y": 0.5}, {"h": 0.2, "w": 0.1}, {"x": 0.1, "y": 0.2}, {"h": 0.3, "w": 0.4}]
    boxes = pair_bbox_entries(raw)
    assert boxes == [
        {"x": 0.5, "y": 0.5, "h": 0.2, "w": 0.1},
        {"x": 0.1, "y": 0.2, "h": 0.3, "w": 0.4},
    ]
    assert pair_bbox_entries([{"x": 0.5, "y": 0.5}]) == []


@pytest.mark.parametrize("budget", [1, 3])
def test_generation_stops_at_the_requested_budget(budget):
    # Ids: pad 0, eos 1, cls 2, regs 3-6, end-of-image 7, image 30, coord 20, size 21.
    args = ModelArgs(
        max_seq_len=512, dim=32, n_layers=2, n_heads=4, head_dim=8, n_kv_heads=2,
        vocab_size=64, ffn_dim=48, coord_enc_dim=16, coord_dec_dim=32, coord_out_dim=16,
        size_enc_dim=16, size_dec_dim=32, size_out_dim=16, perception_heads=True,
        do_segmentation=False, img_id=30, coord_token_id=20, size_token_id=21,
    )
    torch.manual_seed(0)
    net = FalconPerception(args).eval()
    for p in net.parameters():
        torch.nn.init.normal_(p, std=0.05)
    tok = SimpleNamespace(
        image_cls_token_id=2, end_of_image_token_id=7, pad_token_id=0, eos_token_id=1,
        seg_token_id=22,
    )
    n_img = 4  # a 32x32 canvas at patch size 16
    tokens = torch.tensor([[9, 2, 3, 4, 5, 6] + [30] * n_img + [7, 10]])
    L = tokens.shape[1]
    pos_t = torch.arange(L)[None]
    pos_hw = torch.zeros(1, L, 2)
    pixel_values = torch.zeros(1, 1, 32, 32, 3)
    pixel_mask = torch.ones(1, 1, 32, 32, dtype=torch.bool)

    gen = generate(
        net, tok, tokens, pos_t, pos_hw, pixel_values, pixel_mask,
        segmentation=False, max_new_tokens=budget, stop_token_ids=[-1],
    )
    # -1 never occurs, so only the budget can end generation. The rounded cache
    # size (128) must not extend it.
    assert gen.tokens.shape[0] == L + budget


# --- Consolidated from test_falcon_perception_nn.py ---

import pytest
import torch

from libreyolo.models.falcon_perception.nn import (
    FalconPerception,
    KVCache,
    ModelArgs,
    get_model_args,
    masked_attention,
    window2d,
    window_keep_mask,
)


COORD, SIZE, SEG = 20, 21, 22


def tiny_args(**kw) -> ModelArgs:
    base = dict(
        max_seq_len=256, dim=32, n_layers=2, n_heads=4, head_dim=8, n_kv_heads=2,
        vocab_size=64, ffn_dim=48, coord_enc_dim=16, coord_dec_dim=32, coord_out_dim=16,
        size_enc_dim=16, size_dec_dim=32, size_out_dim=16, perception_heads=True,
        do_segmentation=False, coord_token_id=COORD, size_token_id=SIZE,
        img_id=30,
    )
    base.update(kw)
    return ModelArgs(**base)


def tiny_net(seed: int = 0) -> FalconPerception:
    torch.manual_seed(seed)
    net = FalconPerception(tiny_args()).eval()
    for p in net.parameters():
        torch.nn.init.normal_(p, std=0.05)
    with torch.no_grad():
        net.freqs_cis_golden.normal_(std=0.1)
    return net


def test_model_args_per_size():
    big, small = get_model_args("600m"), get_model_args("300m")
    assert (big.n_layers, big.dim, big.head_dim, big.do_segmentation) == (28, 1024, 128, True)
    assert (small.n_layers, small.dim, small.head_dim, small.do_segmentation) == (22, 768, 64, False)
    with pytest.raises(ValueError):
        get_model_args("1b")


def test_masked_attention_matches_sdpa_and_returns_natural_lse():
    torch.manual_seed(0)
    q, k, v = (torch.randn(1, 2, 5, 8) for _ in range(3))
    mask = torch.ones(1, 1, 5, 5, dtype=torch.bool).tril()
    out, lse = masked_attention(q, k, v, mask, return_lse=True)
    ref = torch.nn.functional.scaled_dot_product_attention(q, k, v, attn_mask=mask)
    assert torch.allclose(out, ref, atol=1e-6)
    scores = (q @ k.transpose(-2, -1)) / 8**0.5
    scores = scores.masked_fill(~mask, float("-inf"))
    assert torch.allclose(lse, torch.logsumexp(scores, -1), atol=1e-6)


def test_window_mask_matches_bounds():
    H = W = 8
    h = w = 4
    windows = window2d((h, w), (H, W), 0.1)
    keep = window_keep_mask(0, H * W, W, h, w, windows)
    assert keep.shape == (H * W, h * w)
    assert keep.any(dim=1).all()  # every query sees at least one key
    # chunking is exact
    parts = [window_keep_mask(a, min(a + 10, H * W), W, h, w, windows) for a in range(0, H * W, 10)]
    assert torch.equal(torch.cat(parts), keep)


def test_kv_cache_decode_matches_full_prefill():
    net = tiny_net()
    S = 9
    toks = torch.randint(0, 19, (1, S))
    pos_t = torch.arange(S)[None]
    pos_hw = torch.zeros(1, S, 2)
    causal = torch.ones(S, S, dtype=torch.bool).tril()[None, None]

    full_cache = KVCache(1, 16, 4, 8, 2)
    with torch.inference_mode():
        full_logits, _ = net(toks, causal, full_cache, rope_pos_t=pos_t, rope_pos_hw=pos_hw)

        inc_cache = KVCache(1, 16, 4, 8, 2)
        net(
            toks[:, : S - 1],
            causal[:, :, : S - 1, : S - 1],
            inc_cache,
            rope_pos_t=pos_t,
            rope_pos_hw=pos_hw,
        )
        step_logits, _ = net(toks[:, S - 1 :], torch.ones(1, 1, 1, S, dtype=torch.bool), inc_cache)
    assert torch.allclose(full_logits[:, -1], step_logits[:, -1], atol=1e-5)


def test_coord_and_size_heads():
    net = tiny_net()
    h = torch.randn(2, 32)
    tokens = torch.tensor([COORD, SIZE])
    xy, hw, is_coord, is_size, logits = net.sample_bbox(h, tokens)
    assert xy.shape == hw.shape == (2, 2) and logits.shape == (2, 2, 8)
    assert is_coord.tolist() == [True, False] and is_size.tolist() == [False, True]
    assert ((xy >= 0) & (xy < 1)).all()
    assert ((hw > 0) & (hw <= 1)).all()


def test_dedup_moves_a_repeated_centre():
    logits = torch.zeros(2, 16)
    logits[0, 4], logits[0, 7] = 5.0, 4.0
    logits[1, 8], logits[1, 2] = 5.0, 4.0
    xy = torch.tensor([4 / 16, 8 / 16])
    history = xy.clone()[None]
    FalconPerception.dedup_single_coord(
        xy, torch.tensor(True), history, torch.tensor([True]), logits, threshold=0.01
    )
    # One x-bin and one y-bin are masked per retry, so both coordinates move.
    assert xy.tolist() == [7 / 16, 2 / 16]


# --- Consolidated from test_falcon_perception_preprocess.py ---

from types import SimpleNamespace

import numpy as np
import pytest
from PIL import Image

from libreyolo.models.falcon_perception.preprocess import (
    anyup_canvas_size,
    build_prompt,
    preprocess_image,
    resize_image_if_necessary,
    tokenize_prompt,
)



@pytest.mark.parametrize(
    "h, w, canvas, out",
    [(100, 200, 256, 128), (300, 300, 512, 256), (700, 768, 768, 384), (1024, 900, 1024, 512)],
)
def test_anyup_canvas_buckets(h, w, canvas, out):
    got_canvas, (oh, ow) = anyup_canvas_size(h, w)
    assert (got_canvas, oh, ow) == (canvas, out, out)
    assert got_canvas >= min(max(h, w), 1024)


def test_resize_and_preprocess_contract():
    small = resize_image_if_necessary(Image.new("RGB", (100, 50)), 256, 1024)
    assert min(small.size) >= 256
    big = resize_image_if_necessary(Image.new("RGB", (3000, 1500)), 256, 1024)
    assert max(big.size) == 1024
    px = preprocess_image(Image.new("RGB", (301, 203), (255, 0, 128)))
    assert px.dtype == np.float32 and px.shape[0] == 1
    assert px.shape[1] % 16 == 0 and px.shape[2] % 16 == 0 and px.shape[3] == 3
    assert px.min() >= -1.0 and px.max() <= 1.0


def test_prompt_template():
    assert build_prompt("cat") == (
        "<|image|>Segment these expressions in the image:<|start_of_query|>cat<|REF_SEG|>"
    )


IMG = 227
FAKE_TOK = SimpleNamespace(
    image_token="<|image|>",
    image_token_id=IMG,
    image_cls_token_id=244,
    image_reg_1_token_id=245,
    image_reg_2_token_id=246,
    image_reg_3_token_id=247,
    image_reg_4_token_id=248,
    end_of_image_token_id=230,
    bos_id=None,
    encode=lambda text: [5] * max(1, len(text) // 10),
)


def test_full_size_square_image_keeps_its_block():
    # 1024x1024 is 4096 patch tokens: more than a 4096 prompt budget, well inside a real one.
    px = preprocess_image(resize_image_if_necessary(Image.new("RGB", (1024, 1024))))
    ids = tokenize_prompt(build_prompt("cat"), px[0], FAKE_TOK, 16, 8192 - 2048)
    assert int((ids == IMG).sum()) == 4096


def test_image_that_does_not_fit_raises_instead_of_vanishing():
    px = preprocess_image(resize_image_if_necessary(Image.new("RGB", (1024, 1024))))
    with pytest.raises(ValueError, match="image needs"):
        tokenize_prompt(build_prompt("cat"), px[0], FAKE_TOK, 16, 4096)
