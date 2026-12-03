from __future__ import annotations

import torch
from PIL import Image

from latentflow.models.qwen3_vl.config import IMAGE_TOKEN, TextConfig, VisionConfig
from latentflow.models.qwen3_vl.model import Qwen3VL, positions_for
from latentflow.models.qwen3_vl.preprocess import prepare, smart_resize
from latentflow.models.qwen3_vl.vision import merge_order
from latentflow.vlm import parse_score


class WordTokenizer:
    def chat(self, pictures: list[int], text: str, system: str = "") -> list[int]:
        ids = [1]
        for count in pictures:
            ids += [IMAGE_TOKEN] * count
        return ids + [2, 3]

    def decode(self, ids: list[int]) -> str:
        return " ".join(map(str, ids))


def test_pictures_become_ordered_patches() -> None:
    rows, cols = smart_resize(300, 517)
    assert rows % 32 == 0 and cols % 32 == 0
    patches, grid = prepare(Image.new("RGB", (128, 64), (255, 0, 0)))
    assert patches.shape == (grid[0] * grid[1], 3 * 2 * 16 * 16)
    r, c = merge_order(4, 4, 2, torch.device("cpu"))
    assert r[:4].tolist() == [0, 0, 1, 1] and c[:4].tolist() == [0, 1, 0, 1]  # one 2x2 group first


def test_positions_count_text_and_span_pictures() -> None:
    ids = [5, *[IMAGE_TOKEN] * 6, 7]
    positions = positions_for(ids, [(4, 6)], torch.device("cpu"))  # 2 x 3 merged tokens
    assert positions[:, 0].tolist() == [0, 0, 0] and positions[:, 1].tolist() == [1, 1, 1]
    assert positions[:, 6].tolist() == [1, 2, 3] and positions[:, 7].tolist() == [4, 4, 4]


def test_a_tiny_model_generates_with_pictures_and_cache() -> None:
    torch.manual_seed(0)
    text = TextConfig(vocab_size=151936, hidden_size=32, intermediate_size=64, num_layers=3, num_heads=4, num_kv_heads=2,
                      head_dim=8, mrope_section=(2, 1, 1))
    vision = VisionConfig(hidden_size=32, intermediate_size=64, depth=3, num_heads=4, out_hidden_size=32, positions=16,
                          deepstack=(0, 1, 2))
    model = Qwen3VL(text, vision).eval().attach(WordTokenizer())
    image = Image.new("RGB", (96, 64), (10, 200, 30))
    prompt = model.prepare_prompt([image], "hi", max_pixels=64 * 96)
    assert int(prompt.image_mask.sum()) == len(prompt.deepstack[0])
    full, cache, _ = model.language_model(prompt.embeddings, prompt.positions, None, prompt.image_mask, prompt.deepstack)
    # feeding the last token through the cache matches processing the whole sequence at once
    head, kept, _ = model.language_model(prompt.embeddings[:, :-1], prompt.positions[:, :-1], None, prompt.image_mask[:-1], prompt.deepstack)
    last, _, _ = model.language_model(prompt.embeddings[:, -1:], prompt.positions[:, -1:], kept)
    torch.testing.assert_close(last[0, 0], full[0, -1], atol=1e-5, rtol=1e-4)
    assert isinstance(model.generate([image], "hi", max_new_tokens=3, max_pixels=64 * 96), str)


def test_scores_are_read_from_replies() -> None:
    assert parse_score("Score: 7.5\nsharp") == 7.5 and parse_score("8/10, good") == 8
    assert parse_score("Score: 42") is None and parse_score("looks nice") is None
