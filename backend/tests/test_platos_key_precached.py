import torch

from latentflow.engine import platos_key_precached as cached


def test_language_codes_expand_all_and_keep_extra_sets() -> None:
    codes = cached.language_codes("all, ref2va")
    assert len(codes) == 26 and codes[0] == "en" and codes[-1] == "ref2va"
    assert cached.language_codes("pt, en, pt") == ["pt", "en"]


def test_overlap_matrix_weights_shared_characters() -> None:
    matrix = cached.overlap_matrix([(0, 4), (4, 8)], [(0, 2), (2, 6), (6, 8)])
    assert torch.allclose(matrix, torch.tensor([[0.5, 0.5, 0.0], [0.0, 0.5, 0.5]]))


def test_pair_rows_resamples_donor_and_drops_the_sink() -> None:
    target = torch.cat([torch.full((1, 4), 224.0), torch.ones(2, 4)])
    donor = torch.arange(6.0).reshape(3, 2)
    xs, ys = cached.pair_rows([donor], [[(0, 1), (1, 3), (3, 4)]], [target], [[(0, 0), (0, 2), (2, 4)]])
    assert xs[0].shape == (2, 2) and ys[0].shape == (2, 4)
    assert torch.allclose(xs[0][0], 0.5 * donor[0] + 0.5 * donor[1])


def test_reference_masks_exclude_truncated_markers_and_keep_covered_tokens() -> None:
    from latentflow.training.platos_quantized_text_adapter import reference_token_masks

    prompt = "<Picture 1> <Subject 2>."
    target_offsets = [(0, 8), (8, 11), (12, 20), (20, 23), (23, 24)]
    donor_offsets = [(0, 3), (3, 10), (10, 11), (12, 18)]
    covered, masks = reference_token_masks(prompt, target_offsets, donor_offsets, device="cpu")
    assert covered.tolist() == [True, True, False, False, False]
    assert set(masks) == {"picture_1"}
    assert masks["picture_1"].tolist() == [True, True, False, False, False]


def test_platos_key_node_offers_precomputed_targets() -> None:
    from latentflow.nodes.encoders import PlatosKeyNode

    names = {p.name for p in PlatosKeyNode.spec.params}
    assert {"target_source", "precached_languages"} <= names
    assert not next(p for p in PlatosKeyNode.spec.inputs if p.id == "target_encoder").required
