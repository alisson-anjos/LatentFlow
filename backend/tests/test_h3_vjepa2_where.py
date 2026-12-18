"""Unit tests for OWLv2 + V-JEPA 2 spatio-temporal where-map builder."""

from __future__ import annotations

import torch
import torch.nn.functional as F

from latentflow.training import h3_vjepa2_where as vw


def test_fuse_owlv2_vjepa2_bridges_adjacent_frame_and_zeros_cutaway():
    # Synthetic 20-tubelet (40-frame) video, 16x16 grid, 32-dim features
    # Object present in tubelets 0..4 (latent 0..2) and 14..19 (latent 8..9), ABSENT in 6..12 (latent 4..6)
    torch.manual_seed(0)
    bg = F.normalize(torch.randn(1, 1, 1, 32), dim=-1)
    obj = F.normalize(torch.randn(1, 1, 1, 32), dim=-1)
    obj = F.normalize(obj - (obj * bg).sum(-1, keepdim=True) * bg, dim=-1)

    feats = bg.expand(20, 16, 16, 32).clone()
    feats += 0.04 * torch.randn_like(feats)
    feats[0:6, 2:6, 2:6] = obj
    feats[14:20, 10:14, 10:14] = obj
    feats = F.normalize(feats, dim=-1)

    T_h3, h, w = 10, 8, 8
    owl_map = torch.zeros((T_h3, h, w))
    owl_scores = torch.zeros(T_h3)
    # OWLv2 detects frame 1 and frame 9, misses adjacent frame 2 (motion blur) and sees nothing in 4..6
    owl_map[1, 1:3, 1:3] = 0.60
    owl_scores[1] = 0.60
    owl_map[9, 5:7, 5:7] = 0.55
    owl_scores[9] = 0.55

    where, _, stats = vw.fuse_owlv2_vjepa2_where_map(
        owl_map,
        owl_scores,
        feats,
        (T_h3, h, w),
        num_frames=40,
        owl_threshold=0.25,
        sim_threshold=0.55,
        margin=0,
        temporal_bridge=1,
    )
    assert where.shape == (T_h3, h, w)
    assert where[1, 1:3, 1:3].sum() > 0
    assert where[2, 1:3, 1:3].sum() > 0  # bridged by V-JEPA 2!
    assert where[9, 5:7, 5:7].sum() > 0
    assert where[4:7].sum() == 0  # absent cutaway stays strictly zero!
    assert stats["jepa_bridged_frames"] >= 1
    assert stats["owl_frames"] == 2


def test_latent_to_pixel_roundtrip_matches_h3_vae_stride():
    num_frames = 141
    total_latents = vw.latent_of(num_frames - 1) + 1
    assert total_latents == 42
    for t in range(total_latents):
        px = vw.latent_to_pixel_frame(t, num_frames)
        assert vw.latent_of(px) == t, f"Drift at latent {t}: px={px} mapped back to {vw.latent_of(px)}"


def test_adaptive_owl_fallback_recovers_moderate_confidence_object():
    torch.manual_seed(1)
    bg = F.normalize(torch.randn(1, 1, 1, 32), dim=-1)
    obj = F.normalize(torch.randn(1, 1, 1, 32), dim=-1)
    obj = F.normalize(obj - (obj * bg).sum(-1, keepdim=True) * bg, dim=-1)
    feats = bg.expand(12, 16, 16, 32).clone()
    feats[:, 4:10, 4:10] = obj
    feats = F.normalize(feats, dim=-1)

    T_h3, h, w = 6, 8, 8
    owl_map = torch.zeros((T_h3, h, w))
    owl_scores = torch.zeros(T_h3)
    # Moderate confidence (0.12 < default 0.25), e.g. "a computer" on a laptop
    owl_map[0:4, 2:5, 2:5] = 0.12
    owl_scores[0:4] = 0.12

    where, _, stats = vw.fuse_owlv2_vjepa2_where_map(
        owl_map, owl_scores, feats, (T_h3, h, w), num_frames=21, owl_threshold=0.25, sim_threshold=0.55, margin=0
    )
    assert stats["owl_frames"] == 4
    assert stats["jepa_bridged_frames"] == 2
    assert where.reshape(T_h3, -1).any(dim=1).all()


def test_shot_aware_bridges_mid_shot_turn_but_keeps_cutaway_zero():
    torch.manual_seed(2)
    bg = F.normalize(torch.randn(1, 1, 1, 32), dim=-1)
    obj = F.normalize(torch.randn(1, 1, 1, 32), dim=-1)
    obj = F.normalize(obj - (obj * bg).sum(-1, keepdim=True) * bg, dim=-1)
    feats = bg.expand(20, 16, 16, 32).clone()
    feats[0:6, 2:6, 2:6] = obj
    feats[14:20, 2:6, 2:6] = obj
    feats = F.normalize(feats, dim=-1)

    T_h3, h, w = 10, 8, 8
    owl_map = torch.zeros((T_h3, h, w))
    owl_scores = torch.zeros(T_h3)
    owl_map[0:2, 1:3, 1:3] = 0.55
    owl_scores[0:2] = 0.55
    owl_map[8:10, 1:3, 1:3] = 0.55
    owl_scores[8:10] = 0.55

    # Case 1: Single continuous shot (e.g. person turns their back in frames 2..7) -> bridges all!
    where_single, _, _ = vw.fuse_owlv2_vjepa2_where_map(
        owl_map, owl_scores, feats, (T_h3, h, w), num_frames=40,
        owl_threshold=0.25, sim_threshold=0.56, margin=0, shot_ids=[0] * T_h3,
    )
    assert where_single.reshape(T_h3, -1).any(dim=1).all()

    # Case 2: Separate cutaway shot in frames 3..6 -> cutaway stays strictly 0!
    shot_ids_cut = [0, 0, 0, 1, 1, 1, 1, 2, 2, 2]
    where_cut, _, _ = vw.fuse_owlv2_vjepa2_where_map(
        owl_map, owl_scores, feats, (T_h3, h, w), num_frames=40,
        owl_threshold=0.25, sim_threshold=0.56, margin=0, shot_ids=shot_ids_cut,
    )
    assert where_cut[3:7].sum() == 0
    assert where_cut[0:2].sum() > 0 and where_cut[8:10].sum() > 0
