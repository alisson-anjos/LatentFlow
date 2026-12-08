"""High-definition 60fps 3D PCA alignment video renderer (MP4 H.264 with exact duration & seek bar)."""

from __future__ import annotations

import math
import subprocess
import tempfile
from pathlib import Path
from typing import Any, Sequence

import numpy as np
from PIL import Image, ImageDraw, ImageFont

CUBE_VERTS = np.array(
    [
        [-1, -1, -1], [1, -1, -1], [1, 1, -1], [-1, 1, -1],
        [-1, -1, 1], [1, -1, 1], [1, 1, 1], [-1, 1, 1],
    ],
    dtype=np.float32,
)
CUBE_EDGES = [
    (0, 1), (1, 2), (2, 3), (3, 0),
    (4, 5), (5, 6), (6, 7), (7, 4),
    (0, 4), (1, 5), (2, 6), (3, 7),
]


def _ease_in_out_cubic(t: float) -> float:
    return 4 * t * t * t if t < 0.5 else 1 - ((-2 * t + 2) ** 3) / 2


def _tz(p: dict[str, Any]) -> float:
    v = p.get("tz")
    return float(v) if isinstance(v, (int, float)) else math.sin(float(p["tx"]) * 2.1 + float(p["ty"]) * 1.7) * 0.25


def _bz(p: dict[str, Any]) -> float:
    v = p.get("bz")
    return float(v) if isinstance(v, (int, float)) else math.cos(float(p["bx"]) * 1.9 - float(p["by"]) * 2.3) * 0.45


def _dz(p: dict[str, Any]) -> float:
    v = p.get("dz")
    if isinstance(v, (int, float)):
        return float(v)
    cos = max(0.0, min(1.0, float(p.get("cos", 0.5))))
    return _tz(p) + (1.0 - cos) * 0.4


def _project_batch(pts: np.ndarray, yaw: float, pitch: float, cx: float, cy: float, scale: float):
    """Project [N, 3] points -> (sx, sy, depth, persp)."""
    cyw, syw = math.cos(yaw), math.sin(yaw)
    cp, sp = math.cos(pitch), math.sin(pitch)
    x, y, z = pts[:, 0], pts[:, 1], pts[:, 2]
    rx = x * cyw + z * syw
    rz0 = -x * syw + z * cyw
    ry = y * cp - rz0 * sp
    rz = y * sp + rz0 * cp
    dist = 3.35
    persp = dist / np.maximum(0.45, dist - rz)
    sx = cx + rx * scale * persp
    sy = cy - ry * scale * persp
    return sx, sy, rz, persp


def _cos_rgb(cos: float) -> tuple[int, int, int]:
    c = max(0.0, min(1.0, cos))
    # Smooth amber -> emerald-cyan gradient
    if c < 0.5:
        t = c * 2.0
        return (int(239 * (1 - t) + 245 * t), int(68 * (1 - t) + 158 * t), int(68 * (1 - t) + 11 * t))
    t = (c - 0.5) * 2.0
    return (int(245 * (1 - t) + 52 * t), int(158 * (1 - t) + 211 * t), int(11 * (1 - t) + 153 * t))


def _load_font(size: int):
    for path in (
        "/usr/share/fonts/truetype/dejavu/DejaVuSansMono-Bold.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf",
    ):
        if Path(path).exists():
            try:
                return ImageFont.truetype(path, size)
            except Exception:
                pass
    return ImageFont.load_default()


def render_alignment_video_mp4(
    frames: Sequence[dict[str, Any]],
    *,
    width: int = 1280,
    height: int = 720,
    fps: int = 60,
    by_cosine: bool = False,
    show_labels: bool = True,
    show_trails: bool = True,
    show_lines: bool = True,
    auto_orbit: bool = True,
    query: str = "",
    camera_yaw: float = 0.58,
    camera_pitch: float = 0.36,
    camera_zoom: float = 1.0,
) -> bytes:
    """Render a smooth 60fps HD MP4 H.264 video animating Before -> Step 1 -> ... -> Final Step in 3D PCA space."""
    valid = [f for f in frames if f.get("alignment_points")]
    if not valid:
        raise ValueError("No alignment_points frames provided.")

    n_pts = min(len(f["alignment_points"]) for f in valid)
    first_pts = valid[0]["alignment_points"][:n_pts]
    labels = [str(p.get("label", ""))[:20] for p in first_pts]

    # Target coordinates [N, 3]
    targets = np.array([[float(p["tx"]), float(p["ty"]), _tz(p)] for p in first_pts], dtype=np.float32)

    # Keyframes: index 0 is "Before", indices 1..K are each step's aligned donor positions
    kf_pos = [
        np.array([[float(p["bx"]), float(p["by"]), _bz(p)] for p in first_pts], dtype=np.float32)
    ]
    kf_cos = [np.zeros(n_pts, dtype=np.float32)]
    kf_top1 = [np.zeros(n_pts, dtype=bool)]
    kf_steps = [-1]
    for f in valid:
        pts = f["alignment_points"][:n_pts]
        kf_pos.append(np.array([[float(p["dx"]), float(p["dy"]), _dz(p)] for p in pts], dtype=np.float32))
        cos_arr = np.array([float(p.get("cos", 0.0)) for p in pts], dtype=np.float32)
        kf_cos.append(cos_arr)
        kf_top1.append(np.array([bool(p["top1"]) if isinstance(p.get("top1"), bool) else float(p.get("cos", 0.0)) >= 0.78 for p in pts], dtype=bool))
        kf_steps.append(int(f.get("step", 0)))

    # Build timeline of (from_kf, to_kf, alpha, step_label) at exact 60fps
    timeline: list[tuple[int, int, float, int]] = []
    # Hold "Before" for 0.9s
    for _ in range(int(fps * 0.9)):
        timeline.append((0, 0, 0.0, -1))
    # First transition (Before -> Step 0) gets 2.0s so the big jump is super clear
    n_kfs = len(kf_pos)
    # Limit intermediate keyframes if a run has dozens so video stays crisp (~8-16s)
    step_dur = max(0.35, min(0.95, 7.5 / max(1, n_kfs - 2))) if n_kfs > 2 else 0.8
    for k in range(1, n_kfs):
        dur = 2.0 if k == 1 else step_dur
        n_f = max(8, int(fps * dur))
        s0 = max(0, kf_steps[k - 1])
        s1 = kf_steps[k]
        for j in range(n_f):
            a = _ease_in_out_cubic(j / max(1, n_f - 1))
            disp_step = s1 if k == 1 else int(round(s0 + (s1 - s0) * a))
            timeline.append((k - 1, k, a, disp_step))
    # Hold final aligned state for 1.6s while orbiting smoothly
    for _ in range(int(fps * 1.6)):
        timeline.append((n_kfs - 1, n_kfs - 1, 1.0, kf_steps[-1]))

    total_video_frames = len(timeline)
    cx, cy = width * 0.5, height * 0.52
    scale = min(width, height) * 0.34 * max(0.5, min(8.0, float(camera_zoom)))
    needle = str(query or "").strip().lower()

    # Precompute dark radial gradient background [H, W, 3]
    yy, xx = np.mgrid[0:height, 0:width].astype(np.float32)
    dist_bg = np.sqrt(((xx - cx) / (width * 0.65)) ** 2 + ((yy - cy) / (height * 0.65)) ** 2)
    t_bg = np.clip(dist_bg, 0.0, 1.0)[..., None]
    bg_arr = (np.array([12, 22, 42], dtype=np.float32) * (1.0 - t_bg) + np.array([2, 6, 23], dtype=np.float32) * t_bg).astype(np.uint8)
    bg_img = Image.fromarray(bg_arr, mode="RGB")

    font_hud = _load_font(16)
    font_sub = _load_font(13)
    font_lbl = _load_font(11)
    axes_pts = np.array([[0, 0, 0], [1.08, 0, 0], [0, 1.08, 0], [0, 0, 1.08]], dtype=np.float32)
    axes_meta = [("PC1", (56, 189, 248)), ("PC2", (167, 139, 250)), ("PC3", (52, 211, 153))]
    label_every = max(1, n_pts // 26)

    with tempfile.NamedTemporaryFile(suffix=".mp4", delete=False) as tmp:
        out_path = Path(tmp.name)

    cmd = [
        "ffmpeg", "-y", "-loglevel", "error",
        "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{width}x{height}", "-r", str(fps),
        "-i", "-",
        "-c:v", "libx264", "-preset", "fast", "-crf", "17",
        "-pix_fmt", "yuv420p", "-movflags", "+faststart",
        str(out_path),
    ]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)
    assert proc.stdin is not None

    try:
        for fi, (k0, k1, alpha, step_num) in enumerate(timeline):
            progress = fi / max(1, total_video_frames - 1)
            if auto_orbit:
                yaw = float(camera_yaw) + progress * 1.65  # Smooth orbit starting from user's chosen angle
                pitch = float(camera_pitch) + 0.06 * math.sin(progress * math.pi * 2.0)
            else:
                yaw = float(camera_yaw)
                pitch = float(camera_pitch)

            donor_cur = kf_pos[k0] * (1.0 - alpha) + kf_pos[k1] * alpha
            cos_cur = kf_cos[k0] * (1.0 - alpha) + kf_cos[k1] * alpha
            is_before = step_num < 0

            frame = bg_img.copy()
            draw = ImageDraw.Draw(frame, "RGBA")

            # 1. Wireframe 3D PCA cube
            csx, csy, _, _ = _project_batch(CUBE_VERTS, yaw, pitch, cx, cy, scale)
            for a, b in CUBE_EDGES:
                draw.line([(float(csx[a]), float(csy[a])), (float(csx[b]), float(csy[b]))], fill=(51, 65, 85, 95), width=1)

            # 2. Principal axes PC1 / PC2 / PC3
            asx, asy, _, _ = _project_batch(axes_pts, yaw, pitch, cx, cy, scale)
            ox, oy = float(asx[0]), float(asy[0])
            for idx_a, (albl, acol) in enumerate(axes_meta, start=1):
                ex, ey = float(asx[idx_a]), float(asy[idx_a])
                draw.line([(ox, oy), (ex, ey)], fill=(*acol, 110), width=1)
                draw.text((ex + 4, ey - 6), albl, fill=(*acol, 180), font=font_lbl)

            # 3. Project Targets & Donors and sort back-to-front
            tsx, tsy, tz, tpersp = _project_batch(targets, yaw, pitch, cx, cy, scale)
            dsx, dsy, dz, dpersp = _project_batch(donor_cur, yaw, pitch, cx, cy, scale)
            sort_order = np.argsort((tz + dz) * 0.5)

            # Pre-project trail keyframes up to k1
            trail_xy = []
            if not is_before:
                for tk in range(0, k1):
                    px_t, py_t, _, _ = _project_batch(kf_pos[tk], yaw, pitch, cx, cy, scale)
                    trail_xy.append((px_t, py_t))

            dists = np.linalg.norm(donor_cur - targets, axis=-1)
            matched_flags = kf_top1[k1] if not is_before else np.zeros(n_pts, dtype=bool)
            matched_cnt = int(matched_flags.sum())
            mean_cos = float(cos_cur.mean()) if not is_before else 0.0
            mean_gap = float(dists.mean())

            for i in sort_order:
                ii = int(i)
                faded = bool(needle) and (needle not in labels[ii].lower())
                depth_a = int(max(75, min(255, (0.68 + float((tz[ii] + dz[ii]) * 0.5) * 0.28) * 255)))
                if faded:
                    depth_a = max(25, int(depth_a * 0.16))
                tx_i, ty_i = float(tsx[ii]), float(tsy[ii])
                dx_i, dy_i = float(dsx[ii]), float(dsy[ii])
                dcol = _cos_rgb(float(cos_cur[ii])) if by_cosine and not is_before else (245, 158, 11)

                # 3D movement trail (respects user toggle)
                if show_trails and trail_xy:
                    poly = [(float(px_t[ii]), float(py_t[ii])) for px_t, py_t in trail_xy] + [(dx_i, dy_i)]
                    if len(poly) >= 2:
                        draw.line(poly, fill=(*dcol, int(depth_a * 0.40)), width=2)

                # Directional connector Donor -> Target + arrowhead (respects user toggle)
                if show_lines:
                    lcol = (245, 158, 11, int(depth_a * 0.50)) if is_before else (34, 211, 238, int(depth_a * 0.60))
                    draw.line([(dx_i, dy_i), (tx_i, ty_i)], fill=lcol, width=2)
                    vx, vy = tx_i - dx_i, ty_i - dy_i
                    seg_len = math.hypot(vx, vy)
                    if seg_len > 14.0:
                        ux, uy = vx / seg_len, vy / seg_len
                        tip_x, tip_y = tx_i - ux * 6.5, ty_i - uy * 6.5
                        hl, hw = 7.0, 3.6
                        draw.polygon(
                            [
                                (tip_x, tip_y),
                                (tip_x - ux * hl - uy * hw, tip_y - uy * hl + ux * hw),
                                (tip_x - ux * hl + uy * hw, tip_y - uy * hl - ux * hw),
                            ],
                            fill=lcol,
                        )

                # Match halo
                rt = max(3.0, min(8.0, 4.6 * float(tpersp[ii])))
                rd = max(2.6, min(7.2, 4.0 * float(dpersp[ii])))
                if matched_flags[ii]:
                    draw.ellipse([tx_i - rt - 3.5, ty_i - rt - 3.5, tx_i + rt + 3.5, ty_i + rt + 3.5], outline=(52, 211, 153, depth_a), width=2)

                # Target (cyan) & Donor (amber/cosine) spheres with specular highlight
                def _sphere(sx_v, sy_v, r_v, rgb, rim):
                    draw.ellipse([sx_v - r_v, sy_v - r_v, sx_v + r_v, sy_v + r_v], fill=(*rgb, depth_a), outline=(*rim, depth_a), width=1)
                    hr = max(1.0, r_v * 0.35)
                    draw.ellipse([sx_v - r_v * 0.45, sy_v - r_v * 0.45, sx_v - r_v * 0.45 + hr * 2, sy_v - r_v * 0.45 + hr * 2], fill=(255, 255, 255, min(255, depth_a)))

                if tz[ii] <= dz[ii]:
                    _sphere(tx_i, ty_i, rt, (34, 211, 238), (8, 51, 68))
                    _sphere(dx_i, dy_i, rd, dcol, (255, 255, 255))
                else:
                    _sphere(dx_i, dy_i, rd, dcol, (255, 255, 255))
                    _sphere(tx_i, ty_i, rt, (34, 211, 238), (8, 51, 68))

                if show_labels and ii % label_every == 0 and labels[ii]:
                    draw.text((tx_i + rt + 4, ty_i - 5), labels[ii], fill=(148, 163, 184, min(220, depth_a)), font=font_lbl)

            # 4. Crisp HUD top-left + Legend bottom-left + Progress bar bottom
            hud_text = (
                f"BEFORE ALIGNMENT  |  3D gap {mean_gap:.3f}  |  {n_pts} tokens"
                if is_before
                else f"STEP {step_num}  |  cos {mean_cos:.4f}  |  matched {matched_cnt}/{n_pts}  |  3D gap {mean_gap:.3f}"
            )
            draw.rounded_rectangle([18, 16, 18 + len(hud_text) * 10 + 26, 50], radius=8, fill=(2, 6, 23, 215), outline=(56, 189, 248, 130), width=1)
            draw.text((30, 24), hud_text, fill=(226, 232, 240, 255), font=font_hud)

            draw.rounded_rectangle([width - 132, 16, width - 18, 46], radius=6, fill=(8, 47, 73, 200), outline=(34, 211, 238, 130), width=1)
            draw.text((width - 118, 23), "3D PCA 60fps", fill=(103, 232, 249, 255), font=font_sub)

            # Legend bottom-left
            draw.rounded_rectangle([18, height - 74, 286, height - 26], radius=6, fill=(2, 6, 23, 210), outline=(51, 65, 85, 180), width=1)
            draw.ellipse([28, height - 62, 38, height - 52], fill=(245, 158, 11, 255))
            draw.text((44, height - 64), "Donor -> Target (direction)", fill=(251, 191, 36, 255), font=font_sub)
            draw.ellipse([28, height - 42, 38, height - 32], fill=(34, 211, 238, 255))
            draw.text((44, height - 44), "Target (emerald halo = matched)", fill=(103, 232, 249, 255), font=font_sub)

            # Timeline progress bar at very bottom
            bar_y = height - 10
            draw.rectangle([18, bar_y, width - 18, bar_y + 4], fill=(30, 41, 59, 220))
            draw.rectangle([18, bar_y, 18 + int((width - 36) * progress), bar_y + 4], fill=(34, 211, 238, 255))

            proc.stdin.write(frame.tobytes())

        proc.stdin.close()
        ret = proc.wait()
        if ret != 0:
            raise RuntimeError(f"ffmpeg exited with status {ret}")
        return out_path.read_bytes()
    finally:
        out_path.unlink(missing_ok=True)
