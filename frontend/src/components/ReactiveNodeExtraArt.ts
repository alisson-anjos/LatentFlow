import { workflowGlyphs } from './workflowGlyphs';

/**
 * Bespoke 60fps reactive canvas animations for all Image, ControlNet, Caption, Dataset,
 * Model Tools, and Compute nodes so 100% of registered LatentFlow nodes have custom live visuals.
 */

const paths = new Map<string, Path2D>();

export function drawExtraNodeArt(
  ctx: CanvasRenderingContext2D,
  nodeType: string,
  w: number,
  h: number,
  cx: number,
  cy: number,
  a: number,
  energy: number,
  accent: string,
): boolean {
  if (nodeType === 'patch_plan') return drawPatchPlan(ctx, cx, cy, a, energy, accent);
  if (nodeType === 'merged_middle') return drawMergedMiddle(ctx, cx, cy, a, energy, accent);
  if (nodeType === 'spatial_key') return drawSpatialKey(ctx, cx, cy, a, energy, accent);
  if (nodeType === 'base_distillation') return drawDistillFromBase(ctx, cx, cy, a, energy, accent);
  const glyph = workflowGlyphs.get(nodeType);
  if (glyph) {
    const path = paths.get(nodeType) ?? new Path2D(glyph);
    paths.set(nodeType, path);
    ctx.save();
    ctx.translate(cx, cy);
    ctx.scale(2, 2);
    ctx.translate(-20, -20);
    ctx.lineJoin = ctx.lineCap = 'round';
    ctx.strokeStyle = accent;
    ctx.lineWidth = 1.5;
    ctx.stroke(path);
    ctx.setLineDash([4, 18]);
    ctx.lineDashOffset = -a * 10;
    ctx.strokeStyle = 'white';
    ctx.globalAlpha *= 0.3 + Math.min(1, energy) * 0.7;
    ctx.stroke(path);
    ctx.restore();
    return true;
  }
  switch (nodeType) {
    // ── ControlNet Preprocessors ────────────────────────────────────────────
    case 'image_depth': {
      // Layered depth silhouette (near bright -> far dark) + scanning depth wave
      for (let i = 0; i < 4; i++) {
        const r = 34 - i * 7;
        const shade = Math.round(70 + i * 58);
        ctx.fillStyle = `rgb(${shade},${shade},${shade})`;
        ctx.beginPath();
        ctx.arc(cx - 10 + i * 5, cy + 4 - i * 2, r, 0, Math.PI * 2);
        ctx.fill();
      }
      const sy = cy - 28 + ((Math.sin(a * 1.4) * 0.5 + 0.5) * 56);
      ctx.strokeStyle = '#38bdf8cc';
      ctx.lineWidth = 1.6 + energy * 0.8;
      ctx.beginPath();
      ctx.moveTo(cx - 48, sy);
      ctx.lineTo(cx + 48, sy);
      ctx.stroke();
      return true;
    }

    case 'image_normal': {
      // Tangent-space RGB Normal Sphere (violet/cyan/pink) + rotating normal arrow
      const r = 26;
      const g = ctx.createRadialGradient(cx - 8, cy - 8, 2, cx, cy, r);
      g.addColorStop(0, '#f472b6');
      g.addColorStop(0.5, '#818cf8');
      g.addColorStop(1, '#22d3ee');
      ctx.fillStyle = g;
      ctx.beginPath();
      ctx.arc(cx, cy, r, 0, Math.PI * 2);
      ctx.fill();
      const ang = a * 1.4;
      const nx = cx + Math.cos(ang) * 16;
      const ny = cy + Math.sin(ang) * 16;
      ctx.strokeStyle = '#ffffff';
      ctx.lineWidth = 1.8 + energy * 0.7;
      ctx.beginPath();
      ctx.moveTo(cx, cy);
      ctx.lineTo(nx, ny);
      ctx.stroke();
      ctx.fillStyle = '#ffffff';
      ctx.beginPath();
      ctx.arc(nx, ny, 2.8, 0, Math.PI * 2);
      ctx.fill();
      return true;
    }

    case 'image_edges': {
      // Canny Edge wireframe contour + glowing tracer spark
      ctx.strokeStyle = '#e2e8f0cc';
      ctx.lineWidth = 1.4;
      ctx.beginPath();
      ctx.moveTo(cx - 42, cy + 20);
      ctx.lineTo(cx - 16, cy - 18);
      ctx.lineTo(cx + 4, cy + 6);
      ctx.lineTo(cx + 22, cy - 14);
      ctx.lineTo(cx + 44, cy + 20);
      ctx.closePath();
      ctx.stroke();
      const p = (a * 0.7) % 1;
      const px = cx - 42 + p * 86;
      const py = cy + Math.sin(p * Math.PI * 4) * 16;
      ctx.fillStyle = '#22d3ee';
      ctx.beginPath();
      ctx.arc(px, py, 3 + energy * 1.2, 0, Math.PI * 2);
      ctx.fill();
      return true;
    }

    case 'image_lineart': {
      // Clean ink contour curve being drawn smoothly
      ctx.strokeStyle = '#f8fafc';
      ctx.lineWidth = 1.8;
      ctx.beginPath();
      const maxI = 28;
      const lit = Math.floor(((Math.sin(a * 1.1) * 0.5 + 0.5) * 0.65 + 0.35) * maxI);
      for (let i = 0; i <= lit; i++) {
        const u = i / maxI;
        const x = cx - 44 + u * 88;
        const y = cy + Math.sin(u * Math.PI * 2.5) * 18 * Math.cos(u * 1.2);
        if (i === 0) ctx.moveTo(x, y);
        else ctx.lineTo(x, y);
      }
      ctx.stroke();
      const uTip = lit / maxI;
      ctx.fillStyle = accent;
      ctx.beginPath();
      ctx.arc(cx - 44 + uTip * 88, cy + Math.sin(uTip * Math.PI * 2.5) * 18 * Math.cos(uTip * 1.2), 3 + energy, 0, Math.PI * 2);
      ctx.fill();
      return true;
    }

    case 'image_morphology': {
      // Dilate <-> Erode pulsing rounded shape
      const grow = Math.sin(a * 1.8) * 9;
      ctx.strokeStyle = `${accent}66`;
      ctx.lineWidth = 1.2;
      ctx.setLineDash([3, 3]);
      ctx.strokeRect(cx - 26, cy - 18, 52, 36);
      ctx.setLineDash([]);
      ctx.fillStyle = `${accent}44`;
      ctx.strokeStyle = accent;
      ctx.lineWidth = 1.8;
      ctx.beginPath();
      ctx.roundRect(cx - 22 - grow * 0.6, cy - 14 - grow * 0.4, 44 + grow * 1.2, 28 + grow * 0.8, 6);
      ctx.fill();
      ctx.stroke();
      return true;
    }

    // ── Image · Dimension ───────────────────────────────────────────────────
    case 'image_crop':
    case 'image_crop_content': {
      const inset = 6 + (Math.sin(a * 1.6) * 0.5 + 0.5) * 10;
      ctx.strokeStyle = '#47556988';
      ctx.strokeRect(cx - 44, cy - 26, 88, 52);
      const x0 = cx - 44 + inset;
      const y0 = cy - 26 + inset * 0.6;
      const bw = 88 - inset * 2;
      const bh = 52 - inset * 1.2;
      ctx.fillStyle = `${accent}22`;
      ctx.fillRect(x0, y0, bw, bh);
      ctx.strokeStyle = accent;
      ctx.lineWidth = 2 + energy * 0.6;
      ctx.strokeRect(x0, y0, bw, bh);
      return true;
    }

    case 'image_crop_face': {
      // Face oval + RetinaFace bounding box & landmarks
      ctx.strokeStyle = '#94a3b888';
      ctx.lineWidth = 1.4;
      ctx.beginPath();
      ctx.ellipse(cx, cy, 16, 21, 0, 0, Math.PI * 2);
      ctx.stroke();
      const pulse = Math.sin(a * 2.2) * 2;
      ctx.strokeStyle = '#34d399';
      ctx.lineWidth = 1.8 + energy * 0.6;
      ctx.strokeRect(cx - 24 - pulse, cy - 26 - pulse, 48 + pulse * 2, 52 + pulse * 2);
      // 5 facial landmarks (eyes, nose, mouth corners)
      ctx.fillStyle = '#22d3ee';
      for (const [dx, dy] of [[-6, -5], [6, -5], [0, 1], [-5, 9], [5, 9]]) {
        ctx.beginPath();
        ctx.arc(cx + dx, cy + dy, 2, 0, Math.PI * 2);
        ctx.fill();
      }
      return true;
    }

    case 'image_resize': {
      const s = 0.65 + (Math.sin(a * 1.5) * 0.5 + 0.5) * 0.45;
      ctx.strokeStyle = '#47556988';
      ctx.setLineDash([4, 3]);
      ctx.strokeRect(cx - 42, cy - 24, 84, 48);
      ctx.setLineDash([]);
      ctx.fillStyle = `${accent}28`;
      ctx.strokeStyle = accent;
      ctx.lineWidth = 1.8;
      ctx.fillRect(cx - 42 * s, cy - 24 * s, 84 * s, 48 * s);
      ctx.strokeRect(cx - 42 * s, cy - 24 * s, 84 * s, 48 * s);
      return true;
    }

    case 'image_flip': {
      const flip = Math.cos(a * 1.8);
      ctx.strokeStyle = '#38bdf888';
      ctx.setLineDash([3, 3]);
      ctx.beginPath();
      ctx.moveTo(cx, cy - 28);
      ctx.lineTo(cx, cy + 28);
      ctx.stroke();
      ctx.setLineDash([]);
      ctx.fillStyle = `${accent}44`;
      ctx.strokeStyle = accent;
      ctx.lineWidth = 1.6;
      ctx.fillRect(cx - 32 * Math.abs(flip), cy - 18, 64 * Math.abs(flip), 36);
      ctx.strokeRect(cx - 32 * Math.abs(flip), cy - 18, 64 * Math.abs(flip), 36);
      return true;
    }

    case 'image_rotate': {
      ctx.save();
      ctx.translate(cx, cy);
      ctx.rotate(Math.sin(a * 1.2) * 0.55);
      ctx.fillStyle = `${accent}28`;
      ctx.strokeStyle = accent;
      ctx.lineWidth = 1.7;
      ctx.beginPath();
      ctx.roundRect(-28, -18, 56, 36, 5);
      ctx.fill();
      ctx.stroke();
      ctx.restore();
      return true;
    }

    case 'image_pad': {
      const pad = 6 + (Math.sin(a * 1.5) * 0.5 + 0.5) * 6;
      ctx.fillStyle = `${accent}18`;
      ctx.strokeStyle = `${accent}aa`;
      ctx.lineWidth = 1.4;
      ctx.fillRect(cx - 44, cy - 26, 88, 52);
      ctx.strokeRect(cx - 44, cy - 26, 88, 52);
      ctx.fillStyle = '#0f172a';
      ctx.strokeStyle = '#38bdf8';
      ctx.fillRect(cx - 44 + pad, cy - 26 + pad * 0.6, 88 - pad * 2, 52 - pad * 1.2);
      ctx.strokeRect(cx - 44 + pad, cy - 26 + pad * 0.6, 88 - pad * 2, 52 - pad * 1.2);
      return true;
    }

    case 'image_shift': {
      const dx = Math.sin(a * 1.8) * 16;
      ctx.strokeStyle = '#47556988';
      ctx.strokeRect(cx - 44, cy - 24, 88, 48);
      ctx.fillStyle = `${accent}33`;
      ctx.strokeStyle = accent;
      ctx.fillRect(cx - 24 + dx, cy - 16, 48, 32);
      ctx.strokeRect(cx - 24 + dx, cy - 16, 48, 32);
      return true;
    }

    case 'image_pixelate': {
      const cols = 6;
      const rows = 4;
      const cell = 11;
      const x0 = cx - (cols * cell) / 2;
      const y0 = cy - (rows * cell) / 2;
      for (let r = 0; r < rows; r++) {
        for (let c = 0; c < cols; c++) {
          const v = 0.25 + 0.7 * (0.5 + 0.5 * Math.sin(a * 2.2 + r * 1.3 + c * 0.9));
          ctx.fillStyle = `rgba(56, 189, 248, ${v})`;
          ctx.fillRect(x0 + c * cell, y0 + r * cell, cell - 1.5, cell - 1.5);
        }
      }
      return true;
    }

    // ── Image · Adjust ──────────────────────────────────────────────────────
    case 'image_brightness_contrast':
    case 'image_auto_contrast':
    case 'image_levels': {
      // Animated histogram bars + tone S-curve
      for (let i = 0; i < 12; i++) {
        const bh = 8 + Math.abs(Math.sin(i * 0.6 + a * 1.3)) * 28;
        ctx.fillStyle = `${accent}44`;
        ctx.fillRect(cx - 48 + i * 8, cy + 22 - bh, 6, bh);
      }
      ctx.strokeStyle = '#ffffffcc';
      ctx.lineWidth = 1.8;
      ctx.beginPath();
      for (let i = 0; i <= 20; i++) {
        const u = i / 20;
        const curve = 1 / (1 + Math.exp(-(u - 0.5) * (4 + Math.sin(a * 1.6) * 2.5)));
        const x = cx - 48 + u * 96;
        const y = cy + 22 - curve * 44;
        if (i === 0) ctx.moveTo(x, y);
        else ctx.lineTo(x, y);
      }
      ctx.stroke();
      return true;
    }

    case 'image_hue_saturation':
    case 'image_color_match': {
      const colors = ['#f43f5e', '#f59e0b', '#10b981', '#22d3ee', '#818cf8', '#ec4899'];
      for (let i = 0; i < colors.length; i++) {
        const ang = (i / colors.length) * Math.PI * 2 + a * 0.9;
        ctx.fillStyle = colors[i];
        ctx.beginPath();
        ctx.arc(cx + Math.cos(ang) * 20, cy + Math.sin(ang) * 16, 6.5 + energy * 1.5, 0, Math.PI * 2);
        ctx.fill();
      }
      return true;
    }

    case 'image_grayscale':
    case 'image_invert':
    case 'image_threshold': {
      const wipe = (Math.sin(a * 1.4) * 0.5 + 0.5) * 84;
      ctx.fillStyle = '#38bdf844';
      ctx.fillRect(cx - 42, cy - 22, 84, 44);
      ctx.fillStyle = nodeType === 'image_invert' ? '#f43f5e66' : nodeType === 'image_threshold' ? '#ffffffcc' : '#94a3b888';
      ctx.fillRect(cx - 42, cy - 22, wipe, 44);
      ctx.strokeStyle = '#ffffff';
      ctx.lineWidth = 1.6;
      ctx.beginPath();
      ctx.moveTo(cx - 42 + wipe, cy - 26);
      ctx.lineTo(cx - 42 + wipe, cy + 26);
      ctx.stroke();
      return true;
    }

    // ── Image · Filter ──────────────────────────────────────────────────────
    case 'image_blur':
    case 'image_sharpen':
    case 'image_high_pass': {
      // Animated Gaussian vs sharp impulse curve
      ctx.strokeStyle = accent;
      ctx.lineWidth = 2;
      ctx.beginPath();
      const spread = nodeType === 'image_blur' ? 0.28 + Math.sin(a * 1.6) * 0.08 : 0.09 + Math.sin(a * 1.6) * 0.03;
      for (let i = 0; i <= 32; i++) {
        const u = i / 32 - 0.5;
        const v = Math.exp(-(u * u) / (2 * spread * spread));
        const x = cx + u * 100;
        const y = cy + 20 - v * 40;
        if (i === 0) ctx.moveTo(x, y);
        else ctx.lineTo(x, y);
      }
      ctx.stroke();
      return true;
    }

    case 'image_denoise':
    case 'image_add_noise':
    case 'image_compression': {
      ctx.strokeStyle = `${accent}77`;
      ctx.strokeRect(cx - 42, cy - 24, 84, 48);
      const count = nodeType === 'image_denoise' ? Math.round(6 + (1 - (Math.sin(a * 1.5) * 0.5 + 0.5)) * 22) : 24;
      for (let i = 0; i < count; i++) {
        const px = cx - 38 + ((i * 37 + Math.floor(a * 12)) % 76);
        const py = cy - 20 + ((i * 23 + Math.floor(a * 8)) % 40);
        ctx.fillStyle = i % 2 === 0 ? accent : '#ffffff99';
        ctx.fillRect(px, py, nodeType === 'image_compression' ? 6 : 2.5, nodeType === 'image_compression' ? 6 : 2.5);
      }
      return true;
    }

    // ── Image · Channels & Compose ──────────────────────────────────────────
    case 'image_background':
    case 'image_chroma_key':
    case 'image_opacity': {
      for (let r = 0; r < 4; r++) {
        for (let c = 0; c < 6; c++) {
          ctx.fillStyle = (r + c) % 2 === 0 ? '#1e293b' : '#334155';
          ctx.fillRect(cx - 36 + c * 12, cy - 24 + r * 12, 12, 12);
        }
      }
      const alpha = nodeType === 'image_opacity' ? 0.25 + 0.65 * (0.5 + 0.5 * Math.sin(a * 1.8)) : 0.75;
      ctx.fillStyle = nodeType === 'image_chroma_key' ? `rgba(16, 185, 129, ${alpha})` : `rgba(56, 189, 248, ${alpha})`;
      ctx.beginPath();
      ctx.arc(cx, cy, 18, 0, Math.PI * 2);
      ctx.fill();
      return true;
    }

    case 'image_extract_channel': {
      const ch = ['#ef4444', '#22c55e', '#3b82f6'];
      const spread = 8 + Math.sin(a * 1.6) * 5;
      ch.forEach((col, idx) => {
        ctx.fillStyle = `${col}44`;
        ctx.strokeStyle = col;
        ctx.lineWidth = 1.5;
        ctx.fillRect(cx - 22 + (idx - 1) * spread, cy - 16 + (idx - 1) * 5, 44, 30);
        ctx.strokeRect(cx - 22 + (idx - 1) * spread, cy - 16 + (idx - 1) * 5, 44, 30);
      });
      return true;
    }

    case 'image_overlay':
    case 'images_combine': {
      const off = 6 + (Math.sin(a * 1.6) * 0.5 + 0.5) * 14;
      ctx.fillStyle = '#38bdf833';
      ctx.strokeStyle = '#38bdf8';
      ctx.fillRect(cx - 22 - off, cy - 16, 44, 32);
      ctx.strokeRect(cx - 22 - off, cy - 16, 44, 32);
      ctx.fillStyle = `${accent}44`;
      ctx.strokeStyle = accent;
      ctx.fillRect(cx - 22 + off, cy - 16, 44, 32);
      ctx.strokeRect(cx - 22 + off, cy - 16, 44, 32);
      return true;
    }

    case 'image_add_text': {
      ctx.strokeStyle = `${accent}88`;
      ctx.strokeRect(cx - 44, cy - 24, 88, 48);
      ctx.fillStyle = '#ffffff';
      ctx.font = '700 14px Inter, system-ui, sans-serif';
      ctx.textAlign = 'center';
      ctx.fillText('Aa', cx, cy + 5);
      return true;
    }

    // ── Captions ────────────────────────────────────────────────────────────
    case 'caption_affix':
    case 'caption_clean':
    case 'caption_combine':
    case 'caption_filter':
    case 'caption_replace':
    case 'caption_shuffle':
    case 'caption_template': {
      const pills = [0, 1, 2, 3];
      const active = Math.floor(a * 2.2) % pills.length;
      pills.forEach((p) => {
        const px = cx - 48 + (p % 2) * 50;
        const py = cy - 16 + Math.floor(p / 2) * 20;
        const lit = p === active;
        ctx.fillStyle = lit ? `${accent}55` : '#1e293b';
        ctx.strokeStyle = lit ? '#ffffff' : `${accent}88`;
        ctx.lineWidth = lit ? 1.5 : 1;
        ctx.beginPath();
        ctx.roundRect(px, py, 44, 14, 5);
        ctx.fill();
        ctx.stroke();
      });
      return true;
    }

    // ── Dataset & Video Tools ───────────────────────────────────────────────
    case 'dataset_pair': {
      const gap = 4 + (Math.sin(a * 1.8) * 0.5 + 0.5) * 12;
      ctx.fillStyle = '#22d3ee33';
      ctx.strokeStyle = '#22d3ee';
      ctx.fillRect(cx - 32 - gap, cy - 18, 30, 36);
      ctx.strokeRect(cx - 32 - gap, cy - 18, 30, 36);
      ctx.fillStyle = `${accent}33`;
      ctx.strokeStyle = accent;
      ctx.fillRect(cx + 2 + gap, cy - 18, 30, 36);
      ctx.strokeRect(cx + 2 + gap, cy - 18, 30, 36);
      return true;
    }

    case 'dataset_split': {
      ctx.strokeStyle = accent;
      ctx.lineWidth = 1.6;
      ctx.beginPath();
      ctx.moveTo(cx - 46, cy);
      ctx.lineTo(cx - 6, cy);
      ctx.lineTo(cx + 42, cy - 16);
      ctx.moveTo(cx - 6, cy);
      ctx.lineTo(cx + 42, cy + 16);
      ctx.stroke();
      const t = (a * 0.9) % 1;
      const bx = cx - 6 + t * 48;
      ctx.fillStyle = '#34d399';
      ctx.beginPath();
      ctx.arc(bx, cy - t * 16, 2.8 + energy, 0, Math.PI * 2);
      ctx.fill();
      ctx.fillStyle = '#f59e0b';
      ctx.beginPath();
      ctx.arc(bx, cy + t * 16, 2.8 + energy, 0, Math.PI * 2);
      ctx.fill();
      return true;
    }

    case 'dataset_stats': {
      const bars = [18, 34, 26, 42, 30, 22];
      bars.forEach((bh, i) => {
        const hh = bh * (0.7 + 0.3 * Math.sin(a * 2 + i));
        ctx.fillStyle = i % 2 === 0 ? accent : '#38bdf8';
        ctx.fillRect(cx - 42 + i * 15, cy + 22 - hh, 10, hh);
      });
      return true;
    }

    case 'sheet_merge':
    case 'sheet_split': {
      const gap = nodeType === 'sheet_split' ? 2 + (Math.sin(a * 1.8) * 0.5 + 0.5) * 6 : 2 + (1 - (Math.sin(a * 1.8) * 0.5 + 0.5)) * 6;
      for (let r = 0; r < 2; r++) {
        for (let c = 0; c < 3; c++) {
          ctx.fillStyle = `${accent}44`;
          ctx.strokeStyle = accent;
          ctx.fillRect(cx - 38 + c * (22 + gap), cy - 18 + r * (16 + gap), 20, 14);
          ctx.strokeRect(cx - 38 + c * (22 + gap), cy - 18 + r * (16 + gap), 20, 14);
        }
      }
      return true;
    }

    case 'video_trim': {
      ctx.strokeStyle = `${accent}88`;
      ctx.strokeRect(cx - 48, cy - 16, 96, 32);
      const cut = 12 + (Math.sin(a * 1.5) * 0.5 + 0.5) * 16;
      ctx.fillStyle = `${accent}44`;
      ctx.fillRect(cx - 48 + cut, cy - 16, 96 - cut * 2, 32);
      ctx.strokeStyle = '#f59e0b';
      ctx.lineWidth = 2;
      ctx.beginPath();
      ctx.moveTo(cx - 48 + cut, cy - 22);
      ctx.lineTo(cx - 48 + cut, cy + 22);
      ctx.moveTo(cx + 48 - cut, cy - 22);
      ctx.lineTo(cx + 48 - cut, cy + 22);
      ctx.stroke();
      return true;
    }

    case 'create_image':
    case 'dataset_merge':
    case 'dataset_repeat':
    case 'dataset_sample':
    case 'dataset_sort': {
      for (let i = 0; i < 4; i++) {
        const off = Math.sin(a * 1.8 + i * 0.9) * 5;
        ctx.fillStyle = `${accent}33`;
        ctx.strokeStyle = i === 3 ? '#ffffff' : accent;
        ctx.lineWidth = 1.4;
        ctx.beginPath();
        ctx.roundRect(cx - 36 + i * 16, cy - 16 + off, 28, 32, 4);
        ctx.fill();
        ctx.stroke();
      }
      return true;
    }

    // ── Model Tools & Training / Compute ────────────────────────────────────
    case 'lora_extract':
    case 'lora_merge':
    case 'lora_resize': {
      const rankW = 8 + (Math.sin(a * 1.7) * 0.5 + 0.5) * 8;
      ctx.fillStyle = '#38bdf833';
      ctx.strokeStyle = '#38bdf8';
      ctx.fillRect(cx - 44, cy - 18, 24, 36);
      ctx.strokeRect(cx - 44, cy - 18, 24, 36);
      ctx.fillStyle = `${accent}55`;
      ctx.strokeStyle = accent;
      ctx.fillRect(cx - rankW / 2, cy - 18, rankW, 36);
      ctx.strokeRect(cx - rankW / 2, cy - 18, rankW, 36);
      ctx.fillStyle = '#34d39933';
      ctx.strokeStyle = '#34d399';
      ctx.fillRect(cx + 20, cy - 18, 24, 36);
      ctx.strokeRect(cx + 20, cy - 18, 24, 36);
      return true;
    }

    case 'model_quantize': {
      // Wide FP16 bars compressing into crisp INT8/FP4 quantized cells
      const q = Math.sin(a * 1.6) * 0.5 + 0.5;
      for (let i = 0; i < 4; i++) {
        const bw = 42 - q * 22;
        ctx.fillStyle = q > 0.5 ? '#34d39966' : `${accent}55`;
        ctx.strokeStyle = q > 0.5 ? '#34d399' : accent;
        ctx.fillRect(cx - bw / 2, cy - 20 + i * 11, bw, 8);
        ctx.strokeRect(cx - bw / 2, cy - 20 + i * 11, bw, 8);
      }
      return true;
    }

    case 'model_file':
    case 'model_save': {
      ctx.fillStyle = `${accent}24`;
      ctx.strokeStyle = accent;
      ctx.lineWidth = 1.6;
      ctx.beginPath();
      ctx.roundRect(cx - 26, cy - 20, 52, 40, 7);
      ctx.fill();
      ctx.stroke();
      const prog = (a * 0.9) % 1;
      ctx.fillStyle = '#34d399';
      ctx.fillRect(cx - 18, cy + 8, 36 * prog, 4);
      return true;
    }

    case 'masked_loss': {
      ctx.strokeStyle = '#47556988';
      ctx.strokeRect(cx - 42, cy - 22, 84, 44);
      ctx.fillStyle = `${accent}44`;
      ctx.beginPath();
      ctx.arc(cx, cy, 16 + Math.sin(a * 2) * 3, 0, Math.PI * 2);
      ctx.fill();
      ctx.strokeStyle = '#f43f5e';
      ctx.lineWidth = 1.8;
      ctx.stroke();
      return true;
    }

    case 'merge_signals':
    case 'reroute': {
      ctx.strokeStyle = accent;
      ctx.lineWidth = 1.8;
      ctx.beginPath();
      ctx.moveTo(cx - 48, cy - 14);
      ctx.quadraticCurveTo(cx, cy - 14, cx + 48, cy);
      ctx.moveTo(cx - 48, cy + 14);
      ctx.quadraticCurveTo(cx, cy + 14, cx + 48, cy);
      ctx.stroke();
      const t = (a * 0.95) % 1;
      ctx.fillStyle = '#ffffff';
      ctx.beginPath();
      ctx.arc(cx - 48 + t * 96, cy + (1 - t) * 14 * Math.sin(a * 3), 3 + energy, 0, Math.PI * 2);
      ctx.fill();
      return true;
    }

    // ── Segmentation ───────────────────────────────────────────────────────
    case 'segmentation_model': {
      // Promptable segmenter: prompt tokens arrive from the left, a mask contour tightens around an
      // object while DETR queries (dots) settle on it; the picked query lights up.
      const fx = cx - 40;
      for (let i = 0; i < 4; i++) {
        const t = (a * 0.7 + i * 0.25) % 1;
        ctx.fillStyle = i === 0 ? '#ffffff' : accent;
        ctx.globalAlpha = 0.35 + 0.65 * (1 - t);
        ctx.fillRect(fx - 26 + t * 26, cy - 15 + i * 9, 6, 4);
      }
      ctx.globalAlpha = 1;
      ctx.strokeStyle = '#47556999';
      ctx.lineWidth = 1;
      ctx.strokeRect(cx - 34, cy - 26, 76, 52);
      const tight = 0.5 + 0.5 * Math.sin(a * 1.3);
      ctx.beginPath();
      for (let k = 0; k <= 40; k++) {
        const th = (k / 40) * Math.PI * 2;
        const wob = (1 - tight) * 5 * Math.sin(th * 5 + a * 2);
        const r = 15 + wob + Math.sin(th * 2) * 3;
        const x = cx + 4 + Math.cos(th) * r * 1.25;
        const y = cy + Math.sin(th) * r;
        if (k === 0) ctx.moveTo(x, y);
        else ctx.lineTo(x, y);
      }
      ctx.fillStyle = `${accent}33`;
      ctx.fill();
      ctx.strokeStyle = accent;
      ctx.lineWidth = 1.6 + energy;
      ctx.stroke();
      for (let q = 0; q < 6; q++) {
        const ang = q * 1.05 + a * 0.4;
        const pull = q === 0 ? tight : 0.15;
        const qx = cx + 4 + Math.cos(ang) * 30 * (1 - pull);
        const qy = cy + Math.sin(ang) * 20 * (1 - pull);
        ctx.fillStyle = q === 0 ? '#ffffff' : '#94a3b8aa';
        ctx.beginPath();
        ctx.arc(qx, qy, q === 0 ? 2.6 + energy : 1.8, 0, Math.PI * 2);
        ctx.fill();
      }
      return true;
    }

    case 'segmentation_loss': {
      // Predicted mask vs ground-truth mask: their overlap (IoU) grows as the loss falls.
      const iou = 0.5 + 0.5 * Math.sin(a * 0.9);
      const off = (1 - iou) * 18;
      ctx.lineWidth = 1.5;
      ctx.fillStyle = '#ffffff18';
      ctx.strokeStyle = '#ffffffaa';
      ctx.beginPath();
      ctx.ellipse(cx - 6, cy, 20, 15, 0, 0, Math.PI * 2);
      ctx.fill();
      ctx.stroke();
      ctx.fillStyle = `${accent}33`;
      ctx.strokeStyle = accent;
      ctx.lineWidth = 1.5 + energy;
      ctx.beginPath();
      ctx.ellipse(cx - 6 + off, cy - off * 0.3, 20, 15, 0.15, 0, Math.PI * 2);
      ctx.fill();
      ctx.stroke();
      return true;
    }

    case 'dataset_switch': {
      // Two incoming media streams (A cyan, B violet) routed through a pivoting track switch.
      const phase = 0.5 + 0.5 * Math.sin(a * 0.75);
      const useB = phase > 0.5;
      const trackAY = cy - 16;
      const trackBY = cy + 16;
      const pivotX = cx + 4;

      // Incoming rails A and B + outgoing rail
      ctx.lineWidth = 1.6;
      ctx.strokeStyle = useB ? `${accent}44` : accent;
      ctx.beginPath();
      ctx.moveTo(cx - 42, trackAY);
      ctx.quadraticCurveTo(cx - 10, trackAY, pivotX, cy);
      ctx.stroke();

      ctx.strokeStyle = useB ? '#a78bfa' : '#a78bfa44';
      ctx.beginPath();
      ctx.moveTo(cx - 42, trackBY);
      ctx.quadraticCurveTo(cx - 10, trackBY, pivotX, cy);
      ctx.stroke();

      ctx.strokeStyle = useB ? '#a78bfa' : accent;
      ctx.lineWidth = 2 + energy;
      ctx.beginPath();
      ctx.moveTo(pivotX, cy);
      ctx.lineTo(cx + 42, cy);
      ctx.stroke();

      // Moving sample cards on A, B, and routed output
      for (let i = 0; i < 3; i++) {
        const p = (a * (0.45 + energy * 0.4) + i / 3) % 1;
        const ax = cx - 40 + p * 36;
        const ay = trackAY + (cy - trackAY) * p * p;
        ctx.fillStyle = useB ? `${accent}55` : accent;
        ctx.fillRect(ax - 3, ay - 2.5, 6, 5);

        const bx = cx - 40 + p * 36;
        const by = trackBY + (cy - trackBY) * p * p;
        ctx.fillStyle = useB ? '#a78bfa' : '#a78bfa55';
        ctx.fillRect(bx - 3, by - 2.5, 6, 5);

        const ox = pivotX + p * 36;
        ctx.fillStyle = useB ? '#c4b5fd' : '#ffffff';
        ctx.fillRect(ox - 3.5, cy - 3, 7, 6);
      }

      // Pivoting switch diamond
      ctx.save();
      ctx.translate(pivotX, cy);
      ctx.rotate(Math.PI / 4);
      ctx.fillStyle = '#0f172a';
      ctx.strokeStyle = useB ? '#a78bfa' : accent;
      ctx.lineWidth = 1.8 + energy;
      ctx.fillRect(-6, -6, 12, 12);
      ctx.strokeRect(-6, -6, 12, 12);
      ctx.restore();
      return true;
    }

    case 'noise_schedule_switch': {
      // Timestep PDF curve morphing smoothly between early (high-noise) and late (low-noise) regimes.
      const blend = 0.5 + 0.5 * Math.sin(a * 0.7);
      const x0 = cx - 42;
      const span = 84;
      const baseY = cy + 20;

      // Baseline
      ctx.strokeStyle = '#47556999';
      ctx.lineWidth = 1;
      ctx.beginPath();
      ctx.moveTo(x0, baseY);
      ctx.lineTo(x0 + span, baseY);
      ctx.stroke();

      // Ghost curves A & B
      const drawBell = (mu: number, sigma: number, stroke: string, fill: string, width: number) => {
        ctx.beginPath();
        ctx.moveTo(x0, baseY);
        for (let k = 0; k <= 32; k++) {
          const u = k / 32;
          const z = (u - mu) / sigma;
          const pdf = Math.exp(-0.5 * z * z);
          ctx.lineTo(x0 + u * span, baseY - pdf * 36);
        }
        ctx.lineTo(x0 + span, baseY);
        ctx.closePath();
        ctx.fillStyle = fill;
        ctx.fill();
        ctx.strokeStyle = stroke;
        ctx.lineWidth = width;
        ctx.stroke();
      };

      drawBell(0.28, 0.16, `${accent}55`, `${accent}12`, 1.1);
      drawBell(0.72, 0.16, '#34d39955', '#34d39912', 1.1);
      // Active morphed curve
      const activeMu = 0.28 + (0.72 - 0.28) * blend;
      drawBell(activeMu, 0.15, blend > 0.5 ? '#34d399' : accent, blend > 0.5 ? '#34d39933' : `${accent}33`, 1.8 + energy);

      // Sweeping phase cursor
      const curX = x0 + activeMu * span;
      ctx.strokeStyle = '#ffffffaa';
      ctx.lineWidth = 1.1;
      ctx.setLineDash([2, 2]);
      ctx.beginPath();
      ctx.moveTo(curX, baseY - 38);
      ctx.lineTo(curX, baseY + 2);
      ctx.stroke();
      ctx.setLineDash([]);
      return true;
    }

    case 'loss_gate': {
      // Loss waveform approaching a threshold line; when below it, the gate shutter opens.
      const x0 = cx - 42;
      const span = 84;
      const threshY = cy + 2;
      const open = 0.5 + 0.5 * Math.sin(a * 0.85);

      // Threshold line
      ctx.strokeStyle = '#ffffff66';
      ctx.lineWidth = 1;
      ctx.setLineDash([3, 3]);
      ctx.beginPath();
      ctx.moveTo(x0, threshY);
      ctx.lineTo(x0 + span, threshY);
      ctx.stroke();
      ctx.setLineDash([]);

      // Waveform
      ctx.beginPath();
      for (let k = 0; k <= 36; k++) {
        const u = k / 36;
        const y = cy - 16 + u * 30 + Math.sin(u * 9 + a * 1.4) * 3.5;
        if (k === 0) ctx.moveTo(x0 + u * span, y);
        else ctx.lineTo(x0 + u * span, y);
      }
      ctx.strokeStyle = open > 0.5 ? '#34d399' : accent;
      ctx.lineWidth = 1.8 + energy;
      ctx.stroke();

      // Sliding gate valve in center
      const gap = 4 + open * 16;
      ctx.strokeStyle = '#ffffff';
      ctx.lineWidth = 2;
      ctx.beginPath();
      ctx.moveTo(cx, cy - 22);
      ctx.lineTo(cx, cy - gap * 0.5);
      ctx.moveTo(cx, cy + gap * 0.5);
      ctx.lineTo(cx, cy + 22);
      ctx.stroke();

      if (open > 0.45) {
        const px = cx + ((a * (0.8 + energy * 0.5)) % 1) * 38;
        ctx.fillStyle = '#34d399';
        ctx.beginPath();
        ctx.arc(px, cy, 2.8 + energy, 0, Math.PI * 2);
        ctx.fill();
      }
      return true;
    }

    case 'training_guard': {
      // Shield frame enclosing a live EMA floor and spike-catching pulse.
      ctx.beginPath();
      ctx.moveTo(cx, cy - 26);
      ctx.lineTo(cx + 26, cy - 16);
      ctx.lineTo(cx + 26, cy + 4);
      ctx.quadraticCurveTo(cx + 26, cy + 22, cx, cy + 28);
      ctx.quadraticCurveTo(cx - 26, cy + 22, cx - 26, cy + 4);
      ctx.lineTo(cx - 26, cy - 16);
      ctx.closePath();
      ctx.fillStyle = `${accent}1c`;
      ctx.fill();
      ctx.strokeStyle = accent;
      ctx.lineWidth = 1.7 + energy;
      ctx.stroke();

      // Best-EMA floor line
      ctx.strokeStyle = '#ffffff55';
      ctx.lineWidth = 1;
      ctx.setLineDash([2, 2]);
      ctx.beginPath();
      ctx.moveTo(cx - 18, cy + 8);
      ctx.lineTo(cx + 18, cy + 8);
      ctx.stroke();
      ctx.setLineDash([]);

      // Stabilized loss trace with dampened spike
      ctx.beginPath();
      for (let k = 0; k <= 24; k++) {
        const u = k / 24;
        const x = cx - 18 + u * 36;
        const spike = Math.exp(-Math.pow((u - ((a * 0.25) % 1)) * 12, 2)) * 10;
        const y = cy + 6 - u * 4 - spike * (0.4 + 0.4 * energy) + Math.sin(u * 10 + a * 2) * 1.6;
        if (k === 0) ctx.moveTo(x, y);
        else ctx.lineTo(x, y);
      }
      ctx.strokeStyle = '#ffffff';
      ctx.lineWidth = 1.6;
      ctx.stroke();
      return true;
    }

    default:
      void w;
      void h;
      return false;
  }
}

/** Patch Plan: fine tokens merging into coarse ones as the noise rises, beside a noise gauge. */
function drawPatchPlan(ctx: CanvasRenderingContext2D, cx: number, cy: number, a: number, energy: number, accent: string): boolean {
  const merge = Math.sin(a * 0.9) * 0.5 + 0.5; // 1: high noise, coarse tokens
  const cell = 9, gap = 2.2 * (1 - merge) + 0.4, n = 8;
  const x0 = cx - (n * cell) / 2 - 8, y0 = cy - (n * cell) / 2;
  ctx.save();
  for (let frame = 1; frame >= 0; frame--) {
    // a second frame behind: paired latent steps share one token when merged
    const shift = frame * 6 * (1 - merge);
    ctx.globalAlpha = frame ? 0.35 : 1;
    for (let by = 0; by < n; by += 2) {
      for (let bx = 0; bx < n; bx += 2) {
        const wave = Math.sin(a * 2 + (bx + by) * 0.45) * 0.5 + 0.5;
        ctx.fillStyle = accent;
        ctx.globalAlpha = (frame ? 0.25 : 0.45) + wave * 0.35 * (0.4 + Math.min(1, energy));
        for (let j = 0; j < 2; j++) {
          for (let i = 0; i < 2; i++) {
            const px = x0 + shift + (bx + i) * cell + (i ? -gap / 2 * merge : 0);
            const py = y0 - shift + (by + j) * cell + (j ? -gap / 2 * merge : 0);
            const size = cell - gap + (merge * gap) / 2;
            ctx.fillRect(px, py, size, size);
          }
        }
      }
    }
  }
  ctx.globalAlpha = 1;
  ctx.strokeStyle = 'rgba(255,255,255,0.55)';
  ctx.lineWidth = 1;
  ctx.strokeRect(x0 - 2, y0 - 2, n * cell + 3, n * cell + 3);
  const gx = cx + (n * cell) / 2 + 2, gh = n * cell;
  ctx.fillStyle = 'rgba(255,255,255,0.12)';
  ctx.fillRect(gx, y0, 5, gh);
  ctx.fillStyle = accent;
  ctx.fillRect(gx, y0 + gh * (1 - merge), 5, gh * merge);
  ctx.restore();
  return true;
}

/** Merged Middle: tokens travel through native blocks, a middle on one token per 2 x 2, and native blocks again. */
function drawMergedMiddle(ctx: CanvasRenderingContext2D, cx: number, cy: number, a: number, energy: number, accent: string): boolean {
  const cell = 7, half = 52;
  const grid = (x: number, n: number, size: number, gap: number, strong: number) => {
    for (let j = 0; j < n; j++) {
      for (let i = 0; i < n; i++) {
        ctx.globalAlpha = 0.25 + strong * 0.6;
        ctx.fillRect(x + (i - n / 2) * size + gap / 2, cy + (j - n / 2) * size + gap / 2, size - gap, size - gap);
      }
    }
  };
  ctx.save();
  const at = ((a * 0.25) % 1 + 1) % 1; // where the pass is now
  const lit = (place: number) => Math.max(0, 1 - Math.abs(at - place) * 4) * (0.5 + Math.min(1, energy) * 0.5);
  ctx.fillStyle = 'rgba(226,232,240,0.9)';
  grid(cx - half, 4, cell, 1.6, lit(0.12));
  grid(cx + half, 4, cell, 1.6, lit(0.88));
  ctx.fillStyle = accent;
  for (const [offset, place] of [[-17, 0.36], [0, 0.5], [17, 0.64]]) {
    ctx.save();
    ctx.translate(offset, 0);
    grid(cx, 2, cell, 1.6, lit(place));
    ctx.restore();
  }
  ctx.globalAlpha = 0.8;
  ctx.beginPath();
  ctx.arc(cx - half + at * half * 2, cy + 24, 2.4, 0, Math.PI * 2);
  ctx.fill();
  ctx.globalAlpha = 0.25;
  ctx.fillRect(cx - half, cy + 23.5, half * 2, 1);
  ctx.restore();
  return true;
}

/** Spatial Plato's Key: a flat cell receives the key and its four tokens become different again. */
function drawSpatialKey(ctx: CanvasRenderingContext2D, cx: number, cy: number, a: number, energy: number, accent: string): boolean {
  const open = Math.sin(a * 0.9) * 0.5 + 0.5; // 0: flat cell, 1: detail restored
  const size = 21, gx = cx + 26;
  ctx.save();
  ctx.fillStyle = accent;
  const tone = [0.95, 0.35, 0.2, 0.75];
  for (let k = 0; k < 4; k++) {
    const i = k % 2, j = k >> 1, gap = 0.5 + open * 2;
    ctx.globalAlpha = 0.56 + (tone[k] - 0.56) * open * (0.7 + Math.min(1, energy) * 0.3); // the mean stays the same
    ctx.fillRect(gx + (i - 1) * size + gap / 2, cy + (j - 1) * size + gap / 2, size - gap, size - gap);
  }
  ctx.globalAlpha = 1;
  ctx.strokeStyle = 'rgba(255,255,255,0.5)';
  ctx.lineWidth = 1;
  ctx.strokeRect(gx - size - 2, cy - size - 2, size * 2 + 4, size * 2 + 4);
  const kx = cx - 44 + open * 8;
  ctx.strokeStyle = accent;
  ctx.lineWidth = 3;
  ctx.beginPath();
  ctx.arc(kx, cy, 9, 0, Math.PI * 2);
  ctx.moveTo(kx + 9, cy);
  ctx.lineTo(kx + 34, cy);
  ctx.moveTo(kx + 25, cy);
  ctx.lineTo(kx + 25, cy + 7);
  ctx.moveTo(kx + 32, cy);
  ctx.lineTo(kx + 32, cy + 9);
  ctx.stroke();
  ctx.restore();
  return true;
}

/** Distill from Base: the frozen base sends its prediction to the trained model; the gap between them closes. */
function drawDistillFromBase(ctx: CanvasRenderingContext2D, cx: number, cy: number, a: number, energy: number, accent: string): boolean {
  const left = cx - 30, right = cx + 30, r = 15;
  ctx.save();
  ctx.lineWidth = 1.6;
  ctx.strokeStyle = 'rgba(148,163,184,0.9)';
  ctx.setLineDash([3, 3]);
  ctx.beginPath();
  ctx.arc(left, cy, r, 0, Math.PI * 2);
  ctx.stroke();
  ctx.setLineDash([]);
  ctx.fillStyle = 'rgba(148,163,184,0.25)';
  ctx.beginPath();
  ctx.arc(left, cy, r - 4, 0, Math.PI * 2);
  ctx.fill();
  const pulse = 1 + Math.sin(a * 3) * 0.06 * (0.5 + Math.min(1, energy));
  ctx.strokeStyle = accent;
  ctx.beginPath();
  ctx.arc(right, cy, r * pulse, 0, Math.PI * 2);
  ctx.stroke();
  for (let k = 0; k < 6; k++) {
    const t = ((a * 0.6 + k / 6) % 1 + 1) % 1;
    const x = left + r + t * (right - left - 2 * r);
    const y = cy - Math.sin(t * Math.PI) * 14;
    ctx.globalAlpha = Math.sin(t * Math.PI);
    ctx.fillStyle = accent;
    ctx.beginPath();
    ctx.arc(x, y, 2 + Math.min(1, energy), 0, Math.PI * 2);
    ctx.fill();
  }
  ctx.globalAlpha = 1;
  const gapNow = 10 * (Math.cos(a * 0.7) * 0.5 + 0.5);
  ctx.strokeStyle = 'rgba(255,255,255,0.6)';
  ctx.beginPath();
  ctx.moveTo(cx - gapNow, cy + 26);
  ctx.lineTo(cx + gapNow, cy + 26);
  ctx.stroke();
  ctx.restore();
  return true;
}
