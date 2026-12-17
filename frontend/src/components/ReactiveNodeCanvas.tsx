import { useEffect, useRef, useState } from 'react';
import { drawExtraNodeArt } from './ReactiveNodeExtraArt';

interface ReactiveNodeCanvasProps {
  nodeType: string;
  accent: string;
  isCore: boolean;
  isPulsing: boolean;
  isRunning: boolean;
}

function project3D(x: number, y: number, z: number, cx: number, cy: number, fov = 175) {
  const scale = fov / (fov + z + 90);
  return { x: cx + x * scale, y: cy + y * scale, scale };
}

function rotXY(x: number, y: number, z: number, ax: number, ay: number) {
  const cy = Math.cos(ay);
  const sy = Math.sin(ay);
  const x1 = x * cy - z * sy;
  const z1 = x * sy + z * cy;
  const cx = Math.cos(ax);
  const sx = Math.sin(ax);
  const y2 = y * cx - z1 * sx;
  const z2 = y * sx + z1 * cx;
  return { x: x1, y: y2, z: z2 };
}

/**
 * 32 Exclusive, Didactic, Continuously Looping 3D Procedural Node Animations.
 * Every single LatentFlow node type has its own unique visual metaphor that teaches
 * what that module does in the pipeline.
 * - Gentle ambient loop when idle (throttled ~24fps for low CPU), silky 60fps when running/hovered
 * - Smoothly boosts energy/speed via a ref when the node receives a live execution pulse
 * - Respects Settings -> Animation Mode = 'off' (renders 1 crisp static frame, 0% CPU)
 */
export function ReactiveNodeCanvas({
  nodeType,
  accent,
  isCore,
  isPulsing,
  isRunning,
}: ReactiveNodeCanvasProps) {
  const canvasRef = useRef<HTMLCanvasElement | null>(null);
  const [hovered, setHovered] = useState(false);
  const phaseRef = useRef(0.8);
  const boostRef = useRef(0);
  const isPulsingRef = useRef(isPulsing);
  const isRunningRef = useRef(isRunning);
  const hoveredRef = useRef(hovered);
  isPulsingRef.current = isPulsing;
  isRunningRef.current = isRunning;
  hoveredRef.current = hovered;

  useEffect(() => {
    const canvas = canvasRef.current;
    if (!canvas) return;
    const ctx = canvas.getContext('2d');
    if (!ctx) return;

    const dpr = Math.min(window.devicePixelRatio || 1, 2);
    const w = 260;
    const h = 112;
    if (canvas.width !== w * dpr || canvas.height !== h * dpr) {
      canvas.width = w * dpr;
      canvas.height = h * dpr;
    }

    let rafId = 0;

    const drawFrame = (a: number, energy: number) => {
      ctx.save();
      ctx.scale(dpr, dpr);
      ctx.clearRect(0, 0, w, h);

      const cx = w / 2;
      const cy = h / 2;

      // Subtle radial aura
      const auraAlpha = Math.min(255, Math.round((isCore ? 0.22 : 0.14) * 255 + energy * 48))
        .toString(16)
        .padStart(2, '0');
      const grad = ctx.createRadialGradient(cx, cy, 4, cx, cy, isCore ? 98 : 74);
      grad.addColorStop(0, `${accent}${auraAlpha}`);
      grad.addColorStop(0.65, `${accent}0a`);
      grad.addColorStop(1, 'transparent');
      ctx.fillStyle = grad;
      ctx.fillRect(0, 0, w, h);

      if (isCore) {
        ctx.strokeStyle = `${accent}1c`;
        ctx.lineWidth = 0.8;
        for (let gx = -5; gx <= 5; gx++) {
          ctx.beginPath();
          ctx.moveTo(cx + gx * 18, h);
          ctx.lineTo(cx + gx * 9, cy + 18);
          ctx.stroke();
        }
      }

      switch (nodeType) {
        // ============================================================
        // MODELS (3)
        // ============================================================
        case 'dit_model': {
          // Generative Backbone: 3D Attention Hypercube + pulsing latent core
          const pts: Array<{ x: number; y: number; z: number }> = [];
          const s = 26;
          for (const sx of [-1, 1]) {
            for (const sy of [-1, 1]) {
              for (const sz of [-1, 1]) {
                pts.push(rotXY(sx * s, sy * s, sz * s, a * 0.55, a * 0.9));
              }
            }
          }
          const edges = [
            [0, 1], [2, 3], [4, 5], [6, 7],
            [0, 2], [1, 3], [4, 6], [5, 7],
            [0, 4], [1, 5], [2, 6], [3, 7],
          ];
          ctx.strokeStyle = accent;
          ctx.globalAlpha = 0.72 + energy * 0.25;
          ctx.lineWidth = 1.3 + energy * 0.6;
          for (const [i, j] of edges) {
            const p1 = project3D(pts[i].x, pts[i].y, pts[i].z, cx, cy);
            const p2 = project3D(pts[j].x, pts[j].y, pts[j].z, cx, cy);
            ctx.beginPath();
            ctx.moveTo(p1.x, p1.y);
            ctx.lineTo(p2.x, p2.y);
            ctx.stroke();
          }
          ctx.globalAlpha = 1;
          const r = 7 + Math.sin(a * 3.2) * 1.8 + energy * 2.5;
          ctx.fillStyle = '#ffffff';
          ctx.beginPath();
          ctx.arc(cx, cy, 3.2, 0, Math.PI * 2);
          ctx.fill();
          ctx.strokeStyle = accent;
          ctx.lineWidth = 1.4;
          ctx.beginPath();
          ctx.arc(cx, cy, r, 0, Math.PI * 2);
          ctx.stroke();
          break;
        }

        case 'lora_adapter': {
          // LoRA / Adapter: Dual Low-Rank Matrix Planes (A × B) + rank beams
          for (let side = -1; side <= 1; side += 2) {
            ctx.beginPath();
            const corners = [[-14, -22, 0], [14, -22, 0], [14, 22, 0], [-14, 22, 0]];
            corners.forEach(([x, y, z], idx) => {
              const p = rotXY(x, y, z, 0.3, Math.sin(a * 0.9) * 0.55 * side + side * 0.35);
              const pr = project3D(p.x + side * 32, p.y, p.z, cx, cy);
              if (idx === 0) ctx.moveTo(pr.x, pr.y);
              else ctx.lineTo(pr.x, pr.y);
            });
            ctx.closePath();
            ctx.fillStyle = `${accent}24`;
            ctx.fill();
            ctx.strokeStyle = accent;
            ctx.lineWidth = 1.4;
            ctx.stroke();
          }
          for (let k = -1; k <= 1; k++) {
            const yOff = k * 11;
            ctx.strokeStyle = `${accent}88`;
            ctx.lineWidth = 1;
            ctx.beginPath();
            ctx.moveTo(cx - 16, cy + yOff);
            ctx.lineTo(cx + 16, cy + yOff);
            ctx.stroke();
            const px = cx - 16 + ((a * 18 + (k + 2) * 10) % 32);
            ctx.fillStyle = '#ffffff';
            ctx.beginPath();
            ctx.arc(px, cy + yOff, 1.8, 0, Math.PI * 2);
            ctx.fill();
          }
          break;
        }

        case 'tensor_adapter': {
          // Tensor Adapter / Projection: Dimension Bridge (Left Grid D1 -> Right Grid D2)
          const drawGrid = (xCenter: number, cols: number, rows: number, sz: number) => {
            const sx = xCenter - ((cols - 1) * sz) / 2;
            const sy = cy - ((rows - 1) * sz) / 2;
            for (let r = 0; r < rows; r++) {
              for (let c = 0; c < cols; c++) {
                ctx.fillStyle = `${accent}aa`;
                ctx.beginPath();
                ctx.arc(sx + c * sz, sy + r * sz, 2.1, 0, Math.PI * 2);
                ctx.fill();
              }
            }
          };
          drawGrid(cx - 50, 3, 4, 11);
          drawGrid(cx + 50, 4, 3, 12);
          for (let i = 0; i < 6; i++) {
            const y1 = cy - 18 + i * 7;
            const y2 = cy - 14 + (i % 3) * 14;
            ctx.strokeStyle = `${accent}55`;
            ctx.lineWidth = 0.9;
            ctx.beginPath();
            ctx.moveTo(cx - 34, y1);
            ctx.lineTo(cx + 32, y2);
            ctx.stroke();
            const u = (a * 0.6 + i * 0.17) % 1;
            ctx.fillStyle = '#ffffff';
            ctx.beginPath();
            ctx.arc(cx - 34 + u * 66, y1 + (y2 - y1) * u, 1.8, 0, Math.PI * 2);
            ctx.fill();
          }
          break;
        }

        // ============================================================
        // DATA (7)
        // ============================================================
        case 'dataset_loader': {
          // Dataset Loader: Folder/Vault Cube on left streaming media cards + caption bars right
          ctx.fillStyle = `${accent}26`;
          ctx.strokeStyle = accent;
          ctx.lineWidth = 1.4;
          ctx.beginPath();
          ctx.roundRect(28, cy - 22, 34, 44, 5);
          ctx.fill();
          ctx.stroke();
          // Folder tab
          ctx.fillStyle = accent;
          ctx.fillRect(32, cy - 26, 14, 4);
          // Streaming media cards moving right
          for (let i = 0; i < 4; i++) {
            const prog = (i * 0.25 + a * 0.28) % 1;
            const x = 68 + prog * 160;
            const alpha = Math.sin(prog * Math.PI);
            ctx.globalAlpha = Math.max(0.1, alpha);
            ctx.fillStyle = `${accent}22`;
            ctx.strokeStyle = prog > 0.35 && prog < 0.65 ? '#ffffffdd' : `${accent}bb`;
            ctx.lineWidth = 1.2;
            ctx.beginPath();
            ctx.roundRect(x - 14, cy - 18, 28, 26, 4);
            ctx.fill();
            ctx.stroke();
            // Sidecar .txt caption bar underneath
            ctx.fillStyle = '#ffffffaa';
            ctx.fillRect(x - 10, cy + 12, 20, 3);
          }
          ctx.globalAlpha = 1;
          break;
        }

        case 'bucket_planner': {
          // Bucket Planner: 3 Aspect-Ratio Bins (16:9, 1:1, 9:16) with snapping media frames
          const bins: Array<{ x: number; bw: number; bh: number }> = [
            { x: cx - 64, bw: 40, bh: 24 }, // 16:9 landscape
            { x: cx, bw: 32, bh: 32 },      // 1:1 square
            { x: cx + 64, bw: 24, bh: 40 }, // 9:16 portrait
          ];
          const activeBin = Math.floor(a * 0.9) % 3;
          bins.forEach((b, idx) => {
            const isAct = idx === activeBin;
            ctx.fillStyle = isAct ? `${accent}30` : `${accent}14`;
            ctx.strokeStyle = isAct ? '#ffffffdd' : `${accent}88`;
            ctx.lineWidth = isAct ? 1.6 : 1.1;
            ctx.beginPath();
            ctx.roundRect(b.x - b.bw / 2, cy - b.bh / 2 + 4, b.bw, b.bh, 4);
            ctx.fill();
            ctx.stroke();
          });
          // Dropping item into active bucket
          const drop = (a * 0.9) % 1;
          const target = bins[activeBin];
          const py = 12 + drop * (cy + 4 - 12);
          ctx.fillStyle = '#ffffff';
          ctx.beginPath();
          ctx.roundRect(target.x - target.bw * 0.28, py - 4, target.bw * 0.56, 8, 2);
          ctx.fill();
          break;
        }

        case 'dataset_augment': {
          // Augment & Bucket: Animated Dynamic Crop Frame + Mirror Axis + RGB Color Orbs
          const morph = Math.sin(a * 1.4);
          const bw = 56 + morph * 10;
          const bh = 46 - morph * 8;
          ctx.strokeStyle = `${accent}88`;
          ctx.setLineDash([4, 3]);
          ctx.lineWidth = 1.1;
          ctx.strokeRect(cx - 38, cy - 30, 76, 60);
          ctx.setLineDash([]);
          ctx.fillStyle = `${accent}1e`;
          ctx.strokeStyle = '#ffffffdd';
          ctx.lineWidth = 1.5;
          ctx.beginPath();
          ctx.roundRect(cx - bw / 2, cy - bh / 2, bw, bh, 4);
          ctx.fill();
          ctx.stroke();
          ctx.strokeStyle = `${accent}cc`;
          ctx.lineWidth = 1;
          ctx.beginPath();
          ctx.moveTo(cx, cy - bh / 2 - 6);
          ctx.lineTo(cx, cy + bh / 2 + 6);
          ctx.stroke();
          const rgb = ['#fb7185', '#34d399', '#38bdf8'];
          rgb.forEach((col, i) => {
            const ang = a * 2 + i * 2.1;
            ctx.fillStyle = col;
            ctx.beginPath();
            ctx.arc(cx + Math.cos(ang) * 14, cy + Math.sin(ang) * 9, 2.3, 0, Math.PI * 2);
            ctx.fill();
          });
          break;
        }

        case 'dataset_filter': {
          // Dataset Filter: Sieve Gate — accepted items pass right (green), rejected drop down (red)
          ctx.strokeStyle = `${accent}aa`;
          ctx.lineWidth = 1.6;
          ctx.beginPath();
          ctx.moveTo(cx, 18);
          ctx.lineTo(cx, h - 18);
          ctx.stroke();
          for (let i = 0; i < 14; i++) {
            const prog = (i / 14 + a * 0.3) % 1;
            const x = 24 + prog * (w - 48);
            const kept = i % 3 !== 0;
            const y = kept
              ? cy + Math.sin(i * 2.1) * 14
              : prog < 0.5
                ? cy + Math.sin(i * 2.1) * 14
                : cy + (prog - 0.5) * 90;
            ctx.fillStyle = kept ? '#34d399' : '#fb7185';
            ctx.beginPath();
            ctx.arc(x, y, 2.6, 0, Math.PI * 2);
            ctx.fill();
          }
          break;
        }

        case 'video_frame_extractor': {
          // Video Frame Extractor: Gliding Filmstrip with Sprockets + Extracted Frame Pop-Out
          ctx.strokeStyle = `${accent}99`;
          ctx.lineWidth = 1.2;
          ctx.beginPath();
          ctx.moveTo(16, cy - 20);
          ctx.lineTo(w - 16, cy - 20);
          ctx.moveTo(16, cy + 20);
          ctx.lineTo(w - 16, cy + 20);
          ctx.stroke();
          for (let i = 0; i < 6; i++) {
            const x = ((i * 44 + a * 30) % (w + 20)) - 20;
            const isCenter = Math.abs(x - cx) < 22;
            const lift = isCenter ? -10 : 0;
            ctx.fillStyle = isCenter ? `${accent}44` : `${accent}1a`;
            ctx.strokeStyle = isCenter ? '#ffffff' : `${accent}aa`;
            ctx.lineWidth = isCenter ? 1.6 : 1;
            ctx.beginPath();
            ctx.roundRect(x - 16, cy - 14 + lift, 32, 28, 3);
            ctx.fill();
            ctx.stroke();
            ctx.fillStyle = `${accent}88`;
            ctx.fillRect(x - 3, cy - 19, 6, 3);
            ctx.fillRect(x - 3, cy + 16, 6, 3);
          }
          break;
        }

        case 'latent_cache': {
          // Latent & Embed Cache: 3D Stacked Disk Platter Vault + locking data shards
          for (let lv = 0; lv < 3; lv++) {
            const y = cy + 18 - lv * 16;
            const active = Math.floor(a * 1.6) % 3 === lv;
            ctx.fillStyle = active ? `${accent}33` : `${accent}16`;
            ctx.strokeStyle = active ? '#ffffffdd' : `${accent}99`;
            ctx.lineWidth = active ? 1.5 : 1.1;
            ctx.beginPath();
            ctx.ellipse(cx, y, 36, 9, 0, 0, Math.PI * 2);
            ctx.fill();
            ctx.stroke();
          }
          const cyc = (a * 0.8) % 1;
          ctx.fillStyle = '#ffffff';
          ctx.beginPath();
          ctx.arc(cx - 56 + cyc * 56, cy - 22 + cyc * 22, 2.4, 0, Math.PI * 2);
          ctx.fill();
          break;
        }

        case 'save_to_disk': {
          // Save to Disk: Incoming Data Packets Writing Down into Disk Platter
          ctx.fillStyle = `${accent}1e`;
          ctx.strokeStyle = `${accent}bb`;
          ctx.lineWidth = 1.4;
          ctx.beginPath();
          ctx.ellipse(cx, h - 22, 38, 9, 0, 0, Math.PI * 2);
          ctx.fill();
          ctx.stroke();
          for (let i = 0; i < 5; i++) {
            const prog = (i / 5 + a * 0.45) % 1;
            const y = 18 + prog * (h - 42);
            const x = cx + Math.sin(i * 1.9) * 18;
            ctx.fillStyle = prog > 0.72 ? '#ffffff' : accent;
            ctx.globalAlpha = 0.4 + prog * 0.6;
            ctx.beginPath();
            ctx.roundRect(x - 4, y - 2, 8, 4, 2);
            ctx.fill();
          }
          ctx.globalAlpha = 1;
          break;
        }

        // ============================================================
        // ENCODERS (4)
        // ============================================================
        case 'vae_encoder': {
          // VAE Encoder: Large RGB Pixel Grid (Left) -> Compressing Funnel -> Compact Latent Cube (Right)
          // Left RGB grid
          for (let r = 0; r < 4; r++) {
            for (let c = 0; c < 4; c++) {
              ctx.fillStyle = `${accent}${((r + c) % 2 === 0 ? '44' : '22')}`;
              ctx.fillRect(28 + c * 9, cy - 18 + r * 9, 7, 7);
            }
          }
          // Funnel trapezoid lines
          ctx.strokeStyle = `${accent}88`;
          ctx.lineWidth = 1.2;
          ctx.beginPath();
          ctx.moveTo(68, cy - 20);
          ctx.lineTo(176, cy - 8);
          ctx.moveTo(68, cy + 20);
          ctx.lineTo(176, cy + 8);
          ctx.stroke();
          // Compressing particles flowing left -> right
          for (let i = 0; i < 14; i++) {
            const prog = (i / 14 + a * 0.42) % 1;
            const x = 68 + prog * 110;
            const spread = (1 - prog) * 16 + 3;
            const y = cy + Math.sin(i * 2.3 + a * 2) * spread;
            ctx.fillStyle = prog > 0.75 ? '#ffffff' : accent;
            ctx.beginPath();
            ctx.arc(x, y, 2.2 - prog * 0.6, 0, Math.PI * 2);
            ctx.fill();
          }
          // Compact glowing latent cube on right
          ctx.fillStyle = `${accent}44`;
          ctx.strokeStyle = '#ffffffdd';
          ctx.lineWidth = 1.5;
          ctx.beginPath();
          ctx.roundRect(182, cy - 11, 22, 22, 4);
          ctx.fill();
          ctx.stroke();
          break;
        }

        case 'vae_decoder': {
          // VAE Decoder: Compact Latent Cube (Left) -> Expanding Upsample -> Sharp RGB Frame (Right)
          ctx.fillStyle = `${accent}44`;
          ctx.strokeStyle = '#ffffffdd';
          ctx.lineWidth = 1.5;
          ctx.beginPath();
          ctx.roundRect(38, cy - 11, 22, 22, 4);
          ctx.fill();
          ctx.stroke();
          // Expanding rays
          ctx.strokeStyle = `${accent}88`;
          ctx.lineWidth = 1.2;
          ctx.beginPath();
          ctx.moveTo(64, cy - 8);
          ctx.lineTo(172, cy - 22);
          ctx.moveTo(64, cy + 8);
          ctx.lineTo(172, cy + 22);
          ctx.stroke();
          for (let i = 0; i < 14; i++) {
            const prog = (i / 14 + a * 0.42) % 1;
            const x = 64 + prog * 108;
            const spread = prog * 18 + 3;
            const y = cy + Math.sin(i * 2.1 - a * 2) * spread;
            ctx.fillStyle = prog > 0.75 ? '#ffffff' : accent;
            ctx.beginPath();
            ctx.arc(x, y, 1.6 + prog * 0.9, 0, Math.PI * 2);
            ctx.fill();
          }
          // Full reconstructed image frame on right
          ctx.fillStyle = `${accent}24`;
          ctx.strokeStyle = '#ffffffdd';
          ctx.lineWidth = 1.4;
          ctx.beginPath();
          ctx.roundRect(178, cy - 22, 44, 44, 5);
          ctx.fill();
          ctx.stroke();
          break;
        }

        case 'text_encoder': {
          // LLM / VLM / Text Encoder: Prompt Tokens being sliced -> Attention Beams -> Vertical Embedding Vector Matrix
          const tokColors = ['#a78bfa', '#38bdf8', '#34d399', '#f472b6'];
          const activeTok = Math.floor(a * 1.8) % 4;
          // Left: 4 glowing token chips stacked vertically
          for (let i = 0; i < 4; i++) {
            const ty = cy - 28 + i * 16;
            const tw = 26 + ((i * 11) % 14);
            const isAct = i === activeTok;
            ctx.fillStyle = isAct ? `${tokColors[i]}44` : `${tokColors[i]}1e`;
            ctx.strokeStyle = isAct ? '#ffffffdd' : `${tokColors[i]}aa`;
            ctx.lineWidth = isAct ? 1.5 : 1;
            ctx.beginPath();
            ctx.roundRect(22, ty, tw, 11, 3.5);
            ctx.fill();
            ctx.stroke();
            // Inner mini token dashes
            ctx.fillStyle = isAct ? '#ffffff' : `${tokColors[i]}cc`;
            ctx.fillRect(26, ty + 4.5, tw - 8, 2);

            // Attention beam from active token -> embedding vector matrix on right
            ctx.strokeStyle = isAct ? `${tokColors[i]}cc` : `${accent}26`;
            ctx.lineWidth = isAct ? 1.4 : 0.8;
            ctx.beginPath();
            ctx.moveTo(22 + tw + 2, ty + 5.5);
            ctx.bezierCurveTo(106, ty + 5.5, 118, cy + (i - 1.5) * 8, 146, cy + (i - 1.5) * 14);
            ctx.stroke();
            if (isAct) {
              const u = (a * 1.8) % 1;
              const bx = 22 + tw + 2 + u * (146 - (22 + tw + 2));
              const by = ty + 5.5 + (cy + (i - 1.5) * 14 - (ty + 5.5)) * u;
              ctx.fillStyle = '#ffffff';
              ctx.beginPath();
              ctx.arc(bx, by, 2.4, 0, Math.PI * 2);
              ctx.fill();
            }
          }
          // Right: Embedding Matrix (4 rows × 6 dims pulsing with semantic activations)
          const mx = 150;
          const my = cy - 28;
          for (let r = 0; r < 4; r++) {
            for (let c = 0; c < 6; c++) {
              const act = 0.25 + 0.75 * (0.5 + 0.5 * Math.sin(a * 2.6 + r * 1.3 + c * 0.9));
              ctx.fillStyle =
                r === activeTok
                  ? `${tokColors[r]}${Math.round(60 + act * 180).toString(16).padStart(2, '0')}`
                  : `${accent}${Math.round(25 + act * 110).toString(16).padStart(2, '0')}`;
              ctx.beginPath();
              ctx.roundRect(mx + c * 14, my + r * 16, 11, 11, 2.5);
              ctx.fill();
            }
          }
          break;
        }

        case 'platos_key': {
          // Plato's Key: Dual Embedding Spaces (Donor Amber -> Target Cyan) snapping into alignment
          const align = 0.5 + 0.5 * Math.sin(a * 0.95);
          for (let i = 0; i < 10; i++) {
            const ang = (i / 10) * Math.PI * 2 + a * 0.5;
            const tx = cx + Math.cos(ang) * 32;
            const ty = cy + Math.sin(ang) * 22;
            const dx = cx + Math.cos(ang + 1.1 * (1 - align)) * (32 + 22 * (1 - align));
            const dy = cy + Math.sin(ang + 1.1 * (1 - align)) * (22 + 12 * (1 - align));
            ctx.strokeStyle = 'rgba(255,255,255,0.35)';
            ctx.lineWidth = 0.9;
            ctx.beginPath();
            ctx.moveTo(dx, dy);
            ctx.lineTo(tx, ty);
            ctx.stroke();
            ctx.fillStyle = '#fbbf24';
            ctx.beginPath();
            ctx.arc(dx, dy, 2.4, 0, Math.PI * 2);
            ctx.fill();
            ctx.fillStyle = '#22d3ee';
            ctx.beginPath();
            ctx.arc(tx, ty, 2.4, 0, Math.PI * 2);
            ctx.fill();
          }
          break;
        }

        // ============================================================
        // COMPUTE (2 visual + reroute pill)
        // ============================================================
        case 'gpu_device': {
          // GPU / Compute Target: Silicon Die with 4 SM quadrants + Pulsing VRAM pins
          ctx.fillStyle = `${accent}18`;
          ctx.strokeStyle = `${accent}cc`;
          ctx.lineWidth = 1.5;
          ctx.beginPath();
          ctx.roundRect(cx - 34, cy - 26, 68, 52, 6);
          ctx.fill();
          ctx.stroke();
          // 2x2 SM core blocks inside die
          for (let r = 0; r < 2; r++) {
            for (let c = 0; c < 2; c++) {
              const pulse = 0.4 + 0.6 * Math.sin(a * 2.8 + r * 1.4 + c * 1.9);
              ctx.fillStyle = `${accent}${Math.round(40 + pulse * 120).toString(16).padStart(2, '0')}`;
              ctx.beginPath();
              ctx.roundRect(cx - 26 + c * 28, cy - 18 + r * 20, 24, 16, 3);
              ctx.fill();
            }
          }
          // VRAM bus pins left & right
          for (let p = -2; p <= 2; p++) {
            const py = cy + p * 9;
            ctx.strokeStyle = p === Math.round(Math.sin(a * 3) * 2) ? '#ffffff' : `${accent}77`;
            ctx.lineWidth = 1.6;
            ctx.beginPath();
            ctx.moveTo(cx - 46, py);
            ctx.lineTo(cx - 35, py);
            ctx.moveTo(cx + 35, py);
            ctx.lineTo(cx + 46, py);
            ctx.stroke();
          }
          break;
        }

        case 'kernel_accelerator': {
          // Attention & Kernel Accelerator: FlashAttention Tiled Q×K Diagonal Sweep
          const cols = 6;
          const rows = 4;
          const cell = 14;
          const sx = cx - (cols * cell) / 2;
          const sy = cy - (rows * cell) / 2;
          const diagPos = (a * 3.2) % (cols + rows);
          for (let r = 0; r < rows; r++) {
            for (let c = 0; c < cols; c++) {
              const dist = Math.abs(r + c - diagPos);
              const hot = Math.max(0, 1 - dist * 0.55);
              ctx.fillStyle = hot > 0.7 ? '#ffffffcc' : `${accent}${Math.round(25 + hot * 170).toString(16).padStart(2, '0')}`;
              ctx.beginPath();
              ctx.roundRect(sx + c * cell + 1.5, sy + r * cell + 1.5, cell - 3, cell - 3, 2.5);
              ctx.fill();
            }
          }
          break;
        }

        // ============================================================
        // TRAINING & LOSSES (9)
        // ============================================================
        case 'trainer_engine': {
          // Trainer Engine: 3D Gyroscopic Fusion Loop Reactor
          for (let ring = 0; ring < 3; ring++) {
            const rad = 18 + ring * 10;
            ctx.beginPath();
            for (let i = 0; i <= 40; i++) {
              const th = (i / 40) * Math.PI * 2;
              const p = rotXY(
                Math.cos(th) * rad,
                Math.sin(th) * rad,
                Math.sin(th * 2 + a * 1.5) * 4,
                0.7 + ring * 0.4 + a * (ring % 2 === 0 ? 0.8 : -0.65),
                a * (0.5 + ring * 0.2),
              );
              const pr = project3D(p.x, p.y, p.z, cx, cy);
              if (i === 0) ctx.moveTo(pr.x, pr.y);
              else ctx.lineTo(pr.x, pr.y);
            }
            ctx.strokeStyle = ring === 1 ? '#ffffffcc' : accent;
            ctx.globalAlpha = 0.65 + energy * 0.3;
            ctx.lineWidth = ring === 0 ? 1.8 : 1.2;
            ctx.stroke();
          }
          ctx.globalAlpha = 1;
          break;
        }

        case 'optimizer': {
          // Optimizer: 3D Loss Landscape + Descending Gradient Ball
          for (let row = -3; row <= 3; row++) {
            ctx.beginPath();
            for (let col = -6; col <= 6; col++) {
              const x = col * 14;
              const z = row * 12;
              const dist = Math.sqrt(col * col + row * row);
              const y = Math.exp(-dist * 0.28) * 18 + Math.sin(col * 0.5 + a) * 3 - 4;
              const p = rotXY(x, y, z, 0.58, 0.25 + Math.sin(a * 0.4) * 0.15);
              const pr = project3D(p.x, p.y, p.z, cx, cy);
              if (col === -6) ctx.moveTo(pr.x, pr.y);
              else ctx.lineTo(pr.x, pr.y);
            }
            ctx.strokeStyle = row === 0 ? `${accent}dd` : `${accent}66`;
            ctx.lineWidth = row === 0 ? 1.5 : 0.9;
            ctx.stroke();
          }
          const spiralR = 26 * (0.35 + 0.65 * (0.5 + 0.5 * Math.cos(a * 0.7)));
          const bx = Math.cos(a * 1.8) * spiralR;
          const bz = Math.sin(a * 1.8) * spiralR * 0.6;
          const bp = rotXY(bx, -2 + spiralR * 0.18, bz, 0.58, 0.25);
          const bpr = project3D(bp.x, bp.y, bp.z, cx, cy);
          ctx.fillStyle = '#ffffff';
          ctx.beginPath();
          ctx.arc(bpr.x, bpr.y, 3.2, 0, Math.PI * 2);
          ctx.fill();
          break;
        }

        case 'lr_scheduler': {
          // LR Scheduler: Warmup Ramp -> Cosine Decay Curve with Shaded Fill + Gliding Bead
          const evalLR = (u: number) => (u < 0.2 ? u / 0.2 : 0.12 + 0.88 * (0.5 + 0.5 * Math.cos(((u - 0.2) / 0.8) * Math.PI)));
          ctx.beginPath();
          ctx.moveTo(26, h - 20);
          for (let i = 0; i <= 40; i++) {
            const u = i / 40;
            ctx.lineTo(26 + u * (w - 52), h - 20 - evalLR(u) * 58);
          }
          ctx.lineTo(w - 26, h - 20);
          ctx.closePath();
          ctx.fillStyle = `${accent}22`;
          ctx.fill();
          ctx.beginPath();
          for (let i = 0; i <= 40; i++) {
            const u = i / 40;
            const x = 26 + u * (w - 52);
            const y = h - 20 - evalLR(u) * 58;
            if (i === 0) ctx.moveTo(x, y);
            else ctx.lineTo(x, y);
          }
          ctx.strokeStyle = accent;
          ctx.lineWidth = 1.8;
          ctx.stroke();
          const uDot = (a * 0.22) % 1;
          ctx.fillStyle = '#ffffff';
          ctx.beginPath();
          ctx.arc(26 + uDot * (w - 52), h - 20 - evalLR(uDot) * 58, 3.4, 0, Math.PI * 2);
          ctx.fill();
          break;
        }

        case 'noise_scheduler': {
          // Noise & Timestep Scheduler: Logit-Normal PDF Bell Curve + Live Timestep Sampling Ticks
          const evalPDF = (u: number) => Math.exp(-Math.pow((u - 0.52) * 3.5, 2));
          ctx.beginPath();
          for (let i = 0; i <= 40; i++) {
            const u = i / 40;
            const x = 26 + u * (w - 52);
            const y = h - 20 - evalPDF(u) * 56;
            if (i === 0) ctx.moveTo(x, y);
            else ctx.lineTo(x, y);
          }
          ctx.strokeStyle = accent;
          ctx.lineWidth = 1.8;
          ctx.stroke();
          // Vertical timestep samples firing under the PDF
          for (let k = 0; k < 5; k++) {
            const u = 0.18 + ((Math.sin(a * 1.4 + k * 2.1) * 0.5 + 0.5) * 0.68);
            const x = 26 + u * (w - 52);
            const topY = h - 20 - evalPDF(u) * 56;
            ctx.strokeStyle = k === 0 ? '#ffffffcc' : `${accent}66`;
            ctx.lineWidth = k === 0 ? 1.5 : 1;
            ctx.beginPath();
            ctx.moveTo(x, h - 20);
            ctx.lineTo(x, topY);
            ctx.stroke();
          }
          break;
        }

        case 'custom_loss': {
          // Custom Loss: Dual Curves (Pred vs Target) converging toward zero residual
          for (let wave = 0; wave < 2; wave++) {
            ctx.beginPath();
            for (let x = 24; x <= w - 24; x += 4) {
              const norm = (x - 24) / (w - 48);
              const env = Math.sin(norm * Math.PI);
              const y =
                cy +
                Math.sin(norm * 10 + a * 2.2 + wave * 0.7) * (16 - wave * 5) * env +
                (wave === 1 ? Math.cos(norm * 6 - a * 1.4) * 5 * env : 0);
              if (x === 24) ctx.moveTo(x, y);
              else ctx.lineTo(x, y);
            }
            ctx.strokeStyle = wave === 0 ? accent : '#ffffffcc';
            ctx.lineWidth = wave === 0 ? 1.8 : 1.2;
            ctx.stroke();
          }
          break;
        }

        case 'perceptual_loss': {
          // Perceptual / DINOv3 Loss: Multi-Scale Feature Pyramid (L1 -> L2 -> L3)
          for (let lv = 0; lv < 3; lv++) {
            const sz = 44 - lv * 11;
            const xOff = (lv - 1) * 50;
            const pulse = Math.sin(a * 2.2 - lv * 0.8) * 3;
            ctx.strokeStyle = lv === 1 ? '#ffffffcc' : accent;
            ctx.fillStyle = `${accent}1e`;
            ctx.lineWidth = 1.3;
            ctx.beginPath();
            ctx.roundRect(cx + xOff - sz / 2, cy - sz / 2 + pulse, sz, sz, 5);
            ctx.fill();
            ctx.stroke();
          }
          break;
        }

        case 'facial_pose_loss': {
          // Face / Pose / Hand Loss: Animated Color-Coded OpenPose Skeleton + Target Alignment Keypoints
          const sway = Math.sin(a * 1.6) * 5;
          const waveL = Math.sin(a * 2.4) * 10;
          const waveR = Math.cos(a * 2.0) * 8;
          const px = cx - 22;
          // OpenPose joints: head, neck, L/R shoulder, L/R elbow, L/R wrist, hip, L/R knee, L/R ankle
          const j = {
            head: [px + sway * 0.4, cy - 32],
            neck: [px + sway * 0.25, cy - 20],
            lSh: [px - 14 + sway * 0.2, cy - 17],
            rSh: [px + 14 + sway * 0.2, cy - 17],
            lEl: [px - 24, cy - 6 + waveL * 0.4],
            rEl: [px + 24, cy - 6 - waveR * 0.4],
            lWr: [px - 30, cy - 16 + waveL],
            rWr: [px + 30, cy + 4 - waveR],
            hip: [px, cy + 4],
            lKn: [px - 10, cy + 20],
            rKn: [px + 10, cy + 20],
            lAn: [px - 12, cy + 36],
            rAn: [px + 12, cy + 36],
          } as const;
          const limbs: Array<[readonly [number, number], readonly [number, number], string]> = [
            [j.head, j.neck, '#f472b6'],
            [j.neck, j.hip, '#fbbf24'],
            [j.neck, j.lSh, '#fb923c'],
            [j.lSh, j.lEl, '#34d399'],
            [j.lEl, j.lWr, '#22d3ee'],
            [j.neck, j.rSh, '#a78bfa'],
            [j.rSh, j.rEl, '#38bdf8'],
            [j.rEl, j.rWr, '#818cf8'],
            [j.hip, j.lKn, '#34d399'],
            [j.lKn, j.lAn, '#2dd4bf'],
            [j.hip, j.rKn, '#fb7185'],
            [j.rKn, j.rAn, '#f43f5e'],
          ];
          ctx.lineCap = 'round';
          for (const [p1, p2, col] of limbs) {
            ctx.strokeStyle = col;
            ctx.lineWidth = 2.4;
            ctx.beginPath();
            ctx.moveTo(p1[0], p1[1]);
            ctx.lineTo(p2[0], p2[1]);
            ctx.stroke();
          }
          // Glowing keypoint joints
          for (const pt of Object.values(j)) {
            ctx.fillStyle = '#ffffff';
            ctx.beginPath();
            ctx.arc(pt[0], pt[1], 2.5, 0, Math.PI * 2);
            ctx.fill();
          }
          // Right side: Live Pose/Face Alignment Metric Bars (Pose / Face / Hand)
          const metricsBars = [
            { label: 'POSE', col: '#22d3ee', val: 0.72 + 0.22 * (0.5 + 0.5 * Math.sin(a * 1.5)) },
            { label: 'FACE', col: '#f472b6', val: 0.68 + 0.26 * (0.5 + 0.5 * Math.sin(a * 1.5 + 1.4)) },
            { label: 'HAND', col: '#34d399', val: 0.62 + 0.30 * (0.5 + 0.5 * Math.sin(a * 1.5 + 2.8)) },
          ];
          metricsBars.forEach((m, idx) => {
            const by = cy - 22 + idx * 19;
            ctx.fillStyle = 'rgba(148,163,184,0.22)';
            ctx.beginPath();
            ctx.roundRect(cx + 32, by, 72, 6, 3);
            ctx.fill();
            ctx.fillStyle = m.col;
            ctx.beginPath();
            ctx.roundRect(cx + 32, by, 72 * m.val, 6, 3);
            ctx.fill();
            ctx.fillStyle = '#94a3b8';
            ctx.font = 'bold 7.5px ui-monospace, monospace';
            ctx.fillText(m.label, cx + 32, by - 3);
          });
          break;
        }

        case 'loss_mixer': {
          // Loss Mixer: 3 Weighted Loss Streams converging into 1 combined beam
          const ys = [-24, 0, 24];
          ys.forEach((y0, idx) => {
            ctx.strokeStyle = `${accent}aa`;
            ctx.lineWidth = 1.3;
            ctx.beginPath();
            ctx.moveTo(32, cy + y0);
            ctx.quadraticCurveTo(cx, cy + y0 * 0.4, cx + 12, cy);
            ctx.stroke();
            const u = (a * 0.55 + idx * 0.3) % 1;
            ctx.fillStyle = '#ffffff';
            ctx.beginPath();
            ctx.arc(32 + u * (cx - 20), cy + y0 * (1 - u), 2.4, 0, Math.PI * 2);
            ctx.fill();
          });
          ctx.strokeStyle = '#ffffffdd';
          ctx.lineWidth = 2;
          ctx.beginPath();
          ctx.moveTo(cx + 12, cy);
          ctx.lineTo(w - 28, cy);
          ctx.stroke();
          break;
        }

        case 'checkpoint_sync': {
          // Checkpoint Sync / Upload: Rising Uplink Packets to Cloud Halo
          ctx.strokeStyle = `${accent}aa`;
          ctx.lineWidth = 1.3;
          ctx.beginPath();
          ctx.ellipse(cx, 24, 34, 8, 0, 0, Math.PI * 2);
          ctx.stroke();
          for (let i = 0; i < 6; i++) {
            const prog = (i / 6 + a * 0.45) % 1;
            const y = h - 18 - prog * (h - 44);
            const x = cx + Math.sin(i * 2.4) * 18;
            ctx.fillStyle = prog > 0.72 ? '#ffffff' : accent;
            ctx.globalAlpha = 1 - prog * 0.4;
            ctx.beginPath();
            ctx.roundRect(x - 4, y - 2, 8, 4, 2);
            ctx.fill();
          }
          ctx.globalAlpha = 1;
          break;
        }

        // ============================================================
        // AI LOOP (2)
        // ============================================================
        case 'vlm_critic': {
          // VLM / LLM Critic: Expressive Vision Eye Scanning 3 Sample Cards Below + Live Score Badges
          const eyeY = 30;
          const lookPhase = (a * 0.65) % 3;
          const activeCard = Math.floor(lookPhase);
          const cardXs = [cx - 64, cx, cx + 64];
          const targetX = cardXs[activeCard];
          const gazeX = cx + Math.sin(a * 1.1) * 6;

          // Translucent Vision Scan Cone from Eye -> Active Sample Card
          const coneGrad = ctx.createLinearGradient(cx, eyeY + 8, targetX, h - 22);
          coneGrad.addColorStop(0, `${accent}44`);
          coneGrad.addColorStop(1, `${accent}08`);
          ctx.fillStyle = coneGrad;
          ctx.beginPath();
          ctx.moveTo(cx - 4, eyeY + 6);
          ctx.lineTo(targetX - 20, h - 38);
          ctx.lineTo(targetX + 20, h - 38);
          ctx.lineTo(cx + 4, eyeY + 6);
          ctx.closePath();
          ctx.fill();

          // Almond-shaped Vision Eye at top center
          ctx.fillStyle = `${accent}1e`;
          ctx.strokeStyle = accent;
          ctx.lineWidth = 1.7;
          ctx.beginPath();
          ctx.moveTo(cx - 26, eyeY);
          ctx.quadraticCurveTo(cx, eyeY - 18, cx + 26, eyeY);
          ctx.quadraticCurveTo(cx, eyeY + 18, cx - 26, eyeY);
          ctx.closePath();
          ctx.fill();
          ctx.stroke();
          // Moving Iris & Pupil tracking the active sample
          const pupilX = cx + (targetX - cx) * 0.14 + (gazeX - cx) * 0.15;
          ctx.strokeStyle = '#ffffffdd';
          ctx.lineWidth = 1.5;
          ctx.beginPath();
          ctx.arc(pupilX, eyeY, 7.5, 0, Math.PI * 2);
          ctx.stroke();
          ctx.fillStyle = '#ffffff';
          ctx.beginPath();
          ctx.arc(pupilX, eyeY, 3.2, 0, Math.PI * 2);
          ctx.fill();

          // 3 Sample Cards at bottom with VLM Score badges
          const scores = [
            { text: '9.4', col: '#34d399' },
            { text: '8.7', col: '#22d3ee' },
            { text: '4.2', col: '#fb7185' },
          ];
          cardXs.forEach((kx, idx) => {
            const isAct = idx === activeCard;
            ctx.fillStyle = isAct ? `${scores[idx].col}26` : 'rgba(15,23,42,0.85)';
            ctx.strokeStyle = isAct ? scores[idx].col : `${accent}55`;
            ctx.lineWidth = isAct ? 1.6 : 1;
            ctx.beginPath();
            ctx.roundRect(kx - 20, h - 38, 40, 26, 4);
            ctx.fill();
            ctx.stroke();
            ctx.fillStyle = isAct ? '#ffffff' : scores[idx].col;
            ctx.font = 'bold 9px ui-monospace, monospace';
            ctx.textAlign = 'center';
            ctx.fillText(scores[idx].text, kx, h - 22);
          });
          ctx.textAlign = 'start';
          break;
        }

        case 'rl_objective': {
          // RL Objective (GRPO/DPO): Group Rollout Advantage Bars (+emerald / -rose)
          ctx.strokeStyle = 'rgba(148,163,184,0.4)';
          ctx.lineWidth = 1;
          ctx.beginPath();
          ctx.moveTo(28, cy);
          ctx.lineTo(w - 28, cy);
          ctx.stroke();
          for (let g = 0; g < 6; g++) {
            const gx = 44 + g * 32;
            const adv = Math.sin(a * 1.6 + g * 1.35) * 26;
            ctx.fillStyle = adv >= 0 ? '#34d399cc' : '#fb7185cc';
            ctx.beginPath();
            ctx.roundRect(gx - 8, adv >= 0 ? cy - adv : cy, 16, Math.abs(adv), 3);
            ctx.fill();
          }
          break;
        }

        // ============================================================
        // OBSERVABILITY (5)
        // ============================================================
        case 'data_preview': {
          // Data Preview / Probe: Holographic Inspector Viewfinder + Optical Lens + Data Bars
          const bx = cx - 44;
          const by = cy - 28;
          const bw = 88;
          const bh = 56;
          ctx.strokeStyle = `${accent}cc`;
          ctx.lineWidth = 1.6;
          const cl = 10;
          const corners: Array<[number, number, number, number]> = [
            [bx, by, 1, 1], [bx + bw, by, -1, 1], [bx, by + bh, 1, -1], [bx + bw, by + bh, -1, -1],
          ];
          for (const [x0, y0, dx, dy] of corners) {
            ctx.beginPath();
            ctx.moveTo(x0, y0 + dy * cl);
            ctx.lineTo(x0, y0);
            ctx.lineTo(x0 + dx * cl, y0);
            ctx.stroke();
          }
          ctx.strokeStyle = '#ffffffcc';
          ctx.lineWidth = 1.4;
          ctx.beginPath();
          ctx.arc(cx - 16, cy, 14, a * 0.9, a * 0.9 + Math.PI * 1.45);
          ctx.stroke();
          ctx.fillStyle = `${accent}44`;
          ctx.beginPath();
          ctx.arc(cx - 16, cy, 7 + Math.sin(a * 2.4) * 1.5, 0, Math.PI * 2);
          ctx.fill();
          for (let row = 0; row < 4; row++) {
            const rw = 16 + (Math.sin(a * 1.8 + row * 1.7) * 0.5 + 0.5) * 18;
            ctx.fillStyle = row === 0 ? '#ffffffcc' : `${accent}99`;
            ctx.beginPath();
            ctx.roundRect(cx + 6, cy - 16 + row * 10, rw, 4, 2);
            ctx.fill();
          }
          break;
        }

        case 'image_metrics': {
          // Image Similarity & Quality: Dual Reference Frames (A <-> B) + Live Similarity Gauge Arc
          ctx.fillStyle = `${accent}20`;
          ctx.strokeStyle = `${accent}aa`;
          ctx.lineWidth = 1.2;
          ctx.beginPath();
          ctx.roundRect(30, cy - 18, 30, 36, 4);
          ctx.roundRect(w - 60, cy - 18, 30, 36, 4);
          ctx.fill();
          ctx.stroke();
          // Central similarity gauge arc
          const score = 0.65 + 0.3 * (0.5 + 0.5 * Math.sin(a * 1.3));
          ctx.strokeStyle = 'rgba(148,163,184,0.28)';
          ctx.lineWidth = 3;
          ctx.beginPath();
          ctx.arc(cx, cy + 4, 22, Math.PI * 0.85, Math.PI * 2.15);
          ctx.stroke();
          ctx.strokeStyle = '#34d399';
          ctx.lineWidth = 3;
          ctx.beginPath();
          ctx.arc(cx, cy + 4, 22, Math.PI * 0.85, Math.PI * (0.85 + 1.3 * score));
          ctx.stroke();
          ctx.fillStyle = '#ffffff';
          ctx.beginPath();
          ctx.arc(cx, cy + 4, 2.5, 0, Math.PI * 2);
          ctx.fill();
          break;
        }

        case 'metrics_monitor': {
          // Metrics & Tracking: Live Downward Loss Curve + Telemetry Histogram Bars
          for (let b = 0; b < 9; b++) {
            const bx = 32 + b * 22;
            const bh = 12 + (Math.sin(a * 2.2 + b * 0.8) * 0.5 + 0.5) * 18;
            ctx.fillStyle = `${accent}26`;
            ctx.fillRect(bx, h - 18 - bh, 12, bh);
          }
          ctx.beginPath();
          for (let i = 0; i <= 32; i++) {
            const u = i / 32;
            const x = 26 + u * (w - 52);
            const decay = Math.exp(-u * 2.1) * 44 + Math.sin(u * 12 - a * 2.4) * 3.5;
            const y = h - 22 - decay;
            if (i === 0) ctx.moveTo(x, y);
            else ctx.lineTo(x, y);
          }
          ctx.strokeStyle = accent;
          ctx.lineWidth = 1.9;
          ctx.stroke();
          const tipU = (a * 0.22) % 1;
          const tipX = 26 + tipU * (w - 52);
          const tipY = h - 22 - (Math.exp(-tipU * 2.1) * 44 + Math.sin(tipU * 12 - a * 2.4) * 3.5);
          ctx.fillStyle = '#ffffff';
          ctx.beginPath();
          ctx.arc(tipX, tipY, 3.2, 0, Math.PI * 2);
          ctx.fill();
          break;
        }

        case 'sample_generator': {
          // Validation Sampler: Diffusion Denoising from Noise Cloud -> Sharp Circle inside Frame
          ctx.strokeStyle = `${accent}bb`;
          ctx.lineWidth = 1.3;
          ctx.strokeRect(cx - 34, cy - 30, 68, 60);
          const clarity = 0.5 + 0.5 * Math.sin(a * 0.9);
          for (let i = 0; i < 16; i++) {
            const ang = (i / 16) * Math.PI * 2;
            const jitter = (1 - clarity) * 16;
            const px = cx + Math.cos(ang) * 18 + Math.sin(i * 7 + a * 4) * jitter;
            const py = cy + Math.sin(ang) * 16 + Math.cos(i * 5 + a * 3) * jitter;
            ctx.fillStyle = clarity > 0.7 ? '#ffffff' : accent;
            ctx.beginPath();
            ctx.arc(px, py, 2, 0, Math.PI * 2);
            ctx.fill();
          }
          break;
        }

        case 'trigger_alert': {
          // Trigger & Alert: Radiating Sonar Beacon Rings
          for (let i = 0; i < 3; i++) {
            const prog = (i / 3 + a * 0.45) % 1;
            ctx.strokeStyle = accent;
            ctx.globalAlpha = 1 - prog;
            ctx.lineWidth = 1.4;
            ctx.beginPath();
            ctx.arc(cx, cy, 8 + prog * 36, 0, Math.PI * 2);
            ctx.stroke();
          }
          ctx.globalAlpha = 1;
          ctx.fillStyle = '#ffffff';
          ctx.beginPath();
          ctx.arc(cx, cy, 4, 0, Math.PI * 2);
          ctx.fill();
          break;
        }

        case 'load_image': {
          // Single Image Loader: Floating framed photo with RGB scanline & corner brackets
          const fw = 92;
          const fh = 62;
          const fx = cx - fw / 2;
          const fy = cy - fh / 2;
          ctx.fillStyle = `${accent}18`;
          ctx.strokeStyle = accent;
          ctx.lineWidth = 1.6;
          ctx.beginPath();
          ctx.roundRect(fx, fy, fw, fh, 6);
          ctx.fill();
          ctx.stroke();
          // Mountain silhouette + glowing sun
          ctx.fillStyle = '#fef08a';
          ctx.beginPath();
          ctx.arc(fx + 24, fy + 20, 6 + Math.sin(a * 2) * 1.2, 0, Math.PI * 2);
          ctx.fill();
          ctx.fillStyle = `${accent}66`;
          ctx.beginPath();
          ctx.moveTo(fx + 8, fy + fh - 8);
          ctx.lineTo(fx + 34, fy + 28);
          ctx.lineTo(fx + 52, fy + 44);
          ctx.lineTo(fx + 68, fy + 30);
          ctx.lineTo(fx + fw - 8, fy + fh - 8);
          ctx.closePath();
          ctx.fill();
          // Scanning laser bar
          const sy = fy + 6 + ((Math.sin(a * 1.4) * 0.5 + 0.5) * (fh - 12));
          ctx.strokeStyle = '#ffffffaa';
          ctx.lineWidth = 1.2;
          ctx.beginPath();
          ctx.moveTo(fx + 4, sy);
          ctx.lineTo(fx + fw - 4, sy);
          ctx.stroke();
          break;
        }

        case 'load_video': {
          // Single Video Loader: Scrolling filmstrip frames + playhead
          const stripY = cy - 24;
          const stripH = 48;
          ctx.strokeStyle = `${accent}88`;
          ctx.lineWidth = 1.4;
          ctx.strokeRect(24, stripY, w - 48, stripH);
          const offset = (a * 24) % 44;
          for (let i = -1; i < 6; i++) {
            const rx = 28 + i * 44 - offset;
            if (rx + 36 < 24 || rx > w - 24) continue;
            ctx.fillStyle = i % 2 === 0 ? `${accent}26` : `${accent}14`;
            ctx.fillRect(Math.max(26, rx), stripY + 7, 34, stripH - 14);
          }
          // Play triangle center
          ctx.fillStyle = '#ffffff';
          ctx.beginPath();
          ctx.moveTo(cx - 7, cy - 10);
          ctx.lineTo(cx + 11, cy);
          ctx.lineTo(cx - 7, cy + 10);
          ctx.closePath();
          ctx.fill();
          break;
        }

        case 'load_text': {
          // Single Text / Prompt Loader: Floating prompt card with animated typing cursor
          const cw = 128;
          const ch = 64;
          const x0 = cx - cw / 2;
          const y0 = cy - ch / 2;
          ctx.fillStyle = `${accent}18`;
          ctx.strokeStyle = accent;
          ctx.lineWidth = 1.5;
          ctx.beginPath();
          ctx.roundRect(x0, y0, cw, ch, 6);
          ctx.fill();
          ctx.stroke();
          const lens = [96, 78, 54 + Math.sin(a * 2.2) * 18];
          lens.forEach((ln, idx) => {
            ctx.fillStyle = idx === 0 ? '#e2e8f0' : `${accent}bb`;
            ctx.beginPath();
            ctx.roundRect(x0 + 14, y0 + 16 + idx * 14, Math.max(16, ln), 5, 2.5);
            ctx.fill();
          });
          // Blinking cursor
          if (Math.sin(a * 5) > 0) {
            ctx.fillStyle = '#ffffff';
            ctx.fillRect(x0 + 18 + Math.max(16, lens[2]), y0 + 42, 2.5, 9);
          }
          break;
        }

        case 'arch_clone': {
          // Clone Existing Architecture: Source Blueprint -> Laser Copy Beam -> Cloned Blueprint
          const lx = cx - 44;
          const rx = cx + 44;
          ctx.strokeStyle = '#38bdf888';
          ctx.lineWidth = 1.4;
          ctx.strokeRect(lx - 20, cy - 22, 40, 44);
          ctx.strokeStyle = accent;
          ctx.lineWidth = 1.6 + energy * 0.8;
          ctx.strokeRect(rx - 20, cy - 22, 40, 44);
          for (let r = 0; r < 3; r++) {
            const ry = cy - 13 + r * 13;
            ctx.fillStyle = '#38bdf866';
            ctx.fillRect(lx - 13, ry - 3, 26, 6);
            ctx.fillStyle = `${accent}aa`;
            ctx.fillRect(rx - 13, ry - 3, 26, 6);
            const prog = (a * 0.9 + r * 0.33) % 1;
            const px = lx + 20 + prog * (rx - lx - 40);
            ctx.fillStyle = '#ffffff';
            ctx.beginPath();
            ctx.arc(px, ry, 2.3 + energy * 1.1, 0, Math.PI * 2);
            ctx.fill();
          }
          break;
        }

        case 'arch_input_stem': {
          // Architecture Input Stem: 2D Patch Grid slicing into Token Stream + Guide Stream
          const gx = cx - 54;
          const gy = cy - 20;
          for (let r = 0; r < 3; r++) {
            for (let c = 0; c < 3; c++) {
              const pulse = 0.28 + 0.65 * (0.5 + 0.5 * Math.sin(a * 2.4 + r * 1.1 + c * 0.8));
              ctx.fillStyle = `rgba(34, 211, 238, ${pulse})`;
              ctx.fillRect(gx + c * 13, gy + r * 13, 10, 10);
            }
          }
          // Flowing patch tokens -> right
          for (let i = 0; i < 4; i++) {
            const prog = (a * 0.85 + i * 0.25) % 1;
            const tx = cx - 8 + prog * 68;
            const ty = cy - 12 + (i % 2) * 24 + Math.sin(a * 3 + i) * 3;
            ctx.fillStyle = i % 2 === 0 ? '#22d3ee' : accent;
            ctx.beginPath();
            ctx.roundRect(tx - 5, ty - 4, 10, 8, 2);
            ctx.fill();
          }
          break;
        }

        case 'arch_block_stack': {
          // Architecture Block Stack: Stacked Transformer/MMDiT/MoE Layers + Residual Highway Arc
          const layers = 4;
          for (let i = 0; i < layers; i++) {
            const ly = cy - 24 + i * 14;
            const active = Math.floor(a * 2.2) % layers === i;
            ctx.fillStyle = active ? `${accent}55` : `${accent}22`;
            ctx.strokeStyle = active ? '#ffffff' : `${accent}aa`;
            ctx.lineWidth = active ? 1.6 : 1.0;
            ctx.beginPath();
            ctx.roundRect(cx - 46, ly, 92, 10, 4);
            ctx.fill();
            ctx.stroke();
            // Micro attention cells inside active layer
            for (let c = 0; c < 6; c++) {
              const alpha = active ? 0.4 + 0.6 * (0.5 + 0.5 * Math.sin(a * 5 + c)) : 0.2;
              ctx.fillStyle = `rgba(56, 189, 248, ${alpha})`;
              ctx.fillRect(cx - 38 + c * 13, ly + 2.5, 9, 5);
            }
          }
          // Glowing residual skip arc on the right
          ctx.strokeStyle = '#22d3ee99';
          ctx.lineWidth = 1.4;
          ctx.setLineDash([4, 3]);
          ctx.beginPath();
          ctx.moveTo(cx + 48, cy - 20);
          ctx.quadraticCurveTo(cx + 68, cy, cx + 48, cy + 22);
          ctx.stroke();
          ctx.setLineDash([]);
          const rt = (a * 0.9) % 1;
          const rpx = (1 - rt) * (1 - rt) * (cx + 48) + 2 * (1 - rt) * rt * (cx + 68) + rt * rt * (cx + 48);
          const rpy = (1 - rt) * (1 - rt) * (cy - 20) + 2 * (1 - rt) * rt * cy + rt * rt * (cy + 22);
          ctx.fillStyle = '#22d3ee';
          ctx.beginPath();
          ctx.arc(rpx, rpy, 2.6 + energy, 0, Math.PI * 2);
          ctx.fill();
          break;
        }

        case 'arch_output_head': {
          // Architecture Output Head: Token Vectors folding back into crisp Unpatchified Output Grid
          for (let i = 0; i < 4; i++) {
            const prog = (a * 0.85 + i * 0.25) % 1;
            const tx = cx - 64 + prog * 56;
            const ty = cy - 14 + (i % 3) * 14;
            ctx.fillStyle = accent;
            ctx.beginPath();
            ctx.arc(tx, ty, 2.4, 0, Math.PI * 2);
            ctx.fill();
          }
          const ox = cx + 8;
          const oy = cy - 22;
          ctx.strokeStyle = '#34d399';
          ctx.lineWidth = 1.6;
          ctx.strokeRect(ox, oy, 46, 44);
          for (let r = 0; r < 3; r++) {
            for (let c = 0; c < 3; c++) {
              const v = 0.25 + 0.65 * (0.5 + 0.5 * Math.sin(a * 2.1 - r * 0.9 + c * 1.2));
              ctx.fillStyle = `rgba(52, 211, 153, ${v})`;
              ctx.fillRect(ox + 5 + c * 13, oy + 4 + r * 13, 10, 10);
            }
          }
          break;
        }

        case 'episode_dataset': {
          // Episode Dataset: frames of an episode scroll by while an agent's trail runs across them
          ctx.strokeStyle = `${accent}66`;
          ctx.lineWidth = 1;
          const shift = (a * (12 + energy * 18)) % 22;
          for (let i = -1; i < 7; i++) {
            const x = cx - 66 + i * 22 + shift;
            ctx.strokeRect(x, cy - 22, 18, 44);
          }
          ctx.strokeStyle = '#ffffff';
          ctx.lineWidth = 1.8;
          ctx.beginPath();
          for (let i = 0; i <= 40; i++) {
            const u = i / 40;
            const x = cx - 64 + u * 128;
            const y = cy + Math.sin(u * 7 + a * 1.4) * 12 * Math.cos(u * 2.3 - a * 0.3);
            if (i === 0) ctx.moveTo(x, y);
            else ctx.lineTo(x, y);
          }
          ctx.stroke();
          ctx.fillStyle = accent;
          ctx.beginPath();
          ctx.arc(cx + 64, cy + Math.sin(7 + a * 1.4) * 12 * Math.cos(2.3 - a * 0.3), 3 + energy, 0, Math.PI * 2);
          ctx.fill();
          break;
        }

        case 'world_model_probe': {
          // World Model Probe: a latent cloud; a beam sweeps through it and lights the points it reads
          const beam = a * (0.8 + energy * 1.6);
          for (let i = 0; i < 36; i++) {
            const ang = i * 2.399;
            const r = 6 + (i % 9) * 3.2;
            const x = cx - 18 + Math.cos(ang) * r;
            const y = cy + Math.sin(ang) * r * 0.8;
            const lit = Math.abs(Math.sin(ang - beam)) < 0.25;
            ctx.fillStyle = lit ? '#ffffff' : `${accent}88`;
            ctx.beginPath();
            ctx.arc(x, y, lit ? 2.4 : 1.6, 0, Math.PI * 2);
            ctx.fill();
          }
          ctx.strokeStyle = '#ffffff88';
          ctx.lineWidth = 1.2;
          ctx.beginPath();
          ctx.moveTo(cx - 18, cy);
          ctx.lineTo(cx - 18 + Math.cos(beam) * 40, cy + Math.sin(beam) * 32);
          ctx.stroke();
          // read-out bars (illustration only, no values)
          for (let k = 0; k < 4; k++) {
            const h = 8 + 14 * (0.5 + 0.5 * Math.sin(a * 0.9 + k * 1.3));
            ctx.fillStyle = `${accent}aa`;
            ctx.fillRect(cx + 34 + k * 8, cy + 20 - h, 5, h);
          }
          break;
        }

        case 'environment': {
          // Environment: agents wander inside a round world, leaving short trails
          ctx.strokeStyle = `${accent}77`;
          ctx.lineWidth = 1.4;
          ctx.beginPath();
          ctx.arc(cx, cy, 36, 0, Math.PI * 2);
          ctx.stroke();
          for (let i = 0; i < 6; i++) {
            const sp = 0.5 + energy * 1.2;
            for (let k = 0; k < 6; k++) {
              const tt = a * sp - k * 0.08;
              const x = cx + Math.cos(tt * (0.7 + i * 0.13) + i * 1.7) * 28 * Math.sin(tt * 0.3 + i);
              const y = cy + Math.sin(tt * (0.9 + i * 0.11) + i * 2.3) * 28 * Math.cos(tt * 0.25 + i * 0.5);
              ctx.fillStyle = k === 0 ? '#ffffff' : `${accent}${(99 - k * 15).toString(16).padStart(2, '0')}`;
              ctx.beginPath();
              ctx.arc(x, y, k === 0 ? 2.6 : 1.6, 0, Math.PI * 2);
              ctx.fill();
            }
          }
          break;
        }

        case 'environment_rollout': {
          // Run in Environment: the perceive -> act loop; a pulse travels round the ring
          ctx.strokeStyle = `${accent}88`;
          ctx.lineWidth = 2;
          ctx.beginPath();
          ctx.arc(cx, cy, 30, 0, Math.PI * 2);
          ctx.stroke();
          const ang = a * (1.2 + energy * 2.4);
          for (let k = 0; k < 10; k++) {
            const t2 = ang - k * 0.12;
            ctx.fillStyle = k === 0 ? '#ffffff' : `${accent}${(170 - k * 15).toString(16).padStart(2, '0')}`;
            ctx.beginPath();
            ctx.arc(cx + Math.cos(t2) * 30, cy + Math.sin(t2) * 30, k === 0 ? 4 : 2.5, 0, Math.PI * 2);
            ctx.fill();
          }
          ctx.fillStyle = accent;
          ctx.font = '11px sans-serif';
          ctx.textAlign = 'center';
          ctx.fillText('sense', cx, cy - 4);
          ctx.fillText('act', cx, cy + 10);
          break;
        }

        case 'train_policy_in_environment': {
          // Train Policy in Environment: a noisy reward curve that climbs over time
          ctx.strokeStyle = `${accent}55`;
          ctx.lineWidth = 1;
          ctx.strokeRect(cx - 60, cy - 30, 120, 60);
          ctx.strokeStyle = '#ffffff';
          ctx.lineWidth = 1.8;
          ctx.beginPath();
          const off = a * (6 + energy * 10);
          for (let i = 0; i <= 60; i++) {
            const u = i / 60;
            const x = cx - 58 + u * 116;
            const climb = 1 - Math.exp(-3 * u);
            const y = cy + 26 - climb * 48 + Math.sin(u * 40 + off) * 4 * (1 - climb * 0.7);
            if (i === 0) ctx.moveTo(x, y);
            else ctx.lineTo(x, y);
          }
          ctx.stroke();
          ctx.fillStyle = accent;
          ctx.beginPath();
          ctx.arc(cx + 58, cy + 26 - (1 - Math.exp(-3)) * 48, 3 + energy * 2, 0, Math.PI * 2);
          ctx.fill();
          break;
        }

        case 'arch_compile': {
          // Compile & Inspect Model: Neural Microchip Core with Rotating Orbitals & Circuit Pins
          ctx.strokeStyle = `${accent}aa`;
          ctx.lineWidth = 1.6;
          ctx.beginPath();
          ctx.roundRect(cx - 22, cy - 22, 44, 44, 8);
          ctx.fillStyle = `${accent}24`;
          ctx.fill();
          ctx.stroke();
          // Circuit pins
          for (let i = -1; i <= 1; i++) {
            const off = i * 11;
            ctx.strokeStyle = '#38bdf888';
            ctx.lineWidth = 1.3;
            ctx.beginPath();
            ctx.moveTo(cx - 34, cy + off);
            ctx.lineTo(cx - 22, cy + off);
            ctx.moveTo(cx + 22, cy + off);
            ctx.lineTo(cx + 34, cy + off);
            ctx.stroke();
          }
          // Orbiting tensor ring
          ctx.strokeStyle = '#22d3ee88';
          ctx.lineWidth = 1.2;
          ctx.beginPath();
          ctx.ellipse(cx, cy, 38, 16, a * 0.5, 0, Math.PI * 2);
          ctx.stroke();
          const ang = a * 2.2;
          ctx.fillStyle = '#ffffff';
          ctx.beginPath();
          ctx.arc(cx + Math.cos(ang) * 12, cy + Math.sin(ang) * 12, 3 + energy, 0, Math.PI * 2);
          ctx.fill();
          break;
        }

        case 'arch_train_scratch': {
          // Train Model From Scratch: Live Descending Loss Wave + Forward (Cyan) & Backward (Amber) Pulses
          ctx.strokeStyle = '#1e293b';
          ctx.lineWidth = 1;
          ctx.strokeRect(cx - 64, cy - 26, 128, 52);
          // Descending loss curve
          ctx.strokeStyle = '#34d399';
          ctx.lineWidth = 2 + energy * 0.6;
          ctx.beginPath();
          for (let i = 0; i <= 32; i++) {
            const u = i / 32;
            const x = cx - 58 + u * 116;
            const y = cy + 20 - (Math.exp(-u * 2.3) * 36 + Math.sin(u * 14 - a * 3.0) * 3.5);
            if (i === 0) ctx.moveTo(x, y);
            else ctx.lineTo(x, y);
          }
          ctx.stroke();
          // Forward cyan spark & Backward amber gradient spark
          const fProg = (a * 0.85) % 1;
          const bProg = 1 - ((a * 0.85 + 0.5) % 1);
          const fx = cx - 58 + fProg * 116;
          const fy = cy + 20 - Math.exp(-fProg * 2.3) * 36;
          const bx = cx - 58 + bProg * 116;
          const by = cy + 20 - Math.exp(-bProg * 2.3) * 36;
          ctx.fillStyle = '#22d3ee';
          ctx.beginPath();
          ctx.arc(fx, fy, 3.2 + energy * 1.2, 0, Math.PI * 2);
          ctx.fill();
          ctx.fillStyle = '#f59e0b';
          ctx.beginPath();
          ctx.arc(bx, by, 3.2 + energy * 1.2, 0, Math.PI * 2);
          ctx.fill();
          break;
        }

        case 'arch_sample': {
          // Sample From Scratch Model: Euler ODE Denoising Cloud -> Sharp Geometric Crystal
          ctx.strokeStyle = `${accent}aa`;
          ctx.lineWidth = 1.4;
          ctx.strokeRect(cx - 34, cy - 28, 68, 56);
          const clarity = 0.5 + 0.5 * Math.sin(a * 1.05);
          for (let i = 0; i < 18; i++) {
            const ang = (i / 18) * Math.PI * 2 + a * 0.3;
            const jitter = (1 - clarity) * 18;
            const px = cx + Math.cos(ang) * 19 + Math.sin(i * 6 + a * 4.5) * jitter;
            const py = cy + Math.sin(ang) * 17 + Math.cos(i * 5 + a * 3.5) * jitter;
            ctx.fillStyle = clarity > 0.65 ? '#34d399' : accent;
            ctx.beginPath();
            ctx.arc(px, py, 2.2 + energy * 0.8, 0, Math.PI * 2);
            ctx.fill();
          }
          break;
        }

        case 'arch_export': {
          // Export Standalone Model: Tensor Shards streaming into Sealed Package Box
          const bx = cx + 18;
          ctx.fillStyle = '#10b98128';
          ctx.strokeStyle = '#34d399';
          ctx.lineWidth = 1.6;
          ctx.beginPath();
          ctx.roundRect(bx - 18, cy - 20, 36, 40, 6);
          ctx.fill();
          ctx.stroke();
          for (let i = 0; i < 3; i++) {
            const prog = (a * 0.8 + i * 0.33) % 1;
            const sx = cx - 54 + prog * 54;
            const sy = cy - 12 + i * 12;
            ctx.fillStyle = i === 1 ? '#34d399' : accent;
            ctx.fillRect(sx - 5, sy - 3, 10, 6);
          }
          break;
        }

        default: {
          if (drawExtraNodeArt(ctx, nodeType, w, h, cx, cy, a, energy, accent)) {
            break;
          }
          // Future custom plugin nodes: Clean 3D Wireframe Diamond
          const pts = [[0, -24, 0], [22, 0, 0], [0, 24, 0], [-22, 0, 0], [0, 0, 22], [0, 0, -22]].map(([x, y, z]) => {
            const p = rotXY(x, y, z, 0.35, a * 0.9);
            return project3D(p.x, p.y, p.z, cx, cy);
          });
          ctx.strokeStyle = accent;
          ctx.lineWidth = 1.3;
          for (const [i, j] of [[0, 1], [1, 2], [2, 3], [3, 0], [0, 4], [2, 4], [0, 5], [2, 5]]) {
            ctx.beginPath();
            ctx.moveTo(pts[i].x, pts[i].y);
            ctx.lineTo(pts[j].x, pts[j].y);
            ctx.stroke();
          }
          break;
        }
      }

      ctx.restore();
    };

    drawFrame(phaseRef.current, boostRef.current);

    let last = performance.now();
    let lastDraw = last;
    const tick = (now: number) => {
      const animOff = document.documentElement.dataset.anim === 'off';
      if (!animOff) {
        const active = isRunningRef.current || hoveredRef.current;
        const minInterval = active ? 16 : 42; // 60fps active, gentle ~24fps ambient loop
        if (now - lastDraw >= minInterval) {
          const dt = Math.min(0.06, (now - last) / 1000);
          last = now;
          lastDraw = now;
          const targetBoost = isPulsingRef.current ? 1.0 : 0.0;
          boostRef.current += (targetBoost - boostRef.current) * Math.min(1, dt * 6);
          const baseSpeed = active ? 1.25 : 0.55;
          phaseRef.current += dt * (baseSpeed + boostRef.current * 1.15);
          drawFrame(phaseRef.current, boostRef.current);
        }
      } else {
        last = now;
      }
      rafId = requestAnimationFrame(tick);
    };
    rafId = requestAnimationFrame(tick);

    return () => {
      if (rafId) cancelAnimationFrame(rafId);
    };
  }, [nodeType, accent, isCore]);

  return (
    <div
      onMouseEnter={() => setHovered(true)}
      onMouseLeave={() => setHovered(false)}
      className="relative w-full h-full flex items-center justify-center"
    >
      <canvas ref={canvasRef} className="w-full h-full object-contain block" />
      {isCore && (
        <span
          className="pointer-events-none absolute bottom-1.5 left-2 px-1.5 py-0.5 rounded-md text-[8.5px] font-mono font-bold uppercase tracking-wider border backdrop-blur-sm"
          style={{
            backgroundColor: `${accent}22`,
            borderColor: `${accent}66`,
            color: accent,
          }}
        >
          Core Engine
        </span>
      )}
      {isRunning && (
        <span className="pointer-events-none absolute top-1.5 right-2 px-1.5 py-0.5 rounded-md bg-emerald-500/20 border border-emerald-400/45 text-[8.5px] font-mono font-semibold text-emerald-200">
          LIVE
        </span>
      )}
    </div>
  );
}
