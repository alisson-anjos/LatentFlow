import { workflowGlyphs } from './workflowGlyphs';

interface NodeArtworkProps {
  type: string;
  accent: string;
  active?: boolean;
  size?: number;
}

/**
 * Custom animated vector artwork representing each modular block's identity.
 * Animates subtly during active processing / training steps.
 */
export function NodeArtwork({ type, accent, active = false, size = 36 }: NodeArtworkProps) {
  return (
    <svg
      width={size}
      height={size}
      viewBox="0 0 40 40"
      fill="none"
      className="shrink-0 overflow-visible"
    >
      <defs>
        <radialGradient id={`glow-${type}`} cx="50%" cy="50%" r="50%">
          <stop offset="0%" stopColor={accent} stopOpacity="0.45" />
          <stop offset="100%" stopColor={accent} stopOpacity="0.02" />
        </radialGradient>
      </defs>

      <rect
        x="2"
        y="2"
        width="36"
        height="36"
        rx="10"
        fill={`url(#glow-${type})`}
        stroke={accent}
        strokeOpacity={active ? 0.9 : 0.35}
        strokeWidth={active ? 1.6 : 1}
      />

      {type === 'optimizer' && (
        <g className={active ? 'origin-center animate-spin' : ''} style={{ animationDuration: '3.2s' }}>
          <circle cx="20" cy="20" r="9" stroke={accent} strokeWidth="2" strokeDasharray="4 3" />
          <path d="M21 11L15 21H20L19 29L25 19H20L21 11Z" fill={accent} />
        </g>
      )}

      {type === 'dit_model' && (
        <g>
          <polygon
            points="20,8 31,14 31,26 20,32 9,26 9,14"
            stroke={accent}
            strokeWidth="1.8"
            fill={`${accent}18`}
          />
          <path d="M9 14L20 20L31 14M20 20V32" stroke={accent} strokeWidth="1.4" strokeOpacity="0.8" />
          <circle cx="20" cy="20" r="3" fill={accent} className={active ? 'animate-ping' : ''} />
        </g>
      )}

      {type === 'vlm_critic' && (
        <g>
          <path
            d="M7 20C10.5 13.5 15 11 20 11C25 11 29.5 13.5 33 20C29.5 26.5 25 29 20 29C15 29 10.5 26.5 7 20Z"
            stroke={accent}
            strokeWidth="1.8"
            fill={`${accent}16`}
          />
          <circle cx="20" cy="20" r="4.5" stroke={accent} strokeWidth="1.8" />
          <circle cx="20" cy="20" r="2" fill={accent} className={active ? 'animate-pulse' : ''} />
        </g>
      )}

      {type === 'rl_objective' && (
        <g>
          <path d="M13 11H27V18C27 22 24 25 20 25C16 25 13 22 13 18V11Z" stroke={accent} strokeWidth="1.8" fill={`${accent}20`} />
          <path d="M20 25V30M15 30H25" stroke={accent} strokeWidth="1.8" strokeLinecap="round" />
          <circle cx="20" cy="17" r="2.2" fill={accent} className={active ? 'animate-pulse' : ''} />
        </g>
      )}

      {type === 'dataset_loader' && (
        <g>
          <ellipse cx="20" cy="12" rx="9" ry="3.5" stroke={accent} strokeWidth="1.6" fill={`${accent}22`} />
          <path d="M11 12V20C11 22 15 23.5 20 23.5C25 23.5 29 22 29 20V12" stroke={accent} strokeWidth="1.6" />
          <path d="M11 20V27C11 29 15 30.5 20 30.5C25 30.5 29 29 29 27V20" stroke={accent} strokeWidth="1.6" />
        </g>
      )}

      {type === 'dataset_augment' && (
        <g>
          <rect x="10" y="10" width="12" height="12" rx="2.5" stroke={accent} strokeWidth="1.6" fill={`${accent}18`} />
          <rect x="18" y="18" width="12" height="12" rx="2.5" stroke={accent} strokeWidth="1.6" strokeDasharray={active ? '3 2' : undefined} />
          <path d="M25 11L29 15M29 11L25 15" stroke={accent} strokeWidth="1.5" strokeLinecap="round" />
        </g>
      )}

      {type === 'dataset_filter' && (
        <g>
          <path d="M9 11H31L23 20.5V29L17 26.5V20.5L9 11Z" stroke={accent} strokeWidth="1.7" fill={`${accent}18`} strokeLinejoin="round" />
        </g>
      )}

      {type === 'latent_cache' && (
        <g>
          <rect x="10" y="10" width="20" height="20" rx="4" stroke={accent} strokeWidth="1.7" fill={`${accent}16`} />
          <rect x="15" y="15" width="10" height="10" rx="2" fill={accent} fillOpacity={active ? 0.9 : 0.45} />
          <path d="M15 7V10M25 7V10M15 30V33M25 30V33M7 15H10M7 25H10M30 15H33M30 25H33" stroke={accent} strokeWidth="1.4" strokeLinecap="round" />
        </g>
      )}

      {type === 'custom_loss' && (
        <g>
          <path d="M9 28C13 28 14 14 20 14C26 14 27 25 31 25" stroke={accent} strokeWidth="2" strokeLinecap="round" />
          <circle cx="20" cy="14" r="2.6" fill={accent} className={active ? 'animate-ping' : ''} />
        </g>
      )}

      {type === 'gpu_device' && (
        <g>
          <rect x="8" y="12" width="24" height="16" rx="3" stroke={accent} strokeWidth="1.7" fill={`${accent}18`} />
          <circle cx="15.5" cy="20" r="3.5" stroke={accent} strokeWidth="1.5" strokeDasharray="2.5 2" className={active ? 'origin-center animate-spin' : ''} />
          <circle cx="24.5" cy="20" r="3.5" stroke={accent} strokeWidth="1.5" strokeDasharray="2.5 2" className={active ? 'origin-center animate-spin' : ''} />
          <path d="M12 28V31M20 28V31M28 28V31" stroke={accent} strokeWidth="1.5" strokeLinecap="round" />
        </g>
      )}

      {type === 'perceptual_loss' && (
        <g>
          <circle cx="20" cy="20" r="10" stroke={accent} strokeWidth="1.6" strokeDasharray="3 2" />
          <polygon points="20,12 27,20 20,28 13,20" stroke={accent} strokeWidth="1.6" fill={`${accent}22`} />
          <circle cx="20" cy="20" r="2.5" fill={accent} className={active ? 'animate-ping' : ''} />
        </g>
      )}

      {type === 'facial_pose_loss' && (
        <g strokeLinecap="round" strokeLinejoin="round">
          {/* OpenPose Stick-Figure Skeleton */}
          <circle cx="20" cy="11" r="2.6" stroke={accent} strokeWidth="1.6" fill={`${accent}25`} />
          <path d="M20 14V23M13 17L20 16L27 17M13 17L10 13M27 17L30 21M20 23L15 31M20 23L25 31" stroke={accent} strokeWidth="1.7" />
          <circle cx="13" cy="17" r="1.4" fill="#34d399" />
          <circle cx="27" cy="17" r="1.4" fill="#38bdf8" />
          <circle cx="20" cy="23" r="1.4" fill="#fbbf24" />
        </g>
      )}

      {type === 'loss_mixer' && (
        <g>
          <path d="M10 12H18L23 20H30M10 20H30M10 28H18L23 20" stroke={accent} strokeWidth="1.7" strokeLinecap="round" strokeLinejoin="round" />
          <circle cx="23" cy="20" r="3" fill={accent} className={active ? 'animate-pulse' : ''} />
        </g>
      )}

      {type === 'bucket_planner' && (
        <g>
          <rect x="8" y="9" width="10" height="10" rx="2" stroke={accent} strokeWidth="1.5" fill={`${accent}22`} />
          <rect x="21" y="9" width="11" height="6" rx="2" stroke={accent} strokeWidth="1.5" fill={`${accent}14`} />
          <rect x="21" y="18" width="11" height="13" rx="2" stroke={accent} strokeWidth="1.5" fill={`${accent}20`} />
          <rect x="8" y="22" width="10" height="9" rx="2" stroke={accent} strokeWidth="1.5" fill={`${accent}14`} />
        </g>
      )}

      {type === 'vae_decoder' && (
        <g>
          <polygon points="10,13 20,8 30,13 20,18" stroke={accent} strokeWidth="1.5" fill={`${accent}25`} />
          <path d="M10 20L20 25L30 20" stroke={accent} strokeWidth="1.5" strokeLinecap="round" />
          <path d="M10 27L20 32L30 27" stroke={accent} strokeWidth="1.5" strokeLinecap="round" />
        </g>
      )}

      {type === 'sample_generator' && (
        <g>
          <rect x="8" y="12" width="24" height="17" rx="3" stroke={accent} strokeWidth="1.6" fill={`${accent}16`} />
          <circle cx="20" cy="20.5" r="4.5" stroke={accent} strokeWidth="1.6" />
          <circle cx="20" cy="20.5" r="1.8" fill={accent} className={active ? 'animate-ping' : ''} />
          <path d="M15 12L17 9H23L25 12" stroke={accent} strokeWidth="1.5" strokeLinejoin="round" />
        </g>
      )}

      {type === 'trigger_alert' && (
        <g>
          {/* Bell body */}
          <path
            d="M20 8c-4.4 0-7 3-7 7.2V21l-2 2.5h18L27 21v-5.8C27 11 24.4 8 20 8z"
            fill={`${accent}24`}
            stroke={accent}
            strokeWidth="1.7"
            strokeLinejoin="round"
          />
          <path d="M17.5 26a2.8 2.8 0 0 0 5 0" stroke={accent} strokeWidth="1.7" strokeLinecap="round" fill="none" />
          {/* Sound waves */}
          <path
            d="M8.5 14c-1.5 2-1.5 5 0 7M31.5 14c1.5 2 1.5 5 0 7"
            stroke={accent}
            strokeWidth="1.4"
            strokeLinecap="round"
            opacity={active ? 1 : 0.65}
            fill="none"
          />
        </g>
      )}

      {type === 'noise_scheduler' && (
        <g>
          {/* Noise bell distribution curve */}
          <path
            d="M7 28 C12 28, 14 11, 20 11 C26 11, 28 28, 33 28 Z"
            fill={`${accent}28`}
          />
          <path
            d="M7 28 C12 28, 14 11, 20 11 C26 11, 28 28, 33 28"
            stroke={accent}
            strokeWidth="1.9"
            strokeLinecap="round"
            fill="none"
          />
          <line x1="20" y1="11" x2="20" y2="28" stroke={accent} strokeWidth="1.1" strokeDasharray="2 2" opacity="0.7" />
        </g>
      )}

      {type === 'data_preview' && (
        <g>
          {/* Optical Probe Eye */}
          <path d="M5 20 Q20 9 35 20 Q20 31 5 20 Z" fill={`${accent}1c`} stroke={accent} strokeWidth="1.7" />
          <circle cx="20" cy="20" r="5" fill={`${accent}35`} stroke={accent} strokeWidth="1.6" />
          <circle cx="20" cy="20" r="2" fill="#ffffff" />
        </g>
      )}

      {type === 'image_metrics' && (
        <g>
          {/* Side-by-side comparison frames + check */}
          <rect x="6" y="10" width="12" height="14" rx="2" fill={`${accent}22`} stroke={accent} strokeWidth="1.5" />
          <rect x="22" y="16" width="12" height="14" rx="2" fill={`${accent}32`} stroke={accent} strokeWidth="1.5" />
          <path d="M16 14 L24 20" stroke={accent} strokeWidth="1.4" strokeDasharray="2 2" />
          <path d="M25 23 l2.2 2.2 4-4.2" stroke="#ffffff" strokeWidth="1.6" strokeLinecap="round" strokeLinejoin="round" fill="none" />
        </g>
      )}

      {type === 'lora_adapter' && (
        <g>
          {/* Low-Rank Bottleneck A x B */}
          <rect x="7" y="9" width="5" height="22" rx="1.5" fill={`${accent}35`} stroke={accent} strokeWidth="1.5" />
          <rect x="17.5" y="15" width="5" height="10" rx="1.5" fill={`${accent}65`} stroke={accent} strokeWidth="1.5" />
          <rect x="28" y="9" width="5" height="22" rx="1.5" fill={`${accent}35`} stroke={accent} strokeWidth="1.5" />
          <path d="M12 16 L17.5 19 M22.5 19 L28 16" stroke={accent} strokeWidth="1.3" />
        </g>
      )}

      {type === 'lr_scheduler' && (
        <g>
          {/* Warmup + Cosine Decay LR Curve */}
          <path d="M6 29 L6 9 M6 29 L34 29" stroke={accent} strokeWidth="1.2" opacity="0.5" />
          <path d="M7 28 L12 12 C18 12, 23 25, 33 27" stroke={accent} strokeWidth="2" strokeLinecap="round" fill="none" />
          <circle cx="12" cy="12" r="2.2" fill="#ffffff" />
        </g>
      )}

      {type === 'metrics_monitor' && (
        <g>
          {/* Telemetry Bars + Trend */}
          <rect x="8" y="21" width="4" height="8" rx="1" fill={`${accent}55`} />
          <rect x="14.5" y="16" width="4" height="13" rx="1" fill={`${accent}75`} />
          <rect x="21" y="12" width="4" height="17" rx="1" fill={`${accent}99`} />
          <rect x="27.5" y="9" width="4" height="20" rx="1" fill={accent} />
        </g>
      )}

      {type === 'reroute' && (
        <g>
          {/* Signal Split Junction */}
          <path d="M6 20 H18 M18 20 C23 20 23 13 33 13 M18 20 C23 20 23 27 33 27" stroke={accent} strokeWidth="1.9" strokeLinecap="round" fill="none" />
          <circle cx="18" cy="20" r="3" fill={accent} />
        </g>
      )}

      {type === 'save_to_disk' && (
        <g>
          {/* Drive / Save Floppy */}
          <rect x="8" y="8" width="24" height="24" rx="3" fill={`${accent}22`} stroke={accent} strokeWidth="1.7" />
          <rect x="13" y="8" width="12" height="8" rx="1" fill={`${accent}45`} stroke={accent} strokeWidth="1.3" />
          <rect x="12" y="21" width="16" height="11" rx="1.5" fill={`${accent}30`} stroke={accent} strokeWidth="1.3" />
        </g>
      )}

      {type === 'segmentation_model' && (
        <g>
          {/* Object outline with the chosen query inside */}
          <rect x="6" y="8" width="28" height="24" rx="2" stroke={`${accent}80`} strokeWidth="1.1" />
          <path d="M12 26 C10 18 16 12 22 13 C29 14 31 21 27 26 C24 30 15 30 12 26 Z" fill={`${accent}35`} stroke={accent} strokeWidth="1.5" />
          <circle cx="21" cy="21" r="2.2" fill={accent} />
        </g>
      )}

      {type === 'segmentation_loss' && (
        <g>
          {/* Predicted vs ground-truth mask overlap */}
          <ellipse cx="16" cy="20" rx="9" ry="7" stroke={`${accent}aa`} strokeWidth="1.4" />
          <ellipse cx="24" cy="20" rx="9" ry="7" fill={`${accent}30`} stroke={accent} strokeWidth="1.5" />
        </g>
      )}

      {type === 'tensor_adapter' && (
        <g>
          {/* Dimension Projection Bridge */}
          <rect x="6" y="13" width="9" height="14" rx="2" fill={`${accent}28`} stroke={accent} strokeWidth="1.5" />
          <rect x="25" y="9" width="9" height="22" rx="2" fill={`${accent}40`} stroke={accent} strokeWidth="1.5" />
          <path d="M15 16 L25 12 M15 20 L25 20 M15 24 L25 28" stroke={accent} strokeWidth="1.4" strokeLinecap="round" />
        </g>
      )}

      {type === 'text_encoder' && (
        <g>
          {/* Token Chips -> Embedding Vector Matrix */}
          <rect x="8" y="11" width="10" height="4.5" rx="1.5" fill={`${accent}35`} stroke={accent} strokeWidth="1.2" />
          <rect x="8" y="18" width="12" height="4.5" rx="1.5" fill={`${accent}55`} stroke={accent} strokeWidth="1.2" />
          <rect x="8" y="25" width="9" height="4.5" rx="1.5" fill={`${accent}35`} stroke={accent} strokeWidth="1.2" />
          <rect x="24" y="11" width="3.5" height="4.5" rx="1" fill={accent} />
          <rect x="29" y="11" width="3.5" height="4.5" rx="1" fill={accent} opacity="0.5" />
          <rect x="24" y="18" width="3.5" height="4.5" rx="1" fill={accent} opacity="0.7" />
          <rect x="29" y="18" width="3.5" height="4.5" rx="1" fill={accent} />
          <rect x="24" y="25" width="3.5" height="4.5" rx="1" fill={accent} opacity="0.4" />
          <rect x="29" y="25" width="3.5" height="4.5" rx="1" fill={accent} opacity="0.85" />
        </g>
      )}

      {type === 'platos_key' && (
        <g>
          {/* Plato's Key: Orthogonal Procrustes Key aligning two latent rings */}
          <circle cx="13" cy="20" r="6" fill={`${accent}28`} stroke={accent} strokeWidth="1.8" />
          <circle cx="13" cy="20" r="2.2" fill="#ffffff" opacity="0.85" />
          <path d="M19 20 H33 M28 20 V25 M32 20 V24" stroke={accent} strokeWidth="2" strokeLinecap="round" strokeLinejoin="round" />
          <circle cx="30" cy="11" r="2" fill={accent} opacity="0.65" />
          <path d="M23 11 H27" stroke={accent} strokeWidth="1.3" strokeLinecap="round" opacity="0.55" />
        </g>
      )}

      {type === 'checkpoint_sync' && (
        <g>
          {/* Cloud Sync Up/Down */}
          <path d="M11 26 H29 C32.5 26 34 23.5 34 21 C34 18.5 32 16.5 29.5 16.5 C29 12.5 25.5 10 21.5 10 C18 10 15 12 14 15.5 C10.8 15.8 8.5 18.2 8.5 21 C8.5 23.8 10.5 26 11 26 Z" fill={`${accent}24`} stroke={accent} strokeWidth="1.6" strokeLinejoin="round" />
          <path d="M17 22 V16 M14.8 18.2 L17 16 L19.2 18.2" stroke="#ffffff" strokeWidth="1.5" strokeLinecap="round" strokeLinejoin="round" />
          <path d="M23.5 16 V22 M21.3 19.8 L23.5 22 L25.7 19.8" stroke={accent} strokeWidth="1.5" strokeLinecap="round" strokeLinejoin="round" />
        </g>
      )}

      {type === 'kernel_accelerator' && (
        <g>
          {/* Lightning Bolt inside Hex Kernel */}
          <polygon points="20,6 32,13 32,27 20,34 8,27 8,13" fill={`${accent}20`} stroke={accent} strokeWidth="1.6" strokeLinejoin="round" />
          <polygon points="21,11 14,21 20,21 19,29 26,19 20,19" fill={accent} />
        </g>
      )}

      {type === 'trainer_engine' && (
        <g>
          {/* Engine Ring + Play Core */}
          <circle cx="20" cy="20" r="11.5" fill={`${accent}1a`} stroke={accent} strokeWidth="1.7" strokeDasharray={active ? '5 3' : undefined} />
          <polygon points="17,14 27,20 17,26" fill={accent} />
        </g>
      )}

      {type === 'vae_encoder' && (
        <g>
          {/* Pixel -> Latent Compression Funnel */}
          <polygon points="7,9 19,15 19,25 7,31" fill={`${accent}28`} stroke={accent} strokeWidth="1.6" strokeLinejoin="round" />
          <rect x="24" y="15" width="9" height="10" rx="2" fill={`${accent}55`} stroke={accent} strokeWidth="1.6" />
          <path d="M19 20 H24" stroke={accent} strokeWidth="1.6" />
        </g>
      )}

      {type === 'video_frame_extractor' && (
        <g>
          {/* Filmstrip + Extracted Frame */}
          <rect x="6" y="10" width="16" height="20" rx="2" fill={`${accent}20`} stroke={accent} strokeWidth="1.5" />
          <line x1="10" y1="10" x2="10" y2="30" stroke={accent} strokeWidth="1.1" opacity="0.6" />
          <rect x="24" y="13" width="10" height="14" rx="2" fill={`${accent}45`} stroke={accent} strokeWidth="1.6" />
          <path d="M19 20 H24" stroke="#ffffff" strokeWidth="1.5" strokeLinecap="round" />
        </g>
      )}

      {type === 'load_image' && (
        <g>
          {/* Single Image Frame + Mountain/Sun */}
          <rect x="7" y="9" width="26" height="22" rx="3" fill={`${accent}22`} stroke={accent} strokeWidth="1.7" />
          <circle cx="14.5" cy="15.5" r="2.2" fill="#ffffff" />
          <path d="M9 27 L16 20 L21 25 L25 21 L31 27" fill="none" stroke={accent} strokeWidth="1.7" strokeLinejoin="round" />
        </g>
      )}

      {type === 'load_video' && (
        <g>
          {/* Clapper / Video Frame + Play Triangle */}
          <rect x="6.5" y="10" width="27" height="20" rx="3" fill={`${accent}22`} stroke={accent} strokeWidth="1.7" />
          <polygon points="17,15 26,20 17,25" fill="#ffffff" />
          <circle cx="10.5" cy="13.5" r="1.1" fill={accent} />
          <circle cx="10.5" cy="26.5" r="1.1" fill={accent} />
        </g>
      )}

      {type === 'load_text' && (
        <g>
          {/* Text Document + Prompt Lines */}
          <rect x="8.5" y="7" width="23" height="26" rx="3" fill={`${accent}22`} stroke={accent} strokeWidth="1.7" />
          <line x1="13" y1="14" x2="27" y2="14" stroke="#ffffff" strokeWidth="1.8" strokeLinecap="round" />
          <line x1="13" y1="20" x2="25" y2="20" stroke={accent} strokeWidth="1.7" strokeLinecap="round" />
          <line x1="13" y1="26" x2="21" y2="26" stroke={accent} strokeWidth="1.7" strokeLinecap="round" opacity="0.75" />
        </g>
      )}

      {type === 'arch_clone' && (
        <g>
          {/* Mirror Blueprint Clone */}
          <rect x="7" y="9" width="13" height="16" rx="2.5" stroke={accent} strokeWidth="1.6" strokeDasharray="3 2" fill={`${accent}14`} />
          <rect x="19" y="15" width="14" height="16" rx="2.5" stroke="#ffffff" strokeWidth="1.7" fill={`${accent}30`} className="animate-pulse" style={{ animationDuration: active ? '1.1s' : '3.2s' }} />
          <path d="M16 14 L22 14 L22 11 L27 16 L22 21 L22 18 L16 18 Z" fill={accent} />
        </g>
      )}

      {type === 'arch_input_stem' && (
        <g>
          {/* Patchify Grid -> Token Vector */}
          <rect x="7" y="10" width="6" height="6" rx="1.2" fill={`${accent}50`} stroke={accent} strokeWidth="1.2" className="animate-pulse" style={{ animationDuration: '2.6s' }} />
          <rect x="14.5" y="10" width="6" height="6" rx="1.2" fill={`${accent}30`} stroke={accent} strokeWidth="1.2" />
          <rect x="7" y="17.5" width="6" height="6" rx="1.2" fill={`${accent}30`} stroke={accent} strokeWidth="1.2" />
          <rect x="14.5" y="17.5" width="6" height="6" rx="1.2" fill={`${accent}65`} stroke={accent} strokeWidth="1.2" className="animate-pulse" style={{ animationDuration: active ? '0.9s' : '2.2s' }} />
          <path d="M23 17 H28 M26 14 L29 17 L26 20" stroke="#ffffff" strokeWidth="1.6" strokeLinecap="round" strokeLinejoin="round" />
          <rect x="30" y="11" width="3.5" height="18" rx="1.5" fill={accent} />
        </g>
      )}

      {type === 'arch_block_stack' && (
        <g>
          {/* Repeatable Transformer / MoE Layer Stack */}
          <polygon points="20,7 32,12 20,17 8,12" stroke={accent} strokeWidth="1.6" fill={`${accent}42`} className="animate-pulse" style={{ animationDuration: active ? '0.9s' : '2.4s' }} />
          <polygon points="20,15 32,20 20,25 8,20" stroke="#ffffff" strokeWidth="1.5" fill={`${accent}28`} className="animate-pulse" style={{ animationDuration: active ? '1.1s' : '3.0s' }} />
          <polygon points="20,23 32,28 20,33 8,28" stroke={accent} strokeWidth="1.6" fill={`${accent}18`} />
        </g>
      )}

      {type === 'arch_output_head' && (
        <g>
          {/* Unpatchify / Projection Target Head */}
          <circle cx="20" cy="20" r="10" stroke={accent} strokeWidth="1.7" fill={`${accent}16`} />
          <circle cx="20" cy="20" r="5.5" stroke="#ffffff" strokeWidth="1.5" strokeDasharray="3 2" className="animate-spin" style={{ animationDuration: active ? '2s' : '9s', transformOrigin: '20px 20px' }} />
          <circle cx="20" cy="20" r="2.2" fill={accent} className={active ? 'animate-ping' : 'animate-pulse'} />
        </g>
      )}

      {type === 'arch_compile' && (
        <g>
          {/* Neural Circuit Compiler Chip */}
          <rect x="11" y="11" width="18" height="18" rx="3" stroke={accent} strokeWidth="1.8" fill={`${accent}26`} />
          <circle cx="16" cy="16" r="1.8" fill="#ffffff" className="animate-pulse" style={{ animationDuration: '2s' }} />
          <circle cx="24" cy="16" r="1.8" fill="#ffffff" className="animate-pulse" style={{ animationDuration: '2.5s' }} />
          <circle cx="20" cy="24" r="2" fill={accent} className="animate-pulse" style={{ animationDuration: active ? '0.8s' : '1.8s' }} />
          <path d="M16 16 L20 24 L24 16 M16 16 H24" stroke={accent} strokeWidth="1.2" />
          <path d="M15 7V11M25 7V11M15 29V33M25 29V33M7 15H11M7 25H11M29 15H33M29 25H33" stroke={accent} strokeWidth="1.4" strokeLinecap="round" />
        </g>
      )}

      {type === 'arch_train_scratch' && (
        <g>
          {/* From-Scratch Training Flame + Loss Curve */}
          <path d="M20 8 C24 13 28 16 28 22 C28 27 24.5 31 20 31 C15.5 31 12 27 12 22 C12 18 14.5 15 16 13 C16 16 18 17 18.5 17 C17.5 14 18.5 10.5 20 8 Z" stroke={accent} strokeWidth="1.7" fill={`${accent}32`} className="animate-pulse" style={{ animationDuration: active ? '0.8s' : '2.2s' }} />
          <path d="M15 24 L18.5 21 L21.5 23 L25 18" stroke="#ffffff" strokeWidth="1.6" strokeLinecap="round" strokeLinejoin="round" />
        </g>
      )}

      {type === 'arch_sample' && (
        <g>
          {/* Euler Denoising Sparkles + Wave */}
          <path d="M20 8 L22.2 15.8 L30 18 L22.2 20.2 L20 28 L17.8 20.2 L10 18 L17.8 15.8 Z" stroke={accent} strokeWidth="1.5" fill={`${accent}35`} className="animate-spin" style={{ animationDuration: active ? '2.2s' : '10s', transformOrigin: '20px 18px' }} />
          <path d="M9 30 Q14 26 20 30 T31 30" stroke="#ffffff" strokeWidth="1.5" strokeLinecap="round" fill="none" />
        </g>
      )}

      {type === 'arch_export' && (
        <g>
          {/* Standalone Package Export */}
          <rect x="8" y="21" width="24" height="11" rx="2.5" stroke={accent} strokeWidth="1.7" fill={`${accent}22`} />
          <path d="M20 8 V22 M15 17 L20 22 L25 17" stroke="#ffffff" strokeWidth="1.8" strokeLinecap="round" strokeLinejoin="round" className="animate-bounce" style={{ animationDuration: active ? '0.9s' : '2.8s' }} />
        </g>
      )}

      {type === 'episode_dataset' && (
        <g>
          {/* Episode Dataset: film strip of steps with an agent's path running through it */}
          <rect x="7" y="11" width="26" height="18" rx="2.5" stroke={accent} strokeWidth="1.7" fill={`${accent}1c`} />
          <path d="M7 15H33M7 25H33" stroke={accent} strokeWidth="1" strokeDasharray="2 2.2" />
          <path d="M10 22 Q15 16 20 20 T30 17" stroke="#ffffff" strokeWidth="1.6" strokeLinecap="round" fill="none" />
          <circle cx="30" cy="17" r="2" fill={accent} className={active ? 'animate-ping' : 'animate-pulse'} />
        </g>
      )}

      {type === 'world_model_probe' && (
        <g>
          {/* World Model Probe: a latent orb with a probe beam reading what it knows */}
          <circle cx="17" cy="20" r="9" stroke={accent} strokeWidth="1.7" fill={`${accent}20`} />
          <circle cx="17" cy="20" r="3" fill="#ffffff" className="animate-pulse" style={{ animationDuration: active ? '0.8s' : '2.4s' }} />
          <path d="M24 15 L33 9 M24 25 L33 31" stroke={accent} strokeWidth="1.2" strokeDasharray="2 2" />
          <path d="M26 20 H34" stroke="#ffffff" strokeWidth="1.6" strokeLinecap="round" />
        </g>
      )}

      {type === 'environment' && (
        <g>
          {/* Environment: a small world (globe grid) with agents moving on it */}
          <circle cx="20" cy="20" r="11" stroke={accent} strokeWidth="1.7" fill={`${accent}1c`} />
          <path d="M9 20H31M20 9C14 15 14 25 20 31M20 9C26 15 26 25 20 31" stroke={accent} strokeWidth="1" fill="none" />
          <circle cx="14" cy="15" r="1.8" fill="#ffffff" className={active ? 'animate-ping' : 'animate-pulse'} />
          <circle cx="26" cy="24" r="1.8" fill="#ffffff" className="animate-pulse" style={{ animationDelay: '0.6s' }} />
        </g>
      )}

      {type === 'environment_rollout' && (
        <g>
          {/* Run in Environment: an agent's loop (perceive -> act -> world) with an arrow going round */}
          <path d="M11 20a9 9 0 1 1 3 6.7" stroke={accent} strokeWidth="1.8" fill="none" strokeLinecap="round" />
          <path d="M10 28 L14 27 L13 23" stroke={accent} strokeWidth="1.6" fill="none" strokeLinecap="round" strokeLinejoin="round" />
          <circle cx="20" cy="20" r="3.2" fill="#ffffff" className="animate-pulse" style={{ animationDuration: active ? '0.7s' : '2.2s' }} />
        </g>
      )}

      {type === 'train_policy_in_environment' && (
        <g>
          {/* Train Policy in Environment: a reward curve climbing to a star */}
          <path d="M8 31H32M8 31V9" stroke={accent} strokeWidth="1.2" />
          <path d="M9 29 Q15 28 18 23 T27 13" stroke="#ffffff" strokeWidth="1.7" fill="none" strokeLinecap="round" />
          <path d="M29 8l1.3 2.7 3 .4-2.2 2.1.5 3-2.6-1.4-2.6 1.4.5-3-2.2-2.1 3-.4z" fill={accent} className={active ? 'animate-ping' : 'animate-pulse'} />
        </g>
      )}

      {type === 'dataset_switch' && (
        <g>
          {/* Dataset Switch (If): two tracks (A/B) merging at a glowing switch gate */}
          <path d="M7 12 H16 Q21 12 24 20 H33" stroke={accent} strokeWidth="1.9" fill="none" strokeLinecap="round" />
          <path d="M7 28 H16 Q21 28 24 20" stroke="#a78bfa" strokeWidth="1.7" fill="none" strokeLinecap="round" strokeDasharray="3 2" />
          <circle cx="9" cy="12" r="2.2" fill={accent} className="animate-pulse" />
          <circle cx="9" cy="28" r="2.2" fill="#a78bfa" />
          <polygon points="24,15 28,20 24,25 20,20" fill="#ffffff" stroke={accent} strokeWidth="1.3" className={active ? 'animate-ping' : 'animate-pulse'} />
        </g>
      )}

      {type === 'noise_schedule_switch' && (
        <g>
          {/* Noise Curriculum Switch: two overlapping bell curves with phase divider */}
          <path d="M6 29 Q13 9 20 29" stroke={accent} strokeWidth="1.8" fill={`${accent}24`} strokeLinecap="round" />
          <path d="M18 29 Q25 9 34 29" stroke="#34d399" strokeWidth="1.8" fill="#34d39924" strokeLinecap="round" />
          <line x1="20" y1="9" x2="20" y2="31" stroke="#ffffff" strokeWidth="1.2" strokeDasharray="2 2" className={active ? 'animate-pulse' : ''} />
          <circle cx="20" cy="20" r="2.2" fill="#ffffff" />
        </g>
      )}

      {type === 'loss_gate' && (
        <g>
          {/* Conditional Loss Gate: signal curve passing through a threshold valve */}
          <line x1="6" y1="20" x2="34" y2="20" stroke="#ffffff66" strokeWidth="1.1" strokeDasharray="3 2" />
          <path d="M6 12 Q13 13 18 21 T34 27" stroke={accent} strokeWidth="1.9" fill="none" strokeLinecap="round" />
          <rect x="17" y="13" width="6" height="14" rx="2" fill={`${accent}33`} stroke="#ffffff" strokeWidth="1.4" className={active ? 'animate-pulse' : ''} />
        </g>
      )}

      {type === 'training_guard' && (
        <g>
          {/* Training Guard: hexagonal shield enclosing a stabilized heartbeat curve */}
          <path d="M20 7 L31 12 V21 C31 27 26 31 20 33 C14 31 9 27 9 21 V12 Z" fill={`${accent}22`} stroke={accent} strokeWidth="1.8" strokeLinejoin="round" />
          <path d="M13 21 H16 L18 16 L21 25 L23 19 H27" stroke="#ffffff" strokeWidth="1.6" fill="none" strokeLinecap="round" strokeLinejoin="round" className={active ? 'animate-pulse' : ''} />
        </g>
      )}

      {workflowGlyphs.has(type) && (
        <path d={workflowGlyphs.get(type)} stroke={accent} strokeWidth="2" strokeLinecap="round"
          strokeLinejoin="round" className={active ? 'animate-pulse' : ''} />
      )}
      {!workflowGlyphs.has(type) && !['optimizer', 'dit_model', 'vlm_critic', 'rl_objective', 'dataset_loader', 'dataset_augment', 'dataset_filter', 'latent_cache', 'custom_loss', 'gpu_device', 'perceptual_loss', 'facial_pose_loss', 'loss_mixer', 'bucket_planner', 'vae_decoder', 'sample_generator', 'trigger_alert', 'noise_scheduler', 'data_preview', 'image_metrics', 'lora_adapter', 'lr_scheduler', 'metrics_monitor', 'reroute', 'save_to_disk', 'tensor_adapter', 'segmentation_model', 'segmentation_loss', 'text_encoder', 'trainer_engine', 'vae_encoder', 'video_frame_extractor', 'load_image', 'load_video', 'load_text', 'arch_clone', 'arch_input_stem', 'arch_block_stack', 'arch_output_head', 'arch_compile', 'arch_train_scratch', 'arch_sample', 'arch_export', 'episode_dataset', 'world_model_probe', 'environment', 'environment_rollout', 'train_policy_in_environment', 'dataset_switch', 'noise_schedule_switch', 'loss_gate', 'training_guard'].includes(type) && (
        <g>
          <circle cx="20" cy="20" r="8" stroke={accent} strokeWidth="1.8" strokeDasharray={active ? '4 2' : undefined} />
          <circle cx="20" cy="20" r="3" fill={accent} />
        </g>
      )}
    </svg>
  );
}
