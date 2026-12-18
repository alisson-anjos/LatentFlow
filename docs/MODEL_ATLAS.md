# Model Atlas

Open **Model Atlas** from the telemetry strip. With no run selected it shows a labeled example. In **Trainer Engine → Model Atlas · Capture interval**, choose the default for this workflow. The stored field `atlas_trace_every` remains an integer, so older workflows keep custom intervals.

## Choosing an interval

| Setting | Sampling schedule | Suggested use |
| --- | --- | --- |
| Off (default) | No new connection samples | Prioritize training throughput |
| Every step | Every optimizer step | Short diagnostics, highest CPU overhead |
| Every 10 steps | First step, then multiples of 10 | Monitor changes during training |
| Every 50 steps | First step, then multiples of 50 | Longer runs |
| Every 100 steps | First step, then multiples of 100 | Occasional checks |

During native training, change the dropdown in the Atlas header to override this run only. A changed positive interval samples the next step and then follows the global step numbers. A step already in progress may finish its capture. Off retains the most recent snapshot. Closing the window or hiding the tab suspends 3D rendering while capture continues according to the interval. **Track Block Activity Heatmap** independently enables per-block gradients. Either setting enables the module snapshot.

## Resource usage

Open **Resource usage** in the inspector for the last sampled step. Time covers training work through snapshot creation, before reporting, previews and checkpoints. RAM shows Linux process resident memory. VRAM shows PyTorch allocations on the trainer device, excluding browser memory and allocator reserves. Unavailable readings are omitted. These are end-of-step readings and can miss transient peaks.

Δ compares the sampled value with the median of up to eight recent unsampled steps collected while tracing was enabled. It is absent until there is a baseline, including runs sampled every step from the start. Warm-up, batch shape and caching can change the result. For a controlled comparison, repeat the same workflow with Off and the chosen interval using identical inputs and compare throughput and peak memory after warm-up.

Capture adds CPU work and temporary metadata in RAM. The tracker keeps weak tensor references and never duplicates model weights. A longer interval reduces average work but can leave peak memory unchanged. Each sampled prediction instruments at most 8,192 modules and allows 65,536 tracking events across hooks, tensor inputs, outputs and dependency paths. A limited trace is labeled as incomplete. This is a record budget, not a byte limit on the model, architecture or process. The session keeps the latest detailed trace and a bounded history of call sequences. The browser reduces moving particles and curve detail as visible graphs grow.

## Replay and activity grid

With the Vite development server running, open `/atlas-preview.html#flight` or `/atlas-preview.html#grid` for the illustrated preview.

Choose **Replay** to follow the first sampled prediction of a native training step. The moving point follows module entry hooks in execution order, including repeated calls. Strands visualize that ordering. For tensor dependencies switch to **Observed connections**. Playback speed is illustrative. This view does not measure per-call latency, token IDs or expert routing probabilities.

Use the step selector or upper strip to select a capture, then scrub calls, play through subsequent captures, or use the arrow buttons. **Follow call** keeps the current plate centered. Dragging switches to **Free pan**. Use the wheel or zoom buttons to change scale. During training **Live** returns to the latest capture. Playback pins the selected step while new captures arrive.

**Activity grid** shows one row per registered module. The columns count calls in successive groups starting at the indicated call number. **Compare steps** counts calls across entire sampled predictions. Select a populated cell to inspect the first matching call. An empty cell in a partial capture does not prove a module was inactive. When enabled, the gradient chart uses the recorded block L2 values for the selected step.

The session keeps up to 64 sequences within a 2 MiB serialized history budget. The browser requests updates through `GET /api/runs/{run_id}/atlas/replay?after=N` and retains at most 300,000 call IDs plus any pinned sample. The history contains module IDs and step summaries, without weights or activations. Capture frequency is unchanged. Recordings made before ordered hooks were introduced cannot reconstruct repeated calls.

Use the download button to save the available sequences and model metadata as JSON before stopping the server. Open the file with the folder button in the Atlas header. Files up to 32 MiB are read locally. Switching back to architecture leaves file playback. The example uses registration order and is explicitly marked as a demonstration.

## Observed connections

The first standard prediction of a sampled step is instrumented on the primary model. This excludes validation, auxiliary sampling, other data-parallel replicas, remaining microbatches and backward passes. After the step, **Observed connections** displays the latest sample with its own step number. The current training step can be newer. Moving dots illustrate direction only. Their speed does not measure throughput.

Each arc represents a pair of visible modules with at least one observed handoff, possibly between descendants. The inspector lists exact module paths, counts, shapes and dtypes. Calls count direct module invocations. Containers accessed by indexing can have zero calls even when their children run.

A direct handoff requires the same live tensor and unchanged version counter. On supported PyTorch builds the sampler also propagates module origins through single-output, non-mutating eager operators. The inspector includes the observed operator chain and the first input/output tensor shapes. These are execution dependencies, not numerical attribution. Operator chains longer than 32, mutable operations, fused or multi-output kernels, compiled graphs, inference tensors and direct calls to `forward` may leave gaps. Older snapshots contain direct handoffs only.

Solid lines show captured dependencies. Dashed lines link each submodule to its container and do not imply data transfer. The inspector retains incoming and outgoing dependencies outside the current view.

## Navigation

Click a matrix or scroll in over it to open its children. Select a module without opening it from the bottom strip or parameter chart. Use **Isolate layer** to hide surrounding stacks. Dimmed matrices at the sides represent siblings of the parent. Use Back or Escape to return. Drag to rotate, pinch or scroll over empty space to zoom, and use the circular arrow to restore the camera. The strip and parameter inspector remain usable without WebGL.

In an expanded module, small matrices represent up to 16 immediate children per visible group. Click a small matrix to select its child directly. Open the group to browse every child. Lines to the smaller matrices illustrate module containment.

The Architecture view colors modules by position. The animated strands and matrix dots illustrate the structure and do not represent actual data flow or weight values. Pause the animation using the lower left control. Select **Block gradient L2** for measured values.

- The scene follows PyTorch registration order. It does not infer execution paths or attention links. Shared parameters count once, under their first registered owner. Devices, shapes and precision reflect the initial snapshot and can change with offloading.
- In gradient mode, cyan through orange shows the L2 gradient norm relative to the maximum among visible blocks at that step. Compare numerical values across steps. Violet marks trainable modules without a reading. Gray marks modules without trainable parameters.
- Only blocks recognized by the existing BlockGradients tracker get numeric readings. Ambiguous suffixes and individual projections without their own measurement display a dash.

## Integration

The native training loop snapshots module metadata once. Optional prediction hooks keep weak references and are removed before loss computation. The WebSocket advertises the latest sample number in `atlas_step`. Only the open Atlas requests `/api/runs/{run_id}/atlas/trace` to retrieve counts and edges. The session holds JSON-compatible values only. GET `/api/runs/{run_id}/atlas` serves them separately from the standard WebSocket payload. The UI joins each gradient index to that run's existing `block_grads` vector. The Three.js scene loads on demand.

The snapshot is available until the session is replaced or the server restarts. SQLite history alone, inference and separate training engines do not provide Atlas snapshots.
