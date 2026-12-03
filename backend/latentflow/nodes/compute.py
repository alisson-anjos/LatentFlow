from latentflow.core.registry import BaseNode, register_node
from latentflow.core.types import NodeSpec, ParamSpec, PortSpec, PortType


@register_node
class GPUDeviceNode(BaseNode):
    spec = NodeSpec(
        type="gpu_device",
        title="GPU / Compute Target",
        category="Compute",
        icon="gpu",
        accent="#10b981",
        description="Assigns specific GPUs (single or multi-GPU), distributed strategy (DDP/FSDP2/DeepSpeed/Expert Parallel), or Cloud Pod target (RunPod / Vast.ai) to any Backbone, VLM, or Trainer node.",
        inputs=[],
        outputs=[
            PortSpec(id="device", label="Compute Device", port_type=PortType.DEVICE),
        ],
        params=[
            ParamSpec(
                name="execution_target",
                label="Execution Host",
                kind="select",
                default="local_gpu",
                options=["local_gpu", "runpod_cloud", "vastai_cloud"],
            ),
            ParamSpec(
                name="gpu_ids",
                label="GPU Selection",
                kind="select",
                default="cuda:0",
                options=["auto", "cuda:0", "cuda:1", "cuda:0,1", "cuda:0,1,2,3", "all_gpus", "cpu"],
            ),
            ParamSpec(
                name="distributed_mode",
                label="Parallelism",
                kind="select",
                default="single_gpu",
                options=["single_gpu", "accelerate_ddp", "fsdp2", "deepspeed_zero2", "expert_parallel"],
            ),
            ParamSpec(
                name="vram_limit_gb",
                label="VRAM Soft Limit (GB)",
                kind="integer",
                default=30,
                min=4,
                max=192,
            ),
            ParamSpec(
                name="tf32_enabled",
                label="Enable TF32 / FlashAttn",
                kind="boolean",
                default=True,
            ),
        ],
    )


@register_node
class KernelAcceleratorNode(BaseNode):
    spec = NodeSpec(
        type="kernel_accelerator",
        title="Attention & Kernel Accelerator",
        category="Compute",
        icon="zap",
        accent="#fb923c",
        description="Optional: selects hardware-accelerated attention kernels (PyTorch SDPA Flash, FlashAttention-2/3, SageAttention, xFormers), TF32, and torch.compile — with automatic GPU SM check and safe fallback when a kernel is not compiled on this machine.",
        inputs=[
            PortSpec(id="device", label="GPU Target", port_type=PortType.DEVICE, required=False),
        ],
        outputs=[
            PortSpec(id="device", label="Accelerated Compute", port_type=PortType.DEVICE),
        ],
        params=[
            ParamSpec(
                name="attention_backend",
                label="Attention Kernel",
                kind="select",
                default="auto",
                options=[
                    "auto",
                    "sdpa_flash",
                    "sdpa_efficient",
                    "flash_attn_2",
                    "flash_attn_3",
                    "sage_attn",
                    "xformers",
                    "sdpa_math",
                ],
                description="Auto picks the fastest installed kernel for your GPU SM. FlashAttn-2/3 and SageAttention require machine-compiled wheels; SageAttention is forward/inference-focused (falls back safely during backward).",
            ),
            ParamSpec(
                name="enable_tf32",
                label="Enable TF32 Matmul (Ampere+)",
                kind="boolean",
                default=True,
                description="Free speedup on RTX 30xx/40xx/50xx, A40, L40, H100 with negligible precision impact.",
            ),
            ParamSpec(
                name="enable_torch_compile",
                label="Enable torch.compile (Triton JIT)",
                kind="boolean",
                default=False,
                description="Compiles DiT blocks with Triton for your exact GPU. Step 1 takes longer (warmup), subsequent steps run faster.",
            ),
            ParamSpec(
                name="compile_mode",
                label="torch.compile Mode",
                kind="select",
                default="default",
                options=["default", "reduce-overhead", "max-autotune-no-cudagraphs"],
                visible_when={"enable_torch_compile": [True]},
            ),
            ParamSpec(
                name="fallback_to_sdpa",
                label="Safe Fallback to PyTorch SDPA",
                kind="boolean",
                default=True,
                description="If the requested compiled kernel (FlashAttn / SageAttn / xFormers) is not installed on this machine, log install instructions and fall back cleanly to PyTorch SDPA Flash.",
            ),
        ],
    )


@register_node
class MergeSignalsNode(BaseNode):
    spec = NodeSpec(
        type="merge_signals",
        title="Merge Signals",
        category="Compute",
        icon="layers",
        accent="#818cf8",
        description="Append items from Input B after Input A into a single list, preserving their order and types.",
        inputs=[
            PortSpec(id="a", label="Input A", port_type=PortType.ANY),
            PortSpec(id="b", label="Input B", port_type=PortType.ANY),
        ],
        outputs=[PortSpec(id="items", label="Merged Items", port_type=PortType.ANY)],
        params=[],
    )


@register_node
class RerouteNode(BaseNode):
    spec = NodeSpec(
        type="reroute",
        title="Reroute",
        category="Compute",
        icon="reroute",
        accent="#94a3b8",
        description="Compact signal junction node for organizing wires and fanning one output out to multiple target nodes.",
        inputs=[
            PortSpec(id="in", label="In", port_type=PortType.ANY),
        ],
        outputs=[
            PortSpec(id="out", label="Out", port_type=PortType.ANY),
        ],
        params=[],
    )
