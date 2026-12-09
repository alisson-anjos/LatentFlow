"""Frozen promptable segmenters driven by prompt tokens (no text encoder of their own needed).

``SEGMENTERS`` maps a Segmentation Model node's ``family`` to its loader module; each module
exposes ``load_sam``-style ``load(checkpoint, device)``, ``encode_image``, ``last_level``,
``ground`` and ``query_outputs``.
"""

SEGMENTERS: dict[str, str] = {
    "SAM 3.1": "latentflow.models.segmentation.sam3",
    "SAM 3": "latentflow.models.segmentation.sam3",
}


def segmenter_module(family: str):
    import importlib

    if family not in SEGMENTERS:
        raise RuntimeError(f"Unknown segmentation family '{family}'. Available: {', '.join(SEGMENTERS)}.")
    return importlib.import_module(SEGMENTERS[family])
