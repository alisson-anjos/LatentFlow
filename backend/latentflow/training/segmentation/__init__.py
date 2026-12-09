"""Grounded promptable segmentation: a frozen VLM's grounding states drive a frozen segmenter.

Built from generic graph nodes (LLM / VLM encoder in "grounding heads" mode, Tensor Adapter in
"grounding prompt tokens" mode, Segmentation Model, Segmentation Loss, Trainer Engine). Modules:

- ``data``: referring-segmentation records (RefCOCO-family tables) and COCO image stores.
- ``losses``: query matching, mask and presence losses.
- ``metrics``: cIoU / mIoU / precision@0.5 / no-target accuracy.
- ``pipeline``: VLM readout -> prompt adapter -> segmenter for one image.
- ``trainer``: the training loop with LatentFlow's telemetry callbacks.
"""
