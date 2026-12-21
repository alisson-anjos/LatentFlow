"""Local neural conditioning maps. Input names and static image sizes come from the ONNX graph."""
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from latentflow.streams.base import StreamNode, both, stream_node
from latentflow.transforms.base import choice, text


def _pose(x, y, size):
    points = []
    for a, b in zip(x[0][:17], y[0][:17]):
        points.append((int(a.argmax()) * size[0] / len(a), int(b.argmax()) * size[1] / len(b))
                      if min(a.max(), b.max()) > .3 else None)
    if len(points) != 17:
        raise ValueError("Expected COCO keypoints in SimCC outputs")
    image = Image.new("RGB", size)
    draw = ImageDraw.Draw(image)
    width = max(1, min(size) // 120)
    links = [(0,1),(0,2),(1,3),(2,4),(0,5),(0,6),(5,6),(5,7),(7,9),(6,8),(8,10),
             (5,11),(6,12),(11,12),(11,13),(13,15),(12,14),(14,16)]
    for i, (a, b) in enumerate(links):
        if points[a] and points[b]:
            draw.line([points[a], points[b]], fill=f"hsl({i*20},100%,50%)", width=width)
    return image


def _maps(session, mode, frames):
    inputs = session.get_inputs()
    flow = mode == "RAFT"
    if len(inputs) != (2 if flow else 1):
        raise ValueError("Unexpected ONNX input count")
    _, channels, h, w = inputs[0].shape
    if isinstance(channels, int) and channels != 3:
        raise ValueError("Expected NCHW RGB inputs")
    previous = None
    for image in frames:
        fallback = {"RAFT": (512, 512), "DWPose": (192, 256), "Depth Anything V2": (518, 518)}[mode]
        size = (w if isinstance(w, int) else fallback[0], h if isinstance(h, int) else fallback[1])
        rgb = np.asarray(image.convert("RGB").resize(size), dtype=np.float32) / 255
        if flow:
            rgb = rgb * 2 - 1
        else:
            rgb = (rgb - np.array([.485,.456,.406], np.float32)) / np.array([.229,.224,.225], np.float32)
        tensor = np.ascontiguousarray(rgb.transpose(2, 0, 1)[None])
        if flow and previous is None:
            previous = tensor
            yield Image.new("RGB", image.size)
            continue
        feed = [previous, tensor] if flow else [tensor]
        result = session.run(None, {spec.name: value for spec, value in zip(inputs, feed)})
        previous = tensor
        if mode == "DWPose":
            yield _pose(*result[:2], image.size)
        elif flow:
            import torch
            from torchvision.utils import flow_to_image
            vector = torch.from_numpy(result[-1]).squeeze(0).float()
            yield Image.fromarray(flow_to_image(vector).permute(1, 2, 0).numpy()).resize(image.size)
        else:
            depth = result[0].squeeze()
            if depth.ndim != 2:
                raise ValueError("Expected a single depth channel")
            gray = (depth - depth.min()) * (255 / max(float(np.ptp(depth)), 1e-6))
            yield Image.fromarray(gray.clip(0, 255).astype(np.uint8)).convert("RGB").resize(image.size)


@stream_node
class NeuralControl(StreamNode):
    name, title = "neural_control", "Neural Control Maps"
    description = "Create depth, single-person pose or optical flow maps with a local ONNX model."
    params = (choice("mode", "Mode", ("Depth Anything V2", "DWPose", "RAFT")), text("path", "Model path"))

    def run(self, streams, p, ctx):
        from latentflow.engine.data_pipeline import Item, video_window
        from latentflow.engine.media import media_kind
        from latentflow.engine.video import iter_item, write_video
        import onnxruntime as ort

        path = Path(p["path"]).expanduser()
        if not path.is_absolute() and not path.exists():
            path = ctx.workspace.parent / path
        if path.suffix.lower() != ".onnx" or not path.is_file():
            raise ValueError("Select a local ONNX model")
        session = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
        output = []
        for item in streams["media"]:
            video = media_kind(item.path) == "video"
            if not video and p["mode"] == "RAFT":
                raise ValueError("RAFT requires a video")
            key = repr((item, item.path.stat().st_mtime_ns, p, path.stat().st_mtime_ns))
            folder = ctx.folder(self.name, key)
            if video:
                count, fps = video_window(item)
                target = folder / "control.mp4"
                write_video(target, _maps(session, p["mode"], iter_item(item)), fps)
                output.append(Item(path=target, caption=item.caption, frames=count, fps=fps, muted=True))
            else:
                target = folder / "control.png"
                next(_maps(session, p["mode"], [item.render()[0]])).save(target)
                output.append(Item(path=target, caption=item.caption))
        return both(output), f"{len(output)} maps"
