"""What flows through each port of the image operations."""

from __future__ import annotations

from latentflow.nodes.help.ports.common import CAPTIONS_IN, CAPTIONS_OUT, GUIDE_THROUGH_IN, GUIDE_THROUGH_OUT

PICTURES_IN = "The pictures or clips to edit, from Dataset Loader or another image node."

#: image operation -> what its media output holds; the other ports are the same on all of them
RESULTS: dict[str, str] = {
    "image_background": "The pictures without transparency, on the chosen background colour.",
    "image_chroma_key": "The pictures with the key colour made transparent. Add Replace Transparency after it to put a new colour behind.",
    "image_extract_channel": "One channel of each picture as a grey image, useful as a mask or control map.",
    "image_opacity": "The pictures with the new transparency.",
    "image_brightness_contrast": "The pictures with the new brightness and contrast.",
    "image_hue_saturation": "The pictures with shifted colours and new saturation.",
    "image_levels": "The pictures with new black, white and middle tones.",
    "image_auto_contrast": "The pictures with their tones stretched to use the full range from dark to light.",
    "image_invert": "The pictures as negatives.",
    "image_grayscale": "The pictures without colour. They keep three channels, so any model still accepts them.",
    "image_threshold": "The pictures in pure black and white, useful as masks.",
    "image_color_match": "The pictures with the colours of the reference picture chosen on this node.",
    "image_add_text": "The pictures with the line of text written on them.",
    "image_overlay": "The pictures with the second image blended on top.",
    "image_blur": "The blurred pictures. Pair them with the originals to teach a model to sharpen.",
    "image_sharpen": "The pictures with stronger edges.",
    "image_high_pass": "Only the fine detail of the pictures, on middle grey.",
    "image_add_noise": "The noisy pictures. Pair them with the originals to teach a model to clean noise.",
    "image_compression": "The pictures with JPEG or WebP damage. Pair them with the originals to teach a model to restore.",
    "image_denoise": "The pictures with less grain and noise.",
    "image_edges": "The outlines of each picture. Use Pair Builder to give them to a model as control maps.",
    "image_morphology": "The pictures with their bright areas grown or shrunk, for example wider masks.",
    "image_depth": "A depth map of each picture: near is bright, far is dark. Use Pair Builder to train with it as a control.",
    "image_normal": "A normal map of each picture: colours show which way surfaces face. Use Pair Builder to train with it as a control.",
    "image_lineart": "A line drawing of each picture. Use Pair Builder to train with it as a control.",
    "image_resize": "The pictures at the new size.",
    "image_crop": "The part of each picture that was kept.",
    "image_crop_content": "The pictures without their empty borders.",
    "image_crop_face": "A square crop around the face. Pictures without a face stay whole.",
    "image_pad": "The pictures with the added border.",
    "image_flip": "The mirrored pictures. Avoid it when text or left and right matter.",
    "image_rotate": "The rotated pictures.",
    "image_shift": "The pictures moved inside their frame.",
    "image_pixelate": "The pictures with less detail. Pair them with the originals to teach a model to upscale.",
}

PORTS: dict[str, dict[str, dict[str, str]]] = {
    node_type: {
        "inputs": {"media": PICTURES_IN, "text": CAPTIONS_IN, "guide": GUIDE_THROUGH_IN},
        "outputs": {"media": result, "text": CAPTIONS_OUT, "guide": GUIDE_THROUGH_OUT},
    }
    for node_type, result in RESULTS.items()
}
