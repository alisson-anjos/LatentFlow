"""Image operation nodes. Every one of them works on the stream of pictures before training."""

_GUIDES = "Also change the guide / control pictures of edit pairs (off: only the target pictures change)."
_RESAMPLE = {
    "lanczos": "Sharpest; the usual choice for photographs.",
    "bicubic": "Smooth and sharp.",
    "bilinear": "Soft.",
    "nearest": "Copies pixels: hard edges, for pixel art and masks.",
    "box": "Averages pixels: clean shrinking.",
}
_COLOUR = "Colour as #rrggbb."

HELP = {
    "image_auto_contrast": {"params": {"cutoff": "Share of the darkest and brightest pixels ignored when stretching.",
                                       "equalize": "Flattens the histogram instead of only stretching it (stronger).",
                                       "apply_to_guides": _GUIDES}},
    "image_brightness_contrast": {"params": {"brightness": "1 keeps it; above brightens, below darkens.",
                                             "contrast": "1 keeps it; above adds contrast.",
                                             "jitter": "Random variation of both per picture (augmentation).",
                                             "apply_to_guides": _GUIDES}},
    "image_color_match": {"params": {"reference": "Picture whose colours the others take.",
                                     "strength": "0 keeps the original, 1 matches fully.", "apply_to_guides": _GUIDES}},
    "image_grayscale": {"params": {"amount": "1: fully grey; lower keeps some colour.", "apply_to_guides": _GUIDES}},
    "image_hue_saturation": {"params": {"hue": "Rotation around the colour wheel.", "saturation": "1 keeps it; 0 is grey.",
                                        "apply_to_guides": _GUIDES}},
    "image_invert": {"params": {"apply_to_guides": _GUIDES}},
    "image_levels": {"params": {"black": "Input level that becomes black (0 to 1).", "white": "Input level that becomes white.",
                                "gamma": "Above 1 brightens the midtones, below darkens them.", "apply_to_guides": _GUIDES}},
    "image_threshold": {
        "params": {"level": "Cut level for the fixed method (0 to 1).", "radius": "Neighbourhood size for the adaptive method.",
                   "offset": "Adaptive method: how much darker than its neighbourhood a pixel must be.",
                   "inverted": "Swap black and white.", "apply_to_guides": _GUIDES},
        "options": {"method": {"fixed": "One level for the whole picture.",
                               "otsu": "Chooses the level that best separates two tones.",
                               "adaptive": "A level per neighbourhood: copes with uneven light."}},
    },
    "image_background": {"params": {"colour": _COLOUR},
                         "options": {"mode": {"over_colour": "Puts transparent pictures over the colour.",
                                              "drop_alpha": "Removes transparency, keeping the colours underneath."}}},
    "image_chroma_key": {"params": {"colour": "Colour to make transparent.", "tolerance": "How far from it still counts.",
                                    "softness": "Width of the semi-transparent edge."}},
    "image_extract_channel": {"params": {"inverted": "Swap black and white.", "apply_to_guides": _GUIDES},
                              "options": {"channel": {"alpha": "Transparency.", "red": "Red.", "green": "Green.",
                                                      "blue": "Blue.", "luminance": "Perceived brightness."}}},
    "image_opacity": {"params": {"opacity": "1 keeps it; 0 fully transparent."}},
    "image_add_text": {
        "params": {"text": "Text to write.", "size": "Font size in pixels.", "colour": _COLOUR,
                   "strip_colour": "Background of the strip.", "apply_to_guides": _GUIDES},
        "options": {"place": {"bottom_strip": "On a strip added below (the picture is not covered).",
                              "top_left": "Over the top left corner.", "bottom_left": "Over the bottom left corner.",
                              "center": "Over the centre."}},
    },
    "image_overlay": {
        "params": {"path": "Picture laid over every picture (transparency is respected).", "opacity": "Strength of the overlay.",
                   "scale": "Overlay width as a fraction of the picture's.", "tile": "Repeat it over the whole picture.",
                   "apply_to_guides": _GUIDES},
        "options": {
            "blend": {"normal": "Covers.", "multiply": "Darkens (white has no effect).", "screen": "Lightens (black has no effect).",
                      "add": "Adds brightness.", "subtract": "Removes brightness.", "difference": "Absolute difference.",
                      "darken": "Keeps the darker pixel.", "lighten": "Keeps the lighter pixel."},
            "anchor": {"center": "Centre.", "top_left": "Top left.", "top_right": "Top right.",
                       "bottom_left": "Bottom left.", "bottom_right": "Bottom right."},
        },
    },
    "images_combine": {
        "params": {"opacity": "Weight of the second picture in the blend modes.", "gap": "Space between pictures side by side.",
                   "colour": _COLOUR},
        "options": {"mode": {"side_by_side": "A beside B.", "stacked": "A above B.", "blend": "A and B mixed by Opacity.",
                             "difference": "Where they differ.", "multiply": "A times B (darkens).",
                             "screen": "Inverse multiply (lightens)."}},
    },
    "image_crop": {
        "params": {"aspect": "Width:height to crop to, for example 1:1 or 16:9.", "width": "Exact width (size mode).",
                   "height": "Exact height (size mode).", "margin": "Fraction removed from every side (margins mode)."},
        "options": {
            "mode": {"aspect": "Largest crop with that aspect.", "size": "An exact size.", "margins": "Trim every side."},
            "anchor": {a: f"Keep the {a.replace('_', ' ')} part." for a in
                       ("center", "top", "bottom", "left", "right", "top_left", "top_right", "bottom_left", "bottom_right")} | {"random": "A random place, the same for a clip and its guides."},
        },
    },
    "image_crop_content": {"params": {"tolerance": "How different from the border colour counts as content.",
                                      "padding": "Margin kept around the content."}},
    "image_crop_face": {"params": {"context": "Crop size as a multiple of the face size.",
                                   "shift_up": "Moves the crop up to include hair.",
                                   "threshold": "Detector confidence needed."}},
    "image_flip": {"params": {"probability": "1: always; 0.5: half the pictures at random (augmentation)."},
                   "options": {"direction": {"horizontal": "Mirror left-right (avoid with text or asymmetric subjects).",
                                             "vertical": "Upside down.", "both": "Both."}}},
    "image_pad": {
        "params": {"pixels": "Border width (border mode).", "colour": _COLOUR},
        "options": {"mode": {"border": "The same border on every side.", "square": "Pads the short side to a square."},
                    "fill": {"colour": "A flat colour.", "edge": "Repeats the edge pixels.", "reflect": "Mirrors the picture."}},
    },
    "image_pixelate": {"params": {"factor": "How much smaller the picture becomes before enlarging.", "apply_to_guides": _GUIDES},
                       "options": {"down": _RESAMPLE, "up": _RESAMPLE}},
    "image_resize": {
        "params": {"side": "Target length of the chosen side.", "width": "Exact width.", "height": "Exact height.",
                   "megapixels": "Target area (1 = about 1024x1024).", "scale": "Multiplier of both sides.",
                   "multiple": "Rounds both sides to a multiple (models need 16 or 32).",
                   "only_shrink": "Leave pictures that are already smaller.", "pad_colour": _COLOUR},
        "options": {
            "mode": {"longest_side": "The longest side becomes Side.", "shortest_side": "The shortest side becomes Side.",
                     "exact": "Exactly Width x Height (see Fit).", "megapixels": "Keeps the aspect at the chosen area.",
                     "scale": "Multiplies both sides."},
            "fit": {"crop": "Fill and cut the excess.", "pad": "Fit inside and pad.", "stretch": "Distort to fit."},
            "resample": _RESAMPLE,
        },
    },
    "image_rotate": {"params": {"angle": "Fixed rotation.", "jitter": "Random extra rotation up to this (augmentation).",
                                "expand": "Grow the canvas so nothing is cut.", "colour": _COLOUR}},
    "image_shift": {"params": {"x": "Horizontal shift as a fraction of the width.", "y": "Vertical shift as a fraction of the height.",
                               "wrap": "What leaves one side enters at the other.", "colour": _COLOUR}},
    "image_add_noise": {
        "params": {"amount": "Strength of the noise.", "monochrome": "The same noise in every channel (grain).",
                   "apply_to_guides": _GUIDES},
        "options": {"kind": {"gaussian": "Soft, film-like.", "uniform": "Even spread.",
                             "salt_and_pepper": "Isolated black and white pixels."}},
    },
    "image_blur": {
        "params": {"radius": "Blur size.", "jitter": "Random extra radius (augmentation).",
                   "range": "Surface blur: how different a neighbour may be and still be blurred.", "apply_to_guides": _GUIDES},
        "options": {"kind": {"gaussian": "Natural, smooth.", "box": "Even average.", "median": "Removes specks, keeps edges.",
                             "lens": "Disc shaped, like defocus.", "surface": "Smooths flat areas, keeps edges."}},
    },
    "image_compression": {
        "params": {"quality": "Lower is more artefacts.", "jitter": "Random quality variation.", "apply_to_guides": _GUIDES},
        "options": {"format": {"jpeg": "Blocky JPEG artefacts.", "webp": "WebP artefacts (smoother)."}},
    },
    "image_denoise": {"params": {"radius": "Smoothing size.", "strength": "Blend with the original (1: full).",
                                 "apply_to_guides": _GUIDES}},
    "image_edges": {
        "params": {"sigma": "Smoothing before detection (higher: fewer, cleaner edges).",
                   "low": "Canny: weak edge threshold.", "high": "Canny: strong edge threshold.", "apply_to_guides": _GUIDES},
        "options": {"method": {"canny": "Thin, clean lines (ControlNet style).", "sobel": "Edge strength as grey levels."}},
    },
    "image_high_pass": {"params": {"radius": "Larger keeps coarser detail.", "gain": "Amplifies the detail.",
                                   "apply_to_guides": _GUIDES}},
    "image_morphology": {
        "params": {"radius": "Size of the effect.", "apply_to_guides": _GUIDES},
        "options": {"operation": {"dilate": "Grows bright areas.", "erode": "Shrinks bright areas.",
                                  "open": "Removes small bright specks.", "close": "Fills small dark holes."}},
    },
    "image_sharpen": {
        "params": {"amount": "Strength.", "radius": "Size of the detail sharpened.", "apply_to_guides": _GUIDES},
        "options": {"kind": {"unsharp_mask": "Classic sharpening.", "high_boost": "Stronger, adds back high frequencies."}},
    },
}

#: what each list setting decides (its choices are explained in HELP)
LIST_SETTINGS = {
    "image_background": {
        "mode": "What happens to transparency."
    },
    "image_extract_channel": {
        "channel": "Channel shown."
    },
    "image_threshold": {
        "method": "How the cut level is chosen."
    },
    "image_add_text": {
        "place": "Where the text goes."
    },
    "image_overlay": {
        "blend": "How the overlay mixes with the picture.",
        "anchor": "Where the overlay sits."
    },
    "image_blur": {
        "kind": "Blur shape."
    },
    "image_sharpen": {
        "kind": "Sharpening method."
    },
    "image_add_noise": {
        "kind": "Noise type."
    },
    "image_compression": {
        "format": "Codec whose artefacts are added."
    },
    "image_edges": {
        "method": "Edge detector."
    },
    "image_morphology": {
        "operation": "What is done to bright areas."
    },
    "image_resize": {
        "mode": "Which size is set.",
        "fit": "What happens when the aspect differs (exact mode).",
        "resample": "Resampling filter."
    },
    "image_crop": {
        "mode": "What decides the crop.",
        "anchor": "Which part is kept."
    },
    "image_pad": {
        "mode": "Border or square padding.",
        "fill": "What fills the new area."
    },
    "image_flip": {
        "direction": "Mirror direction."
    },
    "image_pixelate": {
        "down": "Filter used to shrink.",
        "up": "Filter used to enlarge."
    },
    "images_combine": {
        "mode": "How the two pictures are combined."
    }
}
