"""The optional provider must not make the core depend on transformers."""

import subprocess
import sys

import pytest


def test_backend_import_does_not_load_transformers():
    result = subprocess.run([sys.executable, "-c", "import sys; import latentflow.vlm.transformers_backend; "
                             "assert 'transformers' not in sys.modules"], capture_output=True, text=True)
    assert result.returncode == 0, result.stderr


def test_text_model_rejects_images_before_processing():
    from latentflow.vlm.transformers_backend import TransformersModel

    model = TransformersModel.__new__(TransformersModel)
    model.vision = False
    with pytest.raises(RuntimeError, match="does not accept images"):
        model.generate([object()], "describe")


def test_inference_precision_is_not_silently_ignored():
    from latentflow.vlm.sessions import TransformersSession

    with pytest.raises(RuntimeError, match="bf16"):
        TransformersSession({"model_precision": "int8"})
