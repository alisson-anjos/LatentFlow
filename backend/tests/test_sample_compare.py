from PIL import Image

from latentflow.training.sample_compare import side_by_side


def test_side_by_side_keeps_both_pictures_whole() -> None:
    base, trained = Image.new("RGB", (64, 48), (255, 0, 0)), Image.new("RGB", (64, 48), (0, 0, 255))
    out = side_by_side(base, trained, 100)
    assert out.width == 128 and out.height > 48
    assert out.getpixel((10, out.height - 5)) == (255, 0, 0) and out.getpixel((100, out.height - 5)) == (0, 0, 255)
