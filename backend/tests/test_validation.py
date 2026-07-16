import pytest

from validation import ImageInput, ValidationError, validate_request


def img(**kw):
    base = dict(filename="a.png", content_type="image/png", size=1024, view=None)
    base.update(kw)
    return ImageInput(**base)


class TestSingleImage:
    def test_valid_single_image(self):
        req = validate_request([img()], "fast")
        assert req.quality == "fast"
        assert req.multiview is False

    def test_rejects_bad_quality(self):
        with pytest.raises(ValidationError) as e:
            validate_request([img()], "ultra")
        assert e.value.code == "bad_quality"

    def test_rejects_zero_images(self):
        with pytest.raises(ValidationError) as e:
            validate_request([], "fast")
        assert e.value.code == "bad_image_count"

    def test_rejects_unsupported_type(self):
        with pytest.raises(ValidationError) as e:
            validate_request([img(content_type="application/pdf")], "fast")
        assert e.value.code == "bad_type"

    def test_rejects_oversized_file(self):
        with pytest.raises(ValidationError) as e:
            validate_request([img(size=11 * 1024 * 1024)], "fast")
        assert e.value.code == "too_large"

    def test_rejects_empty_file(self):
        with pytest.raises(ValidationError) as e:
            validate_request([img(size=0)], "fast")
        assert e.value.code == "empty_file"


class TestMultiView:
    def test_valid_multiview(self):
        req = validate_request([img(view="front"), img(view="back")], "high")
        assert req.multiview is True

    def test_requires_view_tags(self):
        with pytest.raises(ValidationError) as e:
            validate_request([img(), img()], "fast")
        assert e.value.code == "bad_view"

    def test_rejects_duplicate_views(self):
        with pytest.raises(ValidationError) as e:
            validate_request([img(view="front"), img(view="front")], "fast")
        assert e.value.code == "duplicate_view"

    def test_requires_front_view(self):
        with pytest.raises(ValidationError) as e:
            validate_request([img(view="left"), img(view="back")], "fast")
        assert e.value.code == "missing_front"

    def test_rejects_five_images(self):
        views = ["front", "back", "left", "right"]
        images = [img(view=v) for v in views] + [img(view="front")]
        with pytest.raises(ValidationError) as e:
            validate_request(images, "fast")
        assert e.value.code == "bad_image_count"
