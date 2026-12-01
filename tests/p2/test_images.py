import pytest
from PIL import Image

from promptcorrect.data.images import ImageResolver


def metadata(ident=1, split="train2017"):
    return {"id": ident, "height": 4, "width": 6,
            "coco_url": f"http://images.cocodataset.org/{split}/{ident:012d}.jpg"}


def test_lvis_resolves_both_coco_splits_and_individual_roots(tmp_path):
    images = [metadata(), metadata(2, "val2017")]
    for image in images:
        split, name = image["coco_url"].split("/")[-2:]
        folder = tmp_path / split
        folder.mkdir(exist_ok=True)
        Image.new("RGB", (6, 4)).save(folder / name)
    for roots in (tmp_path, [tmp_path / "train2017", tmp_path / "val2017"]):
        resolver = ImageResolver(images, roots)
        for ident in (1, 2):
            with resolver.load(ident) as image:
                assert image.size == (6, 4) and image.mode == "RGB"


def test_coco_bare_filename_and_dimensions(tmp_path):
    image = {**metadata(), "file_name": "000000000001.jpg"}
    Image.new("RGB", (5, 4)).save(tmp_path / image["file_name"])
    resolver = ImageResolver([image], tmp_path)
    with pytest.raises(ValueError, match="dimensions"):
        resolver.load(1)
    with pytest.raises(FileNotFoundError):
        ImageResolver([metadata(2)], tmp_path).path(2)


@pytest.mark.parametrize("filename", ["../secret.jpg", "/etc/passwd", "a\\secret.jpg"])
def test_path_escape_rejected(tmp_path, filename):
    with pytest.raises(ValueError, match="Unsafe"):
        ImageResolver([{**metadata(), "file_name": filename}], tmp_path).path(1)


def test_urls_are_only_metadata_and_symlinks_cannot_escape(tmp_path):
    with pytest.raises(ValueError, match="COCO URL"):
        ImageResolver([{**metadata(), "coco_url": "https://example.com/a.jpg"}], tmp_path).path(1)
    root = tmp_path / "root"
    root.mkdir()
    target = tmp_path / "outside.jpg"
    Image.new("RGB", (6, 4)).save(target)
    (root / "000000000001.jpg").symlink_to(target)
    with pytest.raises(ValueError, match="escapes"):
        ImageResolver([metadata()], root).path(1)
