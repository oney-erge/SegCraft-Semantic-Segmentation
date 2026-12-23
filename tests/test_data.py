import numpy as np
import pytest
from PIL import Image

from segcraft.data import find_images, pair_files, read_dataset, read_image, read_mask, run_ahead
from segcraft.data.dataset import IGNORE
from segcraft.errors import DataError, InputError

IDS = np.array([[0, 1, 2], [20, 200, 255]], dtype=np.uint8)


def write_pair(root, name, mask, *, mask_name=None, image_size=None):
    height, width = image_size or np.shape(mask)[:2]
    for folder in ("images", "masks"):
        (root / folder / name).parent.mkdir(parents=True, exist_ok=True)
    Image.new("RGB", (width, height)).save(root / "images" / f"{name}.png")
    image = mask if isinstance(mask, Image.Image) else Image.fromarray(np.asarray(mask, dtype=np.uint8))
    image.save(root / "masks" / f"{mask_name or name}.png")


def palette_image():
    image = Image.frombytes("P", (3, 2), IDS.tobytes())
    image.putpalette([(7 * index) % 256 for index in range(768)])
    return image


@pytest.mark.parametrize(
    "image",
    [
        Image.fromarray(IDS),
        palette_image(),  # PASCAL VOC and SegCraft's own masks; version 0.1 read the color's brightness instead of the id
        Image.fromarray(IDS.astype(np.uint16)),
        Image.fromarray(np.stack([IDS] * 3, axis=-1)),
        Image.merge("LA", [Image.fromarray(IDS), Image.new("L", (3, 2), 255)]),
    ],
    ids=["gray", "palette", "16-bit", "gray saved as RGB", "gray with alpha"],
)
def test_masks_give_the_stored_ids(tmp_path, image):
    image.save(tmp_path / "mask.png")
    assert read_mask(tmp_path / "mask.png").tolist() == IDS.tolist()


def test_a_color_picture_is_not_a_mask(tmp_path):
    Image.new("RGB", (4, 4), (255, 0, 0)).save(tmp_path / "mask.png")
    with pytest.raises(DataError, match="color picture"):
        read_mask(tmp_path / "mask.png")


def test_photos_are_turned_the_way_the_camera_was_held(tmp_path):
    exif = Image.Exif()
    exif[0x0112] = 6
    Image.new("RGB", (40, 20)).save(tmp_path / "photo.jpg", exif=exif)
    assert read_image(tmp_path / "photo.jpg").shape == (40, 20, 3)
    root = tmp_path / "set"
    write_pair(root, "a", np.eye(40, 20, dtype=np.uint8))
    Image.open(tmp_path / "photo.jpg").save(root / "images" / "a.jpg", exif=exif)
    (root / "images" / "a.png").unlink()
    assert len(read_dataset(root / "images", root / "masks").pairs) == 1


def test_a_broken_file_is_named(tmp_path):
    (tmp_path / "broken.jpg").write_bytes(b"not an image")
    with pytest.raises(InputError, match="broken.jpg"):
        read_image(tmp_path / "broken.jpg")


def test_files_match_by_their_path_in_the_folder(tmp_path):
    for name in ("day/1", "night/1"):
        write_pair(tmp_path, name, IDS)
    assert [pair.name for pair in pair_files(tmp_path / "images", tmp_path / "masks")] == ["day/1", "night/1"]


def test_a_mask_suffix_is_ignored_when_matching(tmp_path):
    write_pair(tmp_path, "cat", IDS, mask_name="cat_mask")
    assert pair_files(tmp_path / "images", tmp_path / "masks", mask_suffix="_mask")[0].name == "cat"


def test_missing_files_are_counted(tmp_path):
    write_pair(tmp_path, "a", IDS)
    write_pair(tmp_path, "b", IDS, mask_name="c")
    with pytest.raises(DataError, match="1 of 2 images have no mask .first: b.; 1 masks have no image .first: c"):
        pair_files(tmp_path / "images", tmp_path / "masks")


def test_mistakes_that_would_spoil_training_stop_early(tmp_path):
    write_pair(tmp_path / "size", "a", IDS, image_size=(8, 8))
    with pytest.raises(DataError, match="different size"):
        read_dataset(tmp_path / "size" / "images", tmp_path / "size" / "masks")

    write_pair(tmp_path / "ids", "a", [[0, 1], [3, 7]])
    with pytest.raises(DataError, match="contain the ids 3, 7, but there are only 2 classes"):
        read_dataset(tmp_path / "ids" / "images", tmp_path / "ids" / "masks", classes=["background", "cat"])


@pytest.mark.parametrize("tones", [[[0, 255], [0, 0]], [[3, 250], [0, 0]]], ids=["clean", "with JPEG noise"])
@pytest.mark.parametrize("classes", [[], ["background", "polyp"]], ids=["unnamed", "named"])
def test_black_and_white_masks_mark_the_object(tmp_path, tones, classes):
    write_pair(tmp_path, "a", np.kron(tones, np.ones((8, 8))))
    data = read_dataset(tmp_path / "images", tmp_path / "masks", classes=classes)
    assert data.black_and_white and data.classes == (classes or ["background", "object"])
    assert data.pixels == {0: 192, 1: 64}
    assert np.unique(data.read_mask(data.pairs[0])).tolist() == [0, 1]


def test_255_still_means_ignore_when_the_masks_hold_ids(tmp_path):
    write_pair(tmp_path, "a", [[0, 1], [1, 255]])
    data = read_dataset(tmp_path / "images", tmp_path / "masks", classes=["background", "cat"])
    assert not data.black_and_white
    assert data.read_mask(data.pairs[0]).tolist() == [[0, 1], [1, IGNORE]]


def test_another_ignore_value_can_be_chosen(tmp_path):
    write_pair(tmp_path, "a", [[0, 1], [1, 9]])
    data = read_dataset(tmp_path / "images", tmp_path / "masks", classes=["background", "cat"], ignore_index=9)
    assert data.read_mask(data.pairs[0]).tolist() == [[0, 1], [1, IGNORE]]


def test_the_report_warns_about_classes_nobody_labeled(tmp_path):
    write_pair(tmp_path, "a", [[0, 1], [1, 1]])
    data = read_dataset(tmp_path / "images", tmp_path / "masks", classes=["background", "cat", "dog"])
    assert any("No mask contains: dog" in warning for warning in data.warnings)
    assert data.summary()["classes"][1] == {"id": 1, "name": "cat", "percent": 75.0}


def test_the_held_out_part_is_fixed_and_separate(tmp_path):
    for index in range(10):
        write_pair(tmp_path, f"{index}", IDS)
    data = read_dataset(tmp_path / "images", tmp_path / "masks")
    train, held_out = data.split(0.2, seed=1)
    assert (len(train.pairs), len(held_out.pairs)) == (8, 2)
    assert not {pair.name for pair in train.pairs} & {pair.name for pair in held_out.pairs}
    assert data.split(0.2, seed=1)[1].pairs == held_out.pairs
    assert data.split(0, seed=1)[1] is None


def test_folders_without_images_say_what_is_read(tmp_path):
    with pytest.raises(InputError, match="No images found"):
        find_images(tmp_path)
    with pytest.raises(InputError, match="not found"):
        find_images(tmp_path / "nope")


def test_work_ahead_keeps_the_order_and_raises_errors():
    assert list(run_ahead(lambda value: value * 2, range(50), threads=4)) == [value * 2 for value in range(50)]
    with pytest.raises(ZeroDivisionError):
        list(run_ahead(lambda value: 1 / value, [1, 0, 1]))
