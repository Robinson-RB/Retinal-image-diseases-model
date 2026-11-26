import tempfile
import unittest
from pathlib import Path

from PIL import Image

from public_data import collect_non_eye_samples, split_grouped_samples


class PublicDataTests(unittest.TestCase):
    def test_coco_images_are_labeled_as_non_eye(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            coco_dir = Path(temporary_directory) / "val2017"
            coco_dir.mkdir()
            image_path = coco_dir / "table.jpg"
            Image.new("RGB", (20, 20), (120, 120, 120)).save(image_path)

            samples = collect_non_eye_samples(coco_dir)

        self.assertEqual(len(samples), 1)
        self.assertFalse(samples[0].is_eye)
        self.assertEqual(samples[0].labels, ())
        self.assertEqual(samples[0].path, image_path)


if __name__ == "__main__":
    unittest.main()
