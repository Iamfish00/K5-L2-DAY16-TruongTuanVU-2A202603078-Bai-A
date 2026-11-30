"""Download 500 COCO 2017 validation images with a fixed seed."""
from pathlib import Path
import fiftyone as fo
import fiftyone.zoo as foz


def main():
    root = Path(__file__).resolve().parents[1] / "data" / "fiftyone"
    root.mkdir(parents=True, exist_ok=True)
    fo.config.dataset_zoo_dir = str(root)
    dataset = foz.load_zoo_dataset(
        "coco-2017",
        split="validation",
        label_types=["detections"],
        max_samples=500,
        shuffle=True,
        seed=16,
        include_id=True,
        include_license="url",
        dataset_name="day16-coco-500",
    )
    print("So anh trong dataset:", len(dataset))
    print("Thu muc du lieu:", root)
    print("Anh dau tien:", dataset.first().filepath)


if __name__ == "__main__":
    main()
