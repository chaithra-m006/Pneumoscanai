from pathlib import Path
import shutil

images = Path("dataset/images/val")
labels = Path("dataset/labels/val")

affected = Path("demo_images/affected")
normal = Path("demo_images/normal")

affected.mkdir(parents=True, exist_ok=True)
normal.mkdir(parents=True, exist_ok=True)

MAX_AFFECTED = 100
MAX_NORMAL = 100

affected_count = 0
normal_count = 0

for image in images.glob("*.jpg"):

    label_file = labels / f"{image.stem}.txt"

    if label_file.exists() and label_file.read_text().strip():

        if affected_count < MAX_AFFECTED:
            shutil.copy2(
                image,
                affected / image.name
            )
            affected_count += 1

    else:

        if normal_count < MAX_NORMAL:
            shutil.copy2(
                image,
                normal / image.name
            )
            normal_count += 1

    if (
        affected_count >= MAX_AFFECTED
        and normal_count >= MAX_NORMAL
    ):
        break

print()
print("Demo images prepared!")
print("Affected images:", affected_count)
print("Normal images:", normal_count)