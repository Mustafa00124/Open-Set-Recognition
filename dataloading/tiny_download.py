import os
import zipfile
import urllib.request
from pathlib import Path
import shutil

# Target path
target_dir = Path(r"H:\OpenSetRecognition_By_Siddiqui\data")
zip_path = target_dir / "tiny-imagenet-200.zip"
extract_path = target_dir / "tiny-imagenet-200"

# Download Tiny ImageNet zip
url = "http://cs231n.stanford.edu/tiny-imagenet-200.zip"
if not zip_path.exists():
    print("Downloading Tiny ImageNet...")
    urllib.request.urlretrieve(url, zip_path)
    print("Download complete.")

# Unzip
if not extract_path.exists():
    print("Unzipping...")
    with zipfile.ZipFile(zip_path, 'r') as zip_ref:
        zip_ref.extractall(target_dir)
    print("Unzip complete.")

# Fix validation folder structure
val_dir = extract_path / "val"
images_dir = val_dir / "images"
annotations_file = val_dir / "val_annotations.txt"

print("Fixing val folder structure...")
with open(annotations_file, 'r') as f:
    for line in f:
        parts = line.strip().split('\t')
        img_name, class_name = parts[0], parts[1]
        class_dir = images_dir.parent / class_name / "images"
        class_dir.mkdir(parents=True, exist_ok=True)
        shutil.move(str(images_dir / img_name), str(class_dir / img_name))

# Remove old images/val_annotations
shutil.rmtree(images_dir)
print("Validation folder fixed.")

print(f"Tiny ImageNet is ready at: {extract_path}")
