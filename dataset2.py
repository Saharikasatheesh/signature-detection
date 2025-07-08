import os
import shutil
from glob import glob

# Define paths
dataset1 = r"path\to\your\first\dataset"    # e.g., 'SIGN.V1i.YOLOV12'
dataset2 = r"path\to\your\second\dataset"   # e.g., 'signature-yolo2'
combined = r"path\to\combined_dataset"      # New folder

splits = ['train', 'valid', 'test']
types = ['images', 'labels']

def safe_copy(src_file, dst_folder, prefix=""):
    base = os.path.basename(src_file)
    name, ext = os.path.splitext(base)
    new_name = f"{prefix}_{name}{ext}"
    dst_file = os.path.join(dst_folder, new_name)
    shutil.copy(src_file, dst_file)
    return new_name

# Create combined folder structure
for split in splits:
    for t in types:
        os.makedirs(os.path.join(combined, split, t), exist_ok=True)

# Merge function
def merge_datasets(source, prefix):
    for split in splits:
        for t in types:
            files = glob(os.path.join(source, split, t, '*'))
            for f in files:
                dst_folder = os.path.join(combined, split, t)
                safe_copy(f, dst_folder, prefix=prefix)

# Merge both datasets with prefixes to avoid clashes
merge_datasets(dataset1, prefix="d1")
merge_datasets(dataset2, prefix="d2")

print("🎉 All done! Your combined dataset is ready.")
