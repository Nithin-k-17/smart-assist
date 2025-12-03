import os
import random
import shutil
from ultralytics import YOLO

# ==========================================
# CONFIG
# ==========================================
SOURCE_TRAIN = "data/train"
SOURCE_VALID = "data/valid"
TARGET = "data_200"
IMAGES_PER_SET = 200   # 200 images
MODEL_NAME = "yolov8n.pt"
# ==========================================


# ==========================================
# STEP 1 — CLEAN + CREATE data_200 STRUCTURE
# ==========================================
def reset_folder(path):
    if os.path.exists(path):
        shutil.rmtree(path)
    os.makedirs(os.path.join(path, "train", "images"))
    os.makedirs(os.path.join(path, "train", "labels"))
    os.makedirs(os.path.join(path, "valid", "images"))
    os.makedirs(os.path.join(path, "valid", "labels"))

reset_folder(TARGET)
print("🧹 Cleaned & prepared folder:", TARGET)


# ==========================================
# STEP 2 — PICK 200 RANDOM IMAGES
# ==========================================
def pick_images(src_folder, count):
    images = [f for f in os.listdir(os.path.join(src_folder, "images")) if f.endswith((".jpg", ".png", ".jpeg"))]
    random.shuffle(images)
    return images[:count]


train_images = pick_images(SOURCE_TRAIN, IMAGES_PER_SET)
valid_images = pick_images(SOURCE_VALID, int(IMAGES_PER_SET * 0.2))  # 40 images for validation

print(f"📌 Selected {len(train_images)} train images")
print(f"📌 Selected {len(valid_images)} valid images")


# ==========================================
# STEP 3 — COPY IMAGES + LABELS
# ==========================================
def copy_pair(src_root, dst_root, img_files):
    for img_name in img_files:
        img_src = os.path.join(src_root, "images", img_name)
        lbl_src = os.path.join(src_root, "labels", img_name.replace(".jpg", ".txt").replace(".png", ".txt"))

        img_dst = os.path.join(dst_root, "images", img_name)
        lbl_dst = os.path.join(dst_root, "labels", os.path.basename(lbl_src))

        shutil.copy(img_src, img_dst)
        if os.path.exists(lbl_src):
            shutil.copy(lbl_src, lbl_dst)


copy_pair(SOURCE_TRAIN, os.path.join(TARGET, "train"), train_images)
copy_pair(SOURCE_VALID, os.path.join(TARGET, "valid"), valid_images)

print("✅ Copied selected images + labels!")


# ==========================================
# STEP 4 — CREATE CLEAN data_200/data.yaml
# ==========================================
yaml_path = os.path.join(TARGET, "data.yaml")

yaml_content = f"""
train: {os.path.abspath(os.path.join(TARGET, "train", "images")).replace("\\", "/")}
val: {os.path.abspath(os.path.join(TARGET, "valid", "images")).replace("\\", "/")}

nc: 10
names:
  - Barrier
  - Broken_road
  - Construction
  - Crowd
  - Debris
  - Dog
  - Electric_pole
  - Human
  - Potholes
  - Speedbreaker
"""

with open(yaml_path, "w") as f:
    f.write(yaml_content.strip())

print("📄 Created clean YAML:", yaml_path)


# ==========================================
# STEP 5 — TRAIN THE MODEL
# ==========================================
print("\n🚀 Starting training on 200 images...\n")

model = YOLO(MODEL_NAME)

model.train(
    data=yaml_path,
    epochs=20,
    imgsz=512,
    batch=8,
    workers=0,
    name="train_200"
)

print("\n🎉 Training Completed! Check runs/detect/train_200/")
