import os
import shutil
import random

SOURCE_TRAIN = "data/train/images"
SOURCE_VAL = "data/valid/images"

TARGET_TRAIN = "data_small/train/images"
TARGET_VAL = "data_small/valid/images"

SOURCE_TRAIN_LABELS = "data/train/labels"
SOURCE_VAL_LABELS = "data/valid/labels"

TARGET_TRAIN_LABELS = "data_small/train/labels"
TARGET_VAL_LABELS = "data_small/valid/labels"

NUM_TRAIN = 300   # how many images to keep
NUM_VAL = 80      # validation images

os.makedirs(TARGET_TRAIN, exist_ok=True)
os.makedirs(TARGET_VAL, exist_ok=True)
os.makedirs(TARGET_TRAIN_LABELS, exist_ok=True)
os.makedirs(TARGET_VAL_LABELS, exist_ok=True)

def copy_subset(src_img_dir, src_lbl_dir, dst_img_dir, dst_lbl_dir, num):
    images = os.listdir(src_img_dir)
    random.shuffle(images)
    selected = images[:num]

    for img in selected:
        src_img = os.path.join(src_img_dir, img)

        label = img.replace(".jpg", ".txt").replace(".jpeg", ".txt").replace(".png", ".txt")
        src_lbl = os.path.join(src_lbl_dir, label)

        # Copy image
        shutil.copy(src_img, dst_img_dir)

        # Copy label if exists
        if os.path.exists(src_lbl):
            shutil.copy(src_lbl, dst_lbl_dir)

copy_subset(SOURCE_TRAIN, SOURCE_TRAIN_LABELS, TARGET_TRAIN, TARGET_TRAIN_LABELS, NUM_TRAIN)
copy_subset(SOURCE_VAL, SOURCE_VAL_LABELS, TARGET_VAL, TARGET_VAL_LABELS, NUM_VAL)

print("✅ Subset dataset created in data_small/")
