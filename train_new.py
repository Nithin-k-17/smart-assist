from ultralytics import YOLO

# ---------------------------------------
# CONFIG
# ---------------------------------------
DATA_YAML = "data_small/data.yaml"   # path to your reduced 300-image dataset
EPOCHS = 12                          # enough for good accuracy on CPU
IMG_SIZE = 240                       # best speed/accuracy balance
BATCH = 8                            # optimized for CPU
WORKERS = 0                          # fix CPU freeze issues
OUTPUT_DIR = "runs/detect/new_train" # custom save path
# ---------------------------------------

print("🔵 Loading YOLOv8-nano model...")
model = YOLO("yolov8n.pt")  # fastest for CPU

print("🚀 Starting training...")
results = model.train(
    data=DATA_YAML,
    epochs=EPOCHS,
    imgsz=IMG_SIZE,
    batch=BATCH,
    workers=WORKERS,
    device="cpu",
    project="runs/detect",
    name="new_train",      # avoids overwriting old train1/train2
    exist_ok=True          # always allow overwrite inside this folder
)

print("\n🎉 Training complete!")
print("📁 Best weights saved at: runs/detect/new_train/weights/best.pt")
