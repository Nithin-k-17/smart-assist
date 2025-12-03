from ultralytics import YOLO

# Load small model
model = YOLO("yolov8n.pt")   # SUPER-FAST version

model.train(
    data="data_small.yaml",
    epochs=10,        # fast
    imgsz=512,        # smaller = faster
    batch=16,         # efficient for CPU
    device="cpu",     # you have no GPU
    workers=0,        # windows fix
)

print("🎉 Fast training completed!")
