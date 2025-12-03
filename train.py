from ultralytics import YOLO

# Load pretrained YOLO model
model = YOLO("yolov8s.pt")

# Train the model
model.train(
    data="data/data.yaml",
    epochs=20,
    imgsz=640,
    batch=8,
    workers=4
)

print("✅ Training Completed! Model saved in runs/detect/train/weights/")
