# debug_infer.py
from ultralytics import YOLO
from PIL import Image, ImageDraw, ImageFont
import os

MODEL = "runs/detect/train2/weights/best.pt"  # change to your best.pt path
IMG = "static/input.jpg"                      # change to the image you want to test
OUT = "static/debug_out.jpg"
CONF_THRESH = 0.2   # lower => show more boxes, raise to 0.5 to show only confident boxes
IOU = 0.45

# load model
model = YOLO(MODEL)

# run inference (returns a Results object list)
results = model.predict(source=IMG, conf=CONF_THRESH, iou=IOU, imgsz=640, device='cpu')  # device='0' for GPU if available

r = results[0]  # first (only) image
classes = r.names  # dict id->name
boxes = r.boxes    # ultralytics Boxes object

print("Model classes mapping:", classes)
print(f"Found {len(boxes)} boxes (conf>={CONF_THRESH})")

# Print each detected box: class, conf, xyxy
for i,box in enumerate(boxes):
    conf = float(box.conf.cpu().numpy())
    cls = int(box.cls.cpu().numpy())
    xyxy = box.xyxy[0].cpu().numpy().tolist()  # [x1,y1,x2,y2]
    print(f"{i}: class={cls} ({classes[cls]}), conf={conf:.3f}, xyxy={xyxy}")

# Annotate and save
img = Image.open(IMG).convert("RGB")
draw = ImageDraw.Draw(img)
try:
    font = ImageFont.load_default()
except:
    font = None

for box in boxes:
    conf = float(box.conf.cpu().numpy())
    cls = int(box.cls.cpu().numpy())
    x1,y1,x2,y2 = [int(v) for v in box.xyxy[0].cpu().numpy().tolist()]
    label = f"{classes[cls]} {conf:.2f}"
    draw.rectangle([x1,y1,x2,y2], outline="red", width=2)
    draw.text((x1, max(0,y1-12)), label, fill="red", font=font)

img.save(OUT)
print("Annotated image saved to", OUT)
