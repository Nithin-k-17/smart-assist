from flask import Flask, render_template, request
from ultralytics import YOLO
import os
from datetime import datetime
import cv2
import numpy as np
from api_corrector import get_api_label  # your API file

app = Flask(__name__)
app.config["UPLOAD_FOLDER"] = "static"

# ---------------------------
# LOAD MODEL
# ---------------------------
MODEL_PATH = "runs/detect/train_2002/weights/best.pt"
model = YOLO(MODEL_PATH)


# ---------------------------
# SIMPLE DISTANCE ESTIMATION
# ---------------------------
def estimate_distance_simple(pixel_height):
    if pixel_height > 200:
        return "Very Close"
    elif pixel_height > 140:
        return "Close"
    elif pixel_height > 80:
        return "Medium"
    elif pixel_height > 20:
        return "Far"
    else:
        return "Very Far"


# ---------------------------
# HOME PAGE
# ---------------------------
@app.route("/")
def index():
    return render_template("index.html")


# ---------------------------
# IMAGE PREDICTION
# ---------------------------
@app.route("/predict", methods=["POST"])
def predict():
    if "image" not in request.files:
        return "No image uploaded!"

    file = request.files["image"]
    if file.filename == "":
        return "No selected file"

    timestamp = datetime.now().strftime("%Y%m%d%H%M%S")
    input_path = os.path.join("static", f"input_{timestamp}.jpg")
    output_path = os.path.join("static", f"output_{timestamp}.jpg")

    file.save(input_path)

    result = model.predict(input_path)[0]

    if len(result.boxes) > 0:
        box = result.boxes[0]
        cls = int(box.cls.cpu().numpy()[0])
        conf = float(box.conf.cpu().numpy()[0])
        yolo_label = model.names[cls]
        yolo_conf = conf
    else:
        yolo_label = "No detection"
        yolo_conf = 0.0

    # save annotated image
    result.save(output_path)

    # API correction
    api_label, api_conf = get_api_label(input_path)

    return render_template(
        "index.html",
        input_image=input_path,
        output_image=output_path,
        yolo_label=yolo_label,
        yolo_conf=yolo_conf,
        api_label=api_label,
        api_conf=api_conf
    )


# ---------------------------
# VIDEO PREDICTION
# ---------------------------
@app.route("/predict_video", methods=["POST"])
def predict_video():
    if "video" not in request.files:
        return "No video uploaded!"

    file = request.files["video"]
    if file.filename == "":
        return "No selected video"

    timestamp = datetime.now().strftime("%Y%m%d%H%M%S")
    video_path = os.path.join("static", f"video_{timestamp}.mp4")
    output_video_path = os.path.join("static", f"video_out_{timestamp}.mp4")

    file.save(video_path)

    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        return "Could not open video"

    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 640)
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 480)
    fps = cap.get(cv2.CAP_PROP_FPS)
    if fps == 0:
        fps = 20

    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    out = cv2.VideoWriter(output_video_path, fourcc, fps, (width, height))

    last_detected = "No obstacle"
    last_distance = "Unknown"

    frame_id = 0

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        frame_id += 1
        if frame_id % 3 != 0:
            continue  # skip frames faster

        # Resize for much faster YOLO inference
        small = cv2.resize(frame, (320, 320))

        result = model(small)[0]

        # draw and upscale
        annotated_small = result.plot()
        annotated = cv2.resize(annotated_small, (width, height))

        if len(result.boxes) > 0:
            box = result.boxes[0]
            cls_id = int(box.cls.cpu().numpy()[0])
            label = model.names[cls_id]

            y1, x1, y2, x2 = box.xyxy[0]
            pixel_height = (y2 - y1).cpu().numpy()

            last_distance = estimate_distance_simple(pixel_height)
            last_detected = label

        out.write(annotated)

    cap.release()
    out.release()

    return render_template(
        "index.html",
        video_input=video_path,
        video_output=output_video_path,
        video_detected=last_detected,
        video_distance=last_distance
    )


# ---------------------------
# RUN
# ---------------------------
if __name__ == "__main__":
    app.run(debug=True)
