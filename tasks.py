import torch
from ultralytics import YOLO
import base64
import json
import cv2
import numpy as np
import redis
from celery import Celery


app = Celery('vayu_drishti_ml', broker='redis://localhost:6379/0')
redis_client = redis.Redis(host='localhost', port=6379, db=0)

print("Loading Vayu-Drishti AI Models in VRAM...")
human_model = YOLO('models/human_detector.pt')
infra_model = YOLO('models/infra_segmenter.pt')
print("Models loaded successfully... Waiting for frames...")


@app.task(name='process_drone_frame')
def process_drone_frame(base64_frame, drone_id):
    """
    Receives a base64 encoded image, runs both YOLO models and publishes coordinates back to Redis
    """

    # 1. Decode the Base64 frame back into an OpenCV image array
    img_data = base64.b64decode(base64_frame)
    np_arr = np.frombuffer(img_data, np.uint8)
    frame = cv2.imdecode(np_arr, cv2.IMREAD_COLOR)

    # 2. Run Inference on BOTH models simultaneously (at 1024 resolution)
    # verbose=False stops YOLO from spamming your terminal for every single frame
    h_results = human_model.predict(frame, imgsz=1024, conf=0.30, verbose=False)
    i_results = infra_model.predict(frame, imgsz=1024, conf=0.40, verbose=False)

    # 3. Structure the JSON Payload
    payload = {
        "drone_id": drone_id,
        "humans" : [],
        "infrastructure": []
    }

    # Extract Human Bounding Boxes (Normalized 0.0 to 1.0)
    for box in h_results.boxes:
        x1, y1, x2, y2 = box.xyxyn[0].tolist()
        payload["humans"].append({
            "box": [x1, y1, x2, y2],
            "conf": float(box.conf[0])
        })

    # Extract Infrastructure Polygons (Normalized 0.0 to 1.0)
    if i_results.masks is not None:
        for i, mask in enumerate(i_results.masks.xyn):
            cls_id = int(i_results.boxes.cls[i])
            payload["infrastructure"].append({
                "class": infra_model.names[cls_id],
                "polygon": mask.tolist()
            })

    channel_name = f"drone_{drone_id}_telemetry"
    redis_client.publish(channel_name, json.dumps(payload))

    return f"Processed frame for Drone {drone_id}. Found {len(payload['humans'])} humans."

