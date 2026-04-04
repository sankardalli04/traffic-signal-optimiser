from ultralytics import YOLO
import cv2

model = YOLO("yolov8n.pt")

def detect_vehicles(frame):
    results = model(frame)

    detections = []
    emergency_detected = False

    for r in results:
        for box in r.boxes:
            cls = int(box.cls[0])
            label = model.names[cls]

            x1, y1, x2, y2 = map(int, box.xyxy[0])

            detections.append((label, x1, y1, x2, y2))

            # Emergency detection (basic)
            if label in ["truck"]:  # simulate ambulance/fire truck
                emergency_detected = True

    return detections, emergency_detected