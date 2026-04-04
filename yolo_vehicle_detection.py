import cv2
from ultralytics import YOLO

# Load YOLOv8 model (pretrained on COCO dataset)
model = YOLO("yolov8n.pt")  # nano model (fast)

# Vehicle class IDs in COCO
VEHICLE_CLASSES = [2, 3, 5, 7]  
# 2=car, 3=motorbike, 5=bus, 7=truck

cap = cv2.VideoCapture(0)

if not cap.isOpened():
    print("Camera not accessible")
    exit()

while True:
    ret, frame = cap.read()
    if not ret:
        break

    height, width, _ = frame.shape
    mid_x = width // 2

    # Draw lane divider
    cv2.line(frame, (mid_x, 0), (mid_x, height), (255, 0, 0), 2)

    # YOLO inference
    results = model(frame, stream=True)

    ns_count = 0
    ew_count = 0

    for r in results:
        for box in r.boxes:
            cls = int(box.cls[0])
            if cls not in VEHICLE_CLASSES:
                continue

            x1, y1, x2, y2 = map(int, box.xyxy[0])
            cx = (x1 + x2) // 2

            if cx < mid_x:
                ns_count += 1
                color = (0, 255, 0)  # NS lane
            else:
                ew_count += 1
                color = (0, 0, 255)  # EW lane

            cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)

    # Display counts
    cv2.putText(frame, f"NS Vehicles: {ns_count}", (20, 40),
                cv2.FONT_HERSHEY_SIMPLEX, 1, (0,255,0), 2)

    cv2.putText(frame, f"EW Vehicles: {ew_count}", (mid_x + 20, 40),
                cv2.FONT_HERSHEY_SIMPLEX, 1, (0,0,255), 2)

    cv2.putText(frame, f"RL STATE: ({ns_count}, {ew_count})", (20, 80),
                cv2.FONT_HERSHEY_SIMPLEX, 1, (255,255,255), 2)

    cv2.imshow("YOLO Vehicle Detection", frame)

    print("RL STATE -> (NS, EW):", (ns_count, ew_count))

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
