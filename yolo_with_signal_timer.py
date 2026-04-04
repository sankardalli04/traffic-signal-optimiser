import cv2
import time
from ultralytics import YOLO

# ================= CONFIG =================
GREEN_TIME = 8
YELLOW_TIME = 3

# ================= YOLO SETUP =================
model = YOLO("yolov8n.pt")
VEHICLE_CLASSES = [2, 3, 5, 7]  # car, motorbike, bus, truck

cap = cv2.VideoCapture(0)
if not cap.isOpened():
    print("Camera not accessible")
    exit()

# ================= METRICS =================
prev_time = time.time()
frame_count = 0
fps = 0

# ================= SIGNAL STATE =================
current_signal = "NS"   # NS or EW
signal_phase = "GREEN"  # GREEN or YELLOW
phase_start_time = time.time()

# ================= MAIN LOOP =================
while True:
    loop_start = time.time()

    ret, frame = cap.read()
    if not ret:
        break

    height, width, _ = frame.shape
    mid_x = width // 2
    cv2.line(frame, (mid_x, 0), (mid_x, height), (255, 0, 0), 2)

    # ---------- YOLO DETECTION ----------
    results = model(frame, stream=True)
    ns_count, ew_count = 0, 0

    for r in results:
        for box in r.boxes:
            cls = int(box.cls[0])
            if cls not in VEHICLE_CLASSES:
                continue

            x1, y1, x2, y2 = map(int, box.xyxy[0])
            cx = (x1 + x2) // 2

            if cx < mid_x:
                ns_count += 1
                color = (0, 255, 0)
            else:
                ew_count += 1
                color = (0, 0, 255)

            cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)

    state = (ns_count, ew_count)

    # ---------- SIGNAL LOGIC WITH TIMER ----------
    elapsed = time.time() - phase_start_time

    if signal_phase == "GREEN":
        remaining = int(GREEN_TIME - elapsed)
        if elapsed >= GREEN_TIME:
            signal_phase = "YELLOW"
            phase_start_time = time.time()

    elif signal_phase == "YELLOW":
        remaining = int(YELLOW_TIME - elapsed)
        if elapsed >= YELLOW_TIME:
            signal_phase = "GREEN"
            phase_start_time = time.time()
            # Switch direction after yellow
            current_signal = "EW" if current_signal == "NS" else "NS"

    # ---------- SIGNAL TEXT ----------
    if current_signal == "NS":
        if signal_phase == "GREEN":
            signal_text = "NS GREEN | EW RED"
        else:
            signal_text = "NS YELLOW | EW RED"
    else:
        if signal_phase == "GREEN":
            signal_text = "EW GREEN | NS RED"
        else:
            signal_text = "EW YELLOW | NS RED"

    # ---------- METRICS ----------
    frame_count += 1
    now = time.time()
    if now - prev_time >= 1:
        fps = frame_count
        frame_count = 0
        prev_time = now

    latency = time.time() - loop_start

    # ---------- DISPLAY ----------
    cv2.putText(frame, f"STATE: {state}", (20, 40),
                cv2.FONT_HERSHEY_SIMPLEX, 1, (255,255,255), 2)

    cv2.putText(frame, f"SIGNAL: {signal_text}", (20, 80),
                cv2.FONT_HERSHEY_SIMPLEX, 1, (0,255,0), 2)

    cv2.putText(frame, f"TIME LEFT: {remaining}s", (20, 120),
                cv2.FONT_HERSHEY_SIMPLEX, 1, (0,255,255), 2)

    cv2.putText(frame, f"FPS: {fps} | Latency: {latency:.3f}s", (20, 160),
                cv2.FONT_HERSHEY_SIMPLEX, 1, (255,255,0), 2)

    cv2.imshow("AI Traffic Signal with Timer", frame)

    print("STATE:", state,
          "| SIGNAL:", signal_text,
          "| TIME:", remaining,
          "| FPS:", fps)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
