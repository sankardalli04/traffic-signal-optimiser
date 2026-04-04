import cv2
import csv
import time
import os

from vehicle_detection import detect_vehicles
from lane_vehicle_count import count_vehicles_by_lane
from traffic_signal_rl import decide_signal

# ===============================
# CSV Logging Setup (SAFE)
# ===============================
file_path = "traffic_log.csv"
file_exists = os.path.isfile(file_path)

file = open(file_path, "a", newline="")
writer = csv.writer(file)

# Write header only once
if not file_exists:
    writer.writerow(["Time", "Lane1", "Lane2", "Lane3", "Lane4", "GreenSignal"])

# ===============================
# VIDEO INPUT (IMPORTANT 🔥)
# ===============================
cap = cv2.VideoCapture("traffic.mp4")

# Check if video opened
if not cap.isOpened():
    print("❌ Error: Could not open video file")
    exit()

# ===============================
# MAIN LOOP
# ===============================
while True:
    ret, frame = cap.read()

    if not ret:
        print("✅ Video ended")
        break

    # Resize for performance
    frame = cv2.resize(frame, (640, 480))
    frame_width = frame.shape[1]

    # ===============================
    # VEHICLE DETECTION
    # ===============================
    detections, emergency_detected = detect_vehicles(frame)

    # ===============================
    # LANE COUNTING
    # ===============================
    lane_counts = count_vehicles_by_lane(detections, frame_width)
    lane1, lane2, lane3, lane4 = lane_counts

    # ===============================
    # SIGNAL DECISION
    # ===============================
    green_lane = decide_signal(lane_counts, emergency_detected)

    # ===============================
    # SIGNAL TIMING (SMART)
    # ===============================
    max_count = max(lane_counts)

    if max_count == 0:
        duration = 5
    else:
        duration = max_count * 2

    # ===============================
    # LOGGING
    # ===============================
    current_time = time.strftime("%H:%M:%S")

    writer.writerow([
        current_time,
        int(lane1),
        int(lane2),
        int(lane3),
        int(lane4),
        int(green_lane)
    ])

    # ===============================
    # DISPLAY TEXT
    # ===============================
    cv2.putText(frame, f"Lane1: {lane1}", (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0,255,0), 2)

    cv2.putText(frame, f"Lane2: {lane2}", (10, 60),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0,255,0), 2)

    cv2.putText(frame, f"Lane3: {lane3}", (10, 90),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0,255,0), 2)

    cv2.putText(frame, f"Lane4: {lane4}", (10, 120),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0,255,0), 2)

    cv2.putText(frame, f"Green Lane: {green_lane}", (10, 160),
                cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0,0,255), 2)

    cv2.putText(frame, f"Duration: {duration}s", (10, 200),
                cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255,255,0), 2)

    # Emergency alert
    if emergency_detected:
        cv2.putText(frame, "🚑 EMERGENCY!", (200, 50),
                    cv2.FONT_HERSHEY_SIMPLEX, 1, (0,0,255), 3)

    # ===============================
    # SHOW FRAME
    # ===============================
    cv2.imshow("Traffic AI System (Video Mode)", frame)

    # Control speed (IMPORTANT)
    if cv2.waitKey(30) & 0xFF == ord('q'):
        break

# ===============================
# CLEANUP
# ===============================
cap.release()
cv2.destroyAllWindows()
file.close()