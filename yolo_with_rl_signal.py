import cv2
import time
import random
from ultralytics import YOLO

# ================= RL TRAINING (OFFLINE) =================
states = [(i, j) for i in range(11) for j in range(11)]
actions = [0, 1]  # 0 = NS GREEN, 1 = EW GREEN

Q = {}
for s in states:
    Q[s] = [0, 0]

alpha = 0.1
gamma = 0.9

def get_reward(state):
    return -(state[0] + state[1])

def get_next_state(state, action):
    ns, ew = state
    if action == 0:
        ns = max(0, ns - 1)
        ew = min(10, ew + 1)
    else:
        ew = max(0, ew - 1)
        ns = min(10, ns + 1)
    return (ns, ew)

# Train RL agent (simulation)
for _ in range(300):
    state = (random.randint(0, 10), random.randint(0, 10))
    for _ in range(10):
        action = random.choice(actions)
        next_state = get_next_state(state, action)
        reward = get_reward(next_state)
        Q[state][action] += alpha * (
            reward + gamma * max(Q[next_state]) - Q[state][action]
        )
        state = next_state

print("✅ RL Agent Trained")

# ================= YOLO SETUP =================
model = YOLO("yolov8n.pt")
VEHICLE_CLASSES = [2, 3, 5, 7]  # car, motorbike, bus, truck

cap = cv2.VideoCapture(0)

if not cap.isOpened():
    print("❌ Camera not accessible")
    exit()

# ================= METRICS =================
prev_time = time.time()
frame_count = 0
fps = 0

# ================= MAIN LOOP =================
while True:
    start_time = time.time()

    ret, frame = cap.read()
    if not ret:
        break

    height, width, _ = frame.shape
    mid_x = width // 2

    # Draw lane divider
    cv2.line(frame, (mid_x, 0), (mid_x, height), (255, 0, 0), 2)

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

    # ================= STATE =================
    state = (min(ns_count, 10), min(ew_count, 10))

    # ================= SIGNAL DECISION (FIXED) =================
    ns, ew = state

    if ns == 0 and ew == 0:
        signal = "NS GREEN | EW RED"        # default when no traffic
    elif ns > ew:
        signal = "NS GREEN | EW RED"
    elif ew > ns:
        signal = "EW GREEN | NS RED"
    else:
        signal = "NS GREEN | EW RED"        # tie-breaker

    # ================= METRICS =================
    frame_count += 1
    current_time = time.time()

    if current_time - prev_time >= 1:
        fps = frame_count
        frame_count = 0
        prev_time = current_time

    latency = time.time() - start_time

    # ================= DISPLAY =================
    cv2.putText(frame, f"FPS: {fps}", (20, 40),
                cv2.FONT_HERSHEY_SIMPLEX, 1, (0,255,255), 2)

    cv2.putText(frame, f"Latency: {latency:.3f}s", (20, 80),
                cv2.FONT_HERSHEY_SIMPLEX, 1, (0,255,255), 2)

    cv2.putText(frame, f"STATE: {state}", (20, 120),
                cv2.FONT_HERSHEY_SIMPLEX, 1, (255,255,255), 2)

    cv2.putText(frame, f"SIGNAL: {signal}", (20, 160),
                cv2.FONT_HERSHEY_SIMPLEX, 1, (0,255,0), 2)

    cv2.imshow("AI Traffic Signal (STEP 2 - FIXED)", frame)

    print("STATE:", state,
          "| SIGNAL:", signal,
          "| FPS:", fps,
          "| Latency:", round(latency, 3))

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
