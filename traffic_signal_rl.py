def decide_signal(lane_counts, emergency_detected):
    lane1, lane2, lane3, lane4 = lane_counts

    if emergency_detected:
        print("🚑 Emergency detected! Prioritizing Lane 1")
        return 1

    lanes = {
        1: lane1,
        2: lane2,
        3: lane3,
        4: lane4
    }

    green_lane = max(lanes, key=lanes.get)

    return green_lane