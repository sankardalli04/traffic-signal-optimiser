def count_vehicles_by_lane(detections, frame_width):
    lane1 = 0
    lane2 = 0
    lane3 = 0
    lane4 = 0

    for det in detections:
        label, x1, y1, x2, y2 = det
        center_x = (x1 + x2) // 2

        if center_x < frame_width * 0.25:
            lane1 += 1
        elif center_x < frame_width * 0.5:
            lane2 += 1
        elif center_x < frame_width * 0.75:
            lane3 += 1
        else:
            lane4 += 1

    return lane1, lane2, lane3, lane4