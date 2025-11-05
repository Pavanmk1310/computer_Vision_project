import cv2
import pandas as pd
from ultralytics import YOLO
from collections import defaultdict
import os

# --- Configuration ---
VIDEO_PATH = r"C:\Users\pavan\Downloads\car-detection\Cars Moving On Road Stock Footage - Free Download.mp4"        # or folder with images
OUTPUT_VIDEO = "tracked_output.mp4"
CONF_THRESH = 0.4
TARGET_CLASSES = ['car', 'truck', 'bus', 'motorbike']

# --- Load YOLO model ---
model = YOLO("models/yolov8n.pt")
 # You can use yolov8s.pt or yolov8m.pt for better accuracy

# --- Run tracking ---
results = model.track(source=VIDEO_PATH, show=False, stream=True, tracker="bytetrack.yaml", conf=CONF_THRESH)

# --- Metrics storage ---
object_data = defaultdict(lambda: {"frames": 0, "class": None})

frame_count = 0
video_writer = None

for r in results:
    frame = r.orig_img
    frame_count += 1

    if video_writer is None:
        h, w = frame.shape[:2]
        video_writer = cv2.VideoWriter(
            OUTPUT_VIDEO,
            cv2.VideoWriter_fourcc(*"mp4v"),
            30,
            (w, h)
        )

    boxes = r.boxes.xyxy.cpu().numpy() if r.boxes else []
    cls = r.boxes.cls.cpu().numpy() if r.boxes else []
    ids = r.boxes.id.cpu().numpy() if r.boxes and r.boxes.id is not None else []

    # Draw boxes + collect metrics
    for box, c, i in zip(boxes, cls, ids):
        name = model.names[int(c)]
        if name in TARGET_CLASSES:
            x1, y1, x2, y2 = map(int, box)
            cv2.rectangle(frame, (x1, y1), (x2, y2), (0,255,0), 2)
            cv2.putText(frame, f"{name}-{int(i)}", (x1, y1 - 10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255,255,255), 2)

            # Update metrics
            object_data[int(i)]["frames"] += 1
            object_data[int(i)]["class"] = name

    video_writer.write(frame)

video_writer.release()

# --- Calculate metrics ---
fps = 30  # adjust if your video FPS differs
data = []
for obj_id, info in object_data.items():
    time_visible = info["frames"] / fps
    data.append({
        "Object ID": obj_id,
        "Class": info["class"],
        "Frames Visible": info["frames"],
        "Time Visible (s)": round(time_visible, 2)
    })

df = pd.DataFrame(data)
df.to_csv("metrics.csv", index=False)
print(df)

print(f"\n✅ Metrics saved to metrics.csv")
print(f"🎥 Tracked video saved to {OUTPUT_VIDEO}")
