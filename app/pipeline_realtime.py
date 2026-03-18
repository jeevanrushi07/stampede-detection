import cv2
import numpy as np
import pickle
import json
import tensorflow as tf
from ultralytics import YOLO
from deep_sort_realtime.deepsort_tracker import DeepSort
from collections import deque
import os

BASE_DIR   = os.path.dirname(os.path.abspath(__file__))
MODEL_DIR  = os.path.join(BASE_DIR, "models")

lstm_model = tf.keras.models.load_model(os.path.join(MODEL_DIR, "lstm_best.h5"))
with open(os.path.join(MODEL_DIR, "scaler.pkl"), "rb") as f:
    scaler = pickle.load(f)
with open(os.path.join(MODEL_DIR, "model_config.json")) as f:
    config = json.load(f)

THRESHOLD = config["threshold"]
SEQ_LEN   = config["seq_len"]
FEATURES  = config["features"]

yolo    = YOLO("yolov8n.pt")
tracker = DeepSort(max_age=30, n_init=2, max_cosine_distance=0.4)


def get_zone(cx, cy, frame_w, frame_h, n_cols, n_rows):
    col = max(0, min(int(cx / frame_w * n_cols), n_cols - 1))
    row = max(0, min(int(cy / frame_h * n_rows), n_rows - 1))
    return row * n_cols + col


def zone_rect(zone_id, w, h, n_cols, n_rows):
    row = zone_id // n_cols
    col = zone_id % n_cols
    x1  = col * (w // n_cols)
    y1  = row * (h // n_rows)
    x2  = x1 + (w // n_cols)
    y2  = y1 + (h // n_rows)
    return x1, y1, x2, y2


class RealtimeDetector:
    def __init__(self, n_cols=5, n_rows=4):
        self.N_COLS         = n_cols
        self.N_ROWS         = n_rows
        self.n_zones        = n_cols * n_rows
        self.zone_buffers   = {i: deque(maxlen=SEQ_LEN) for i in range(self.n_zones)}
        self.zone_risk      = {i: 0.0 for i in range(self.n_zones)}
        self.alert_counters = {i: 0 for i in range(self.n_zones)}
        self.prev_centroids = {}
        self.frame_count    = 0
        self.ALERT_FRAMES   = 5

    def reset_buffers(self):
        self.zone_buffers   = {i: deque(maxlen=SEQ_LEN) for i in range(self.n_zones)}
        self.zone_risk      = {i: 0.0 for i in range(self.n_zones)}
        self.alert_counters = {i: 0 for i in range(self.n_zones)}
        self.prev_centroids = {}
        self.frame_count    = 0

    def process_frame(self, frame):
        self.frame_count += 1
        h, w = frame.shape[:2]

        results    = yolo(frame, classes=[0], verbose=False)[0]

        # Collect ALL yolo detections for dot drawing (not just confirmed tracks)
        yolo_dots  = []
        detections = []

        for box in results.boxes:
            x1, y1, x2, y2 = map(int, box.xyxy[0])
            x1 = max(0, min(x1, w - 1))
            y1 = max(0, min(y1, h - 1))
            x2 = max(0, min(x2, w - 1))
            y2 = max(0, min(y2, h - 1))
            conf = float(box.conf[0])
            if conf > 0.30 and x2 > x1 and y2 > y1:
                cx_dot = (x1 + x2) // 2
                cy_dot = (y1 + y2) // 2
                yolo_dots.append((cx_dot, cy_dot, x1, y1, x2, y2))
                detections.append(([x1, y1, x2-x1, y2-y1], conf, 'person'))

        tracks = tracker.update_tracks(detections, frame=frame)

        zone_data = {
            i: {
                "centroids" : [],
                "velocities": [],
                "vectors"   : [],
                "boxes"     : [],
                "yolo_dots" : []
            }
            for i in range(self.n_zones)
        }

        # Assign ALL yolo detections to zones for dot drawing
        for (cx, cy, x1, y1, x2, y2) in yolo_dots:
            zone = get_zone(cx, cy, w, h, self.N_COLS, self.N_ROWS)
            zone_data[zone]["yolo_dots"].append((cx, cy, x1, y1, x2, y2))

        # Confirmed tracks for velocity / feature extraction
        new_centroids = {}
        for track in tracks:
            if not track.is_confirmed():
                continue
            tid        = track.track_id
            l, t, r, b = track.to_ltrb()
            l = max(0, min(int(l), w - 1))
            t = max(0, min(int(t), h - 1))
            r = max(0, min(int(r), w - 1))
            b = max(0, min(int(b), h - 1))

            if r <= l or b <= t:
                continue

            cx = (l + r) // 2
            cy = (t + b) // 2
            zone = get_zone(cx, cy, w, h, self.N_COLS, self.N_ROWS)
            zone_data[zone]["centroids"].append((cx, cy))
            zone_data[zone]["boxes"].append((l, t, r, b, tid))
            new_centroids[tid] = (cx, cy)

            if tid in self.prev_centroids:
                dx  = cx - self.prev_centroids[tid][0]
                dy  = cy - self.prev_centroids[tid][1]
                spd = np.sqrt(dx**2 + dy**2)
                zone_data[zone]["velocities"].append(spd)
                zone_data[zone]["vectors"].append((dx, dy))

        self.prev_centroids = new_centroids

        zone_area = (w / self.N_COLS) * (h / self.N_ROWS)
        alerts    = []

        for zone_id in range(self.n_zones):
            zd    = zone_data[zone_id]
            # Use yolo dot count for density (catches unconfirmed tracks too)
            count = len(zd["yolo_dots"])
            vels  = zd["velocities"]
            feats = [
                count,
                round(count / (zone_area / 10000), 4),
                round(np.mean(vels), 4) if vels else 0.0,
                round(np.max(vels),  4) if vels else 0.0,
                round(np.std(vels),  4) if vels else 0.0,
            ]
            self.zone_buffers[zone_id].append(feats)

            if len(self.zone_buffers[zone_id]) == SEQ_LEN:
                window        = np.array(self.zone_buffers[zone_id])
                window_scaled = scaler.transform(window).reshape(1, SEQ_LEN, len(FEATURES))
                risk          = float(lstm_model.predict(window_scaled, verbose=0)[0][0])
                self.zone_risk[zone_id] = risk
                if risk > THRESHOLD:
                    self.alert_counters[zone_id] += 1
                else:
                    self.alert_counters[zone_id] = 0
                if self.alert_counters[zone_id] >= self.ALERT_FRAMES:
                    alerts.append(zone_id)

        annotated = self._draw(frame.copy(), w, h, zone_data, alerts)
        return annotated, self.zone_risk.copy(), alerts

    def _draw(self, frame, w, h, zone_data, alert_zones):
        overlay = frame.copy()

        # Zone overlays
        for zone_id in range(self.n_zones):
            x1, y1, x2, y2 = zone_rect(zone_id, w, h, self.N_COLS, self.N_ROWS)
            risk            = self.zone_risk[zone_id]

            if zone_id in alert_zones:
                color = (0, 0, 180)
                alpha = 0.18
            elif risk > THRESHOLD * 0.7:
                color = (0, 100, 255)
                alpha = 0.10
            else:
                color = (0, 160, 0)
                alpha = 0.05

            cv2.rectangle(overlay, (x1, y1), (x2, y2), color, -1)
            frame   = cv2.addWeighted(overlay, alpha, frame, 1 - alpha, 0)
            overlay = frame.copy()

            border = (0, 0, 160) if zone_id in alert_zones else (80, 80, 80)
            cv2.rectangle(frame, (x1, y1), (x2, y2), border, 1)

            col_idx = zone_id % self.N_COLS
            row_idx = zone_id // self.N_COLS
            rel_x   = int(col_idx / self.N_COLS * 100)
            rel_y   = int(row_idx / self.N_ROWS * 100)

            cv2.putText(frame, f"Z{zone_id} ({rel_x}%,{rel_y}%)",
                        (x1+4, y1+13),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.32,
                        (200, 200, 200), 1, cv2.LINE_AA)
            cv2.putText(frame, f"{risk:.2f}",
                        (x1+4, y1+25),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.35,
                        (0, 0, 220) if zone_id in alert_zones else (140, 140, 140),
                        1, cv2.LINE_AA)

        # Draw ALL yolo detections as dots + boxes (covers top row too)
        for zone_id in range(self.n_zones):
            is_alert  = zone_id in alert_zones
            box_color = (0, 0, 220) if is_alert else (0, 200, 0)
            dot_color = (0, 0, 255) if is_alert else (0, 255, 0)

            for (cx, cy, x1, y1, x2, y2) in zone_data[zone_id]["yolo_dots"]:
                # Bounding box
                cv2.rectangle(frame, (x1, y1), (x2, y2), box_color, 1)
                # Dot at center
                cv2.circle(frame, (cx, cy), 5, dot_color, -1)
                cv2.circle(frame, (cx, cy), 5, (255, 255, 255), 1)

            # Track ID labels from confirmed tracks
            for (l, t, r, b, tid) in zone_data[zone_id]["boxes"]:
                cv2.putText(frame, f"{tid}",
                            (l, max(t - 4, 10)),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.3,
                            box_color, 1, cv2.LINE_AA)

        # Compression + relief arrows
        for zone_id in alert_zones:
            x1, y1, x2, y2 = zone_rect(zone_id, w, h, self.N_COLS, self.N_ROWS)
            zx, zy          = (x1+x2)//2, (y1+y2)//2
            vectors         = zone_data[zone_id]["vectors"]

            if vectors:
                mean_dx = np.mean([v[0] for v in vectors])
                mean_dy = np.mean([v[1] for v in vectors])
                mag     = np.sqrt(mean_dx**2 + mean_dy**2) + 1e-6
                scale   = min((x2-x1), (y2-y1)) * 0.38

                ex = int(zx + (mean_dx / mag) * scale)
                ey = int(zy + (mean_dy / mag) * scale)
                cv2.arrowedLine(frame, (zx, zy), (ex, ey),
                                (0, 0, 255), 2, tipLength=0.4)

                rx = int(zx - (mean_dx / mag) * scale)
                ry = int(zy - (mean_dy / mag) * scale)
                cv2.arrowedLine(frame, (zx, zy), (rx, ry),
                                (0, 200, 255), 2, tipLength=0.4)

                cv2.putText(frame, "COMPRESS",
                            (x1+3, y2-14),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.32,
                            (0, 0, 255), 1, cv2.LINE_AA)
                cv2.putText(frame, "RELIEF",
                            (x1+3, y2-4),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.32,
                            (0, 200, 255), 1, cv2.LINE_AA)

        # Alert banner
        if alert_zones:
            cv2.rectangle(frame, (0, 0), (w, 34), (0, 0, 140), -1)
            cv2.putText(frame,
                        f"STAMPEDE RISK - Zones: {alert_zones}",
                        (8, 22),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.65,
                        (255, 255, 255), 2, cv2.LINE_AA)

        return frame