from fastapi import FastAPI, UploadFile, File
from fastapi.responses import JSONResponse
import shutil, uuid, os, cv2, numpy as np
from collections import deque
import pickle, json, tensorflow as tf
from ultralytics import YOLO
from deep_sort_realtime.deepsort_tracker import DeepSort
from app.pipeline_realtime import RealtimeDetector, THRESHOLD, SEQ_LEN

app = FastAPI(title="Stampede Detection API")

UPLOAD_DIR = "uploads"
os.makedirs(UPLOAD_DIR, exist_ok=True)


@app.get("/")
def root():
    return {"status": "running", "model": "YOLOv8 + DeepSORT + LSTM"}


@app.post("/predict")
async def predict(
    file: UploadFile = File(...),
    n_cols: int = 5,
    n_rows: int = 4,
    skip:   int = 2
):
    # Save uploaded video
    uid        = str(uuid.uuid4())[:8]
    video_path = f"{UPLOAD_DIR}/{uid}_{file.filename}"

    with open(video_path, "wb") as f:
        shutil.copyfileobj(file.file, f)

    # Run realtime detector
    cap      = cv2.VideoCapture(video_path)
    detector = RealtimeDetector(n_cols=n_cols, n_rows=n_rows)

    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    fps          = cap.get(cv2.CAP_PROP_FPS) or 25

    timeline     = []
    alert_frames = []
    frame_idx    = 0
    MAX_W        = 960

    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break

        frame_idx += 1
        if frame_idx % skip != 0:
            continue

        fh, fw = frame.shape[:2]
        if fw > MAX_W:
            frame = cv2.resize(frame, (MAX_W, int(fh * MAX_W / fw)))

        _, zone_risks, alerts = detector.process_frame(frame)

        max_risk = max(zone_risks.values()) if zone_risks else 0.0

        entry = {
            "frame"     : frame_idx,
            "max_risk"  : round(max_risk, 4),
            "zone_risks": {str(k): round(v, 4) for k, v in zone_risks.items()},
            "alerts"    : alerts,
            "alert"     : len(alerts) > 0
        }
        timeline.append(entry)

        if alerts:
            alert_frames.append({
                "frame"      : frame_idx,
                "alert_zones": alerts,
                "max_risk"   : round(max_risk, 4)
            })

    cap.release()
    os.remove(video_path)

    scored = [r for r in timeline if r["max_risk"] > 0]

    return JSONResponse({
        "status"        : "success",
        "total_frames"  : total_frames,
        "processed"     : len(timeline),
        "fps"           : fps,
        "alert_count"   : len(alert_frames),
        "max_risk"      : max((r["max_risk"] for r in scored), default=0),
        "avg_risk"      : round(sum(r["max_risk"] for r in scored) / len(scored), 4) if scored else 0,
        "threshold"     : THRESHOLD,
        "alert_frames"  : alert_frames,
        "timeline"      : timeline
    })


@app.get("/streams")
def list_streams():
    """Return available live CCTV streams."""
    from app.live_streams import LIVE_STREAMS
    return JSONResponse({
        "streams": [
            {"id": i, "name": s["name"], "location": s["location"]}
            for i, s in enumerate(LIVE_STREAMS)
        ]
    })


@app.get("/health")
def health():
    return {"status": "healthy", "threshold": THRESHOLD, "seq_len": SEQ_LEN}