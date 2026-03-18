import cv2
import random
from app.live_streams import LIVE_STREAMS


def get_random_stream():
    return random.choice(LIVE_STREAMS)


def get_stream_by_index(idx: int):
    return LIVE_STREAMS[idx % len(LIVE_STREAMS)]


def open_stream(stream_info: dict):
    """
    Opens cv2.VideoCapture for MJPEG or webcam stream.
    Returns (cap, url) or (None, None) on failure.
    """
    url = stream_info["url"]
    try:
        if stream_info["type"] == "webcam":
            cap = cv2.VideoCapture(url)   # url is 0 for default webcam
            cap.set(cv2.CAP_PROP_FRAME_WIDTH,  1280)
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
        else:
            cap = cv2.VideoCapture(url)
            cap.set(cv2.CAP_PROP_OPEN_TIMEOUT_MSEC, 8000)
            cap.set(cv2.CAP_PROP_READ_TIMEOUT_MSEC, 8000)
            cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)

        ret, frame = cap.read()
        if ret and frame is not None:
            return cap, url
        cap.release()
        return None, None
    except Exception as e:
        print(f"Stream error: {e}")
        return None, None