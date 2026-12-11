"""Read video off the Tk thread, keeping only the newest frame."""
import queue
import threading
import time
from typing import Union

import cv2


class CameraStream:
    def __init__(self, source: Union[int, str] = 0):
        self.source = source
        self.frames = queue.Queue(maxsize=1)
        self.status = "Đang mở camera…"
        self.running = False
        self._stop = threading.Event()
        self.thread = threading.Thread(target=self._read, daemon=True, name="camera-reader")

    def start(self):
        self.thread.start()

    def _read(self):
        cap = None
        try:
            cap = cv2.VideoCapture(self.source, cv2.CAP_DSHOW) if isinstance(self.source, int) else cv2.VideoCapture(self.source)
            if not cap.isOpened():
                self.status = "Không mở được camera. Kiểm tra kết nối, quyền camera hoặc chỉ số thiết bị."
                return
            cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
            cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
            fps = cap.get(cv2.CAP_PROP_FPS)
            interval = 1.0 / fps if not isinstance(self.source, int) and 0 < fps <= 240 else 0
            self.running = True
            self.status = "Camera đã kết nối"
            while not self._stop.is_set():
                started = time.monotonic()
                ok, frame = cap.read()
                if not ok:
                    self.status = "Đã hết video." if isinstance(self.source, str) else "Mất kết nối camera. Hãy kết nối lại."
                    break
                try:
                    self.frames.get_nowait()
                except queue.Empty:
                    pass
                self.frames.put_nowait((frame, time.monotonic()))
                if interval:
                    self._stop.wait(max(0, interval - (time.monotonic() - started)))
        except Exception as exc:
            self.status = "Lỗi camera: {}".format(exc)
        finally:
            self.running = False
            if cap is not None:
                cap.release()

    def latest(self):
        try:
            return self.frames.get_nowait()
        except queue.Empty:
            return None

    def close(self):
        self._stop.set()
