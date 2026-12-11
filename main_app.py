"""Desktop air-writing calculator. Run with Python 3.9: python main_app.py."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import time
import tkinter as tk
from tkinter import filedialog, messagebox, ttk

import cv2
import numpy as np
from PIL import Image, ImageTk

from core.camera import CameraStream
from core.char_segmenter import segment_characters
from core.marker_tracker import MarkerTracker, StrokeRecorder
from core.math_recognizer import ExpressionPredictor, safe_eval_math

ROOT = Path(__file__).resolve().parent
BG, SURFACE, INK, MUTED = "#edf1f4", "#ffffff", "#192c3a", "#526674"
BLUE, GREEN, RED = "#165bce", "#16733d", "#c3343d"


class AirWritingApp:
    def __init__(self, root, source=0, model_path=None, auto_start=False):
        self.root, self.source = root, source
        self.model_path = Path(model_path) if model_path else ROOT / "models" / "air_math_cnn.pth"
        self.root.title("AirWrite • Viết trong không gian & giải toán")
        self.root.geometry("1280x900")
        self.root.minsize(1100, 820)
        self.root.configure(bg=BG)
        self.tracker, self.recorder = MarkerTracker(), StrokeRecorder()
        self.traced = np.full((480, 640), 255, dtype=np.uint8)
        self.camera_frame = None
        self.stream = None
        self.predictor = None
        self.executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="cnn")
        self.future = None
        self.revision = 0
        self.submitted_revision = 0
        self.submitted_expression = ""
        self.last_boxes = []
        self.held = set()
        self.paused = tk.BooleanVar(value=False)
        self.mask_preview = tk.BooleanVar(value=False)
        self.model_status = tk.StringVar(value="Đang kiểm tra mô hình…")
        self.camera_status = tk.StringVar(value="Camera đang tắt")
        self.pen_status = tk.StringVar(value="Sẵn sàng viết")
        self.result_text = tk.StringVar(value="= …")
        self.expression = tk.StringVar()
        self.notice = tk.StringVar(value="Bật camera và đưa đầu bút xanh vào vùng hình. Bạn cũng có thể vẽ bằng chuột trên bảng trắng.")
        self.processing = tk.StringVar(value="")
        self.mouse_previous = None
        self.mouse_active = False
        self._closed = False
        self._last_frame_time = None
        self._fps = 0.0
        self._build_ui()
        for key in ("space", "p", "P"):
            self.root.bind("<KeyPress-{}>".format(key), self._key_down)
            self.root.bind("<KeyRelease-{}>".format(key), self._key_up)
        self.root.bind("<Return>", self._enter)
        self.root.bind("<KeyPress-c>", self._clear_key)
        self.root.bind("<Control-z>", lambda e: self.undo())
        self.root.bind("<FocusOut>", self._focus_out)
        self.root.protocol("WM_DELETE_WINDOW", self.close)
        self._canvas_photo = self._camera_photo = None
        self._undo_history = []
        self._mouse_start = None
        self.load_model()
        if auto_start:
            self.toggle_camera()
        self.root.after(20, self.update_loop)

    def _label(self, parent, text=None, var=None, size=11, weight="normal", color=INK, bg=SURFACE, **kwargs):
        return tk.Label(parent, text=text, textvariable=var, bg=bg, fg=color,
                        font=("Segoe UI", size, weight), **kwargs)

    def _button(self, parent, text, command, bg=BLUE, fg="white", **kwargs):
        return tk.Button(parent, text=text, command=command, bg=bg, fg=fg,
                         activebackground=bg, activeforeground=fg, relief="flat", bd=0,
                         font=("Segoe UI", 11, "bold"), padx=16, pady=10,
                         cursor="hand2", **kwargs)

    def _build_ui(self):
        style = ttk.Style()
        style.theme_use("clam")
        style.configure("TScale", background=SURFACE, troughcolor="#d9e1e8")
        header = tk.Frame(self.root, bg=BG)
        header.pack(fill="x", padx=24, pady=(18, 16))
        self._label(header, "AirWrite", size=26, weight="bold", color=BLUE, bg=BG).pack(side="left")
        self._label(header, "Viết trong không gian. Tính ngay trên màn hình.", bg=BG).pack(side="left", padx=20)
        self.camera_button = self._button(header, "Bật camera", self.toggle_camera)
        self.camera_button.pack(side="right")

        workspace = tk.Frame(self.root, bg=BG)
        workspace.pack(fill="both", expand=True, padx=24)
        workspace.columnconfigure(0, weight=1, uniform="workspace")
        workspace.columnconfigure(1, weight=1, uniform="workspace")
        workspace.rowconfigure(0, weight=1)
        left = tk.Frame(workspace, bg=SURFACE)
        left.grid(row=0, column=0, sticky="nsew", padx=(0, 8))
        right = tk.Frame(workspace, bg=SURFACE)
        right.grid(row=0, column=1, sticky="nsew", padx=(8, 0))
        left.rowconfigure(1, weight=1)
        left.columnconfigure(0, weight=1)
        right.rowconfigure(1, weight=1)
        right.columnconfigure(0, weight=1)

        title = tk.Frame(left, bg=SURFACE)
        title.grid(row=0, column=0, sticky="ew", padx=18, pady=(14, 8))
        self._label(title, "Nét viết của bạn", size=14, weight="bold").pack(side="left")
        self._label(title, "Traced input", color=MUTED).pack(side="right")
        self.canvas_label = tk.Label(left, bg="#edf1f4", width=1, height=1, cursor="pencil", highlightthickness=1, highlightbackground="#e0e7ed")
        self.canvas_label.grid(row=1, column=0, sticky="nsew", padx=18)
        self.canvas_label.bind("<ButtonPress-1>", self._mouse_down)
        self.canvas_label.bind("<B1-Motion>", self._mouse_move)
        self.canvas_label.bind("<ButtonRelease-1>", self._mouse_up)
        controls = tk.Frame(left, bg=SURFACE)
        controls.grid(row=2, column=0, sticky="ew", padx=18, pady=12)
        self.recognize_button = self._button(controls, "Nhận diện & tính  ↵", self.run_recognition, bg=GREEN)
        self.recognize_button.pack(side="left")
        self._button(controls, "Xóa  C", self.clear_canvas, bg=RED).pack(side="right")
        self._button(controls, "Hoàn tác", self.undo, bg="#e8eef3", fg=INK).pack(side="right", padx=8)

        results = tk.Frame(left, bg=SURFACE)
        results.grid(row=3, column=0, sticky="ew", padx=18, pady=(0, 16))
        result_title = tk.Frame(results, bg=SURFACE)
        result_title.pack(fill="x")
        self._label(result_title, "Kết quả nhận diện", size=14, weight="bold").pack(side="left")
        self._label(result_title, var=self.processing, color=MUTED).pack(side="right")
        self.prediction_vars, self.prediction_buttons = [], []
        for index in range(3):
            var = tk.StringVar(value="Chưa có dự đoán" if index == 0 else "…")
            button = tk.Button(results, textvariable=var, anchor="w", relief="flat", bd=0,
                               bg=SURFACE, fg=INK if index == 0 else MUTED, font=("Segoe UI", 11),
                               command=lambda i=index: self.select_prediction(i), cursor="hand2", pady=3)
            button.pack(fill="x")
            self.prediction_vars.append(var)
            self.prediction_buttons.append(button)
        self.predictions = []
        self._label(results, "Điểm mô hình là tích điểm từng ký tự, chưa hiệu chuẩn.", size=10, color=MUTED).pack(anchor="w", pady=(2, 7))
        expression_row = tk.Frame(results, bg=SURFACE)
        expression_row.pack(fill="x")
        self.expression_entry = tk.Entry(expression_row, textvariable=self.expression, font=("Segoe UI", 14),
                                         relief="solid", bd=1, bg="#f5f8fa", fg=INK, insertbackground=INK)
        self.expression_entry.pack(side="left", fill="x", expand=True, ipady=6)
        self._button(expression_row, "Tính", self.calculate, bg="#dfeafa", fg=BLUE).pack(side="right", padx=(8, 0))
        self.expression_entry.bind("<Return>", lambda e: (self.calculate(), "break")[1])
        self._label(results, var=self.result_text, size=26, weight="bold", color=BLUE, anchor="w").pack(fill="x", pady=(5, 0))

        cam_title = tk.Frame(right, bg=SURFACE)
        cam_title.grid(row=0, column=0, sticky="ew", padx=18, pady=(14, 8))
        self._label(cam_title, "Camera trực tiếp", size=14, weight="bold").pack(side="left")
        self._label(cam_title, var=self.pen_status, color=MUTED).pack(side="right")
        self.camera_label = tk.Label(right, bg="#142735", width=1, height=1)
        self.camera_label.grid(row=1, column=0, sticky="nsew", padx=18)
        settings = tk.Frame(right, bg=SURFACE)
        settings.grid(row=2, column=0, sticky="ew", padx=18, pady=(12, 16))
        status_row = tk.Frame(settings, bg=SURFACE)
        status_row.pack(fill="x", pady=(0, 5))
        self._label(status_row, var=self.camera_status, color=MUTED, anchor="w", wraplength=420).pack(side="left")
        self.pause_control = tk.Checkbutton(settings, text="Nhấc bút / tạm dừng vẽ", variable=self.paused,
                                            command=self._sync_pause, bg=SURFACE, fg=INK, activebackground=SURFACE,
                                            font=("Segoe UI", 11), anchor="w")
        self.pause_control.pack(fill="x")
        self._label(settings, "Giữ Space hoặc P khi di chuyển sang nét mới.\nChe bút hơn 0,35 giây cũng sẽ ngắt nét.",
                    color=MUTED, justify="left", anchor="w").pack(fill="x", pady=(4, 12))
        self._label(settings, "Hiệu chỉnh bút xanh", size=14, weight="bold", anchor="w").pack(fill="x")
        self.hsv_values = []
        grid = tk.Frame(settings, bg=SURFACE)
        grid.pack(fill="x", pady=(5, 0))
        grid.columnconfigure(1, weight=1)
        grid.columnconfigure(3, weight=1)
        self._label(grid, "Ngưỡng thấp", color=MUTED, anchor="w").grid(row=0, column=1, sticky="w")
        self._label(grid, "Ngưỡng cao", color=MUTED, anchor="w").grid(row=0, column=3, sticky="w")
        for row, (name, default_lo, default_hi, maximum) in enumerate((
                ("Hue", 95, 130, 179), ("Saturation", 120, 255, 255), ("Value", 70, 255, 255))):
            lo, hi = tk.IntVar(value=default_lo), tk.IntVar(value=default_hi)
            self.hsv_values.append((lo, hi))
            self._label(grid, name, color=MUTED, width=10, anchor="w").grid(row=row + 1, column=0)
            for col, var in ((1, lo), (3, hi)):
                ttk.Scale(grid, from_=0, to=maximum, variable=var,
                          command=lambda value: self._hsv_changed()).grid(row=row + 1, column=col, sticky="ew", padx=4, pady=5)
                self._label(grid, var=var, color=MUTED, width=3).grid(row=row + 1, column=col + 1)
        bottom = tk.Frame(settings, bg=SURFACE)
        bottom.pack(fill="x", pady=(6, 0))
        tk.Checkbutton(bottom, text="Xem mặt nạ màu", variable=self.mask_preview, bg=SURFACE,
                       activebackground=SURFACE, font=("Segoe UI", 10)).pack(side="left")
        tk.Button(bottom, text="Mặc định HSV", command=self.reset_hsv, bg=SURFACE, fg=BLUE,
                  font=("Segoe UI", 10), relief="flat", cursor="hand2").pack(side="right")

        footer = tk.Frame(self.root, bg=BG)
        footer.pack(fill="x", padx=24, pady=(10, 14))
        self._label(footer, var=self.notice, color=INK, bg=BG, anchor="w", justify="left", wraplength=1150).pack(fill="x")
        footer_row = tk.Frame(footer, bg=BG)
        footer_row.pack(fill="x", pady=(8, 0))
        self._label(footer_row, var=self.model_status, size=10, color=MUTED, bg=BG).pack(side="left")
        tk.Button(footer_row, text="Nạp lại mô hình", command=self.load_model, bg=BG, fg=BLUE,
                  relief="flat", font=("Segoe UI", 10), cursor="hand2").pack(side="right")
        tk.Button(footer_row, text="Lưu nét viết PNG", command=self.save_canvas, bg=BG, fg=BLUE,
                  relief="flat", font=("Segoe UI", 10), cursor="hand2").pack(side="right", padx=12)

    def _in_entry(self):
        return self.root.focus_get() is self.expression_entry

    def _key_down(self, event):
        if self._in_entry():
            return
        self.held.add(event.keysym.lower())
        self._sync_pause()
        return "break"

    def _key_up(self, event):
        self.held.discard(event.keysym.lower())
        self._sync_pause()
        if not self._in_entry():
            return "break"

    def _focus_out(self, event):
        # FocusOut also fires for child widgets; only a loss of app focus clears holds.
        self.root.after_idle(self._clear_holds_if_unfocused)

    def _clear_holds_if_unfocused(self):
        if not self._closed and self.root.focus_displayof() is None:
            self.held.clear()
            self._sync_pause()

    def _sync_pause(self):
        self.recorder.set_paused(self.paused.get() or bool(self.held) or self.mouse_active)
        self.tracker.reset()

    def _enter(self, event):
        if not self._in_entry():
            self.run_recognition()
            return "break"

    def _clear_key(self, event):
        if not self._in_entry():
            self.clear_canvas()
            return "break"

    def _hsv_changed(self):
        lower = [v[0].get() for v in self.hsv_values]
        upper = [v[1].get() for v in self.hsv_values]
        if any(a > b for a, b in zip(lower, upper)):
            self.notice.set("Ngưỡng HSV thấp phải nhỏ hơn hoặc bằng ngưỡng cao.")
            return
        self.tracker.set_hsv(lower, upper)
        self.recorder.end_stroke()

    def reset_hsv(self):
        for (lo, hi), values in zip(self.hsv_values, ((95, 130), (120, 255), (70, 255))):
            lo.set(values[0])
            hi.set(values[1])
        self._hsv_changed()

    def load_model(self):
        if self.future and not self.future.done():
            return
        self.model_status.set("Đang nạp mô hình CNN…")
        self.recognize_button.configure(state="disabled")
        self.future_kind = "load"
        self.future = self.executor.submit(ExpressionPredictor, self.model_path)

    def toggle_camera(self):
        if self.stream is not None:
            self.stream.close()
            self.stream = None
            self.camera_button.configure(text="Bật camera", bg=BLUE, fg="white")
            self.camera_status.set("Camera đang tắt")
            self.recorder.end_stroke()
            self.tracker.reset()
            self.camera_frame = None
            return
        self.stream = CameraStream(self.source)
        self.stream.start()
        self._last_frame_time = None
        self.camera_status.set("Đang kết nối…")
        self.camera_button.configure(text="Tắt camera", bg="#dfeafa", fg=BLUE)
        self.notice.set("Viết từng ký tự từ trái sang phải. Nhấc bút khi đổi nét; nhấn Enter để nhận diện.")

    def _draw_line(self, line):
        if line:
            a, b = line
            cv2.line(self.traced, a, b, 20, 7, cv2.LINE_AA)
            if a == b:
                cv2.circle(self.traced, a, 4, 20, -1, cv2.LINE_AA)
            self.revision += 1
            if self.predictions:
                self.notice.set("Nét viết đã thay đổi. Nhấn Enter để cập nhật kết quả nhận diện.")
            self.last_boxes = []

    def clear_canvas(self):
        self.mouse_active = False
        self.mouse_previous = None
        self._sync_pause()
        self.traced[:] = 255
        self.recorder.clear()
        self.tracker.reset()
        self._undo_history.clear()
        self.revision += 1
        self.last_boxes = []
        self.predictions = []
        for i, var in enumerate(self.prediction_vars):
            var.set("Chưa có dự đoán" if i == 0 else "…")
        self.expression.set("")
        self.result_text.set("= …")
        self.processing.set("")
        self.notice.set("Đã xóa bảng. Sẵn sàng cho phép tính mới.")

    def undo(self):
        if self._undo_history:
            self.traced = self._undo_history.pop()
            self.recorder.end_stroke()
            self.tracker.reset()
        self.revision += 1
        self.last_boxes = []

    def _remember_stroke(self):
        self._undo_history.append(self.traced.copy())
        self._undo_history = self._undo_history[-20:]

    def run_recognition(self):
        if self.future and not self.future.done():
            return
        if not segment_characters(self.traced):
            self.notice.set("Bảng đang trống. Hãy viết một biểu thức trước khi nhận diện.")
            return
        if self.predictor is None:
            self.notice.set("Chưa có mô hình đã huấn luyện. Xem hướng dẫn huấn luyện trong README; bạn vẫn có thể nhập phép tính bên dưới.")
            return
        self.submitted_revision = self.revision
        self.submitted_expression = self.expression.get()
        self.future_kind = "recognize"
        self.future = self.executor.submit(self.predictor.predict_and_solve, self.traced.copy())
        self.recognize_button.configure(state="disabled")
        self.notice.set("Đang nhận diện nét viết…")

    def select_prediction(self, index):
        if index < len(self.predictions):
            self.expression.set(self.predictions[index].expression)
            self.calculate()

    def calculate(self):
        result = safe_eval_math(self.expression.get())
        errors = {"Empty": "Hãy nhập biểu thức", "Error: Div by 0": "Không thể chia cho 0", "Invalid Expression": "Biểu thức không hợp lệ"}
        self.result_text.set(errors.get(result, "= " + result))
        self.notice.set("Bạn có thể sửa biểu thức nhận diện rồi nhấn Tính. Hỗ trợ +, −, ×, ÷.")

    def save_canvas(self):
        path = filedialog.asksaveasfilename(parent=self.root, title="Lưu nét viết", defaultextension=".png", filetypes=[("PNG", "*.png")])
        if path:
            try:
                Image.fromarray(self.traced).save(path)
                self.notice.set("Đã lưu nét viết: {}".format(path))
            except OSError as exc:
                messagebox.showerror("Không lưu được ảnh", str(exc), parent=self.root)

    def _mouse_point(self, event):
        width, height = self.canvas_label.winfo_width(), self.canvas_label.winfo_height()
        scale = min(width / 640, height / 480)
        ox, oy = (width - 640 * scale) / 2, (height - 480 * scale) / 2
        x, y = (event.x - ox) / scale, (event.y - oy) / scale
        if 0 <= x < 640 and 0 <= y < 480:
            return int(x), int(y)
        return None

    def _mouse_down(self, event):
        self.canvas_label.focus_set()
        self.mouse_active = True
        self._sync_pause()
        self._remember_stroke()
        self.mouse_previous = self._mouse_point(event)
        if self.mouse_previous:
            self._draw_line((self.mouse_previous, self.mouse_previous))

    def _mouse_move(self, event):
        if not self.mouse_active:
            return
        point = self._mouse_point(event)
        if point:
            self._draw_line((self.mouse_previous or point, point))
        self.mouse_previous = point

    def _mouse_up(self, event):
        self.mouse_active = False
        self.mouse_previous = None
        self._sync_pause()

    @staticmethod
    def _fit_frame(frame):
        h, w = frame.shape[:2]
        scale = min(640 / w, 480 / h)
        resized = cv2.resize(frame, (max(1, round(w * scale)), max(1, round(h * scale))))
        output = np.zeros((480, 640, 3), np.uint8)
        hh, ww = resized.shape[:2]
        x, y = (640 - ww) // 2, (480 - hh) // 2
        output[y:y + hh, x:x + ww] = resized
        return output

    def _display(self, label, array, is_gray=False):
        image = Image.fromarray(array if is_gray else cv2.cvtColor(array, cv2.COLOR_BGR2RGB))
        image.thumbnail((max(2, label.winfo_width() - 2), max(2, label.winfo_height() - 2)), Image.Resampling.LANCZOS)
        photo = ImageTk.PhotoImage(image)
        label.configure(image=photo)
        label.image = photo

    def update_loop(self):
        if self._closed:
            return
        if self.future and self.future.done():
            future, self.future = self.future, None
            try:
                response = future.result()
                if self.future_kind == "load":
                    self.predictor = response
                    self.model_status.set("CNN 14 lớp đã sẵn sàng • Xử lý trên CPU")
                elif self.revision == self.submitted_revision:
                    self.predictions = response.predictions
                    for i, var in enumerate(self.prediction_vars):
                        var.set("{}     Điểm {:.1%}".format(response.predictions[i].expression, response.predictions[i].confidence)
                                if i < len(response.predictions) else "…")
                    self.last_boxes = response.boxes
                    self.processing.set("{:.1f} ms".format(response.inference_ms))
                    if response.predictions and self.expression.get() == self.submitted_expression:
                        self.select_prediction(0)
                    elif response.predictions:
                        self.notice.set("Đã cập nhật dự đoán. Chọn một dòng để thay biểu thức bạn đang chỉnh sửa.")
                else:
                    self.notice.set("Nét viết đã thay đổi trong lúc nhận diện. Nhấn Enter để tính lại.")
            except Exception as exc:
                if self.future_kind == "load":
                    self.predictor = None
                    self.model_status.set("Chưa có mô hình CNN hợp lệ • Xem README để huấn luyện")
                self.notice.set(str(exc))
            finally:
                self.recognize_button.configure(state="normal")

        if self.stream:
            packet = self.stream.latest()
            if packet:
                started = time.perf_counter()
                frame, timestamp = packet
                frame = self._fit_frame(cv2.flip(frame, 1))
                point = self.tracker.track(frame)
                previous_count = len(self.recorder.strokes)
                line = self.recorder.update(point, timestamp)
                if len(self.recorder.strokes) > previous_count:
                    self._remember_stroke()
                self._draw_line(line)
                if self._last_frame_time:
                    fps = 1 / max(0.001, timestamp - self._last_frame_time)
                    self._fps = 0.2 * fps + 0.8 * (self._fps or fps)
                self._last_frame_time = timestamp
                if self.mask_preview.get() and self.tracker.last_mask is not None:
                    frame = cv2.cvtColor(self.tracker.last_mask, cv2.COLOR_GRAY2BGR)
                frame[self.traced < 160] = (20, 225, 255)
                if point:
                    cv2.circle(frame, point, 10, (50, 220, 100), 2, cv2.LINE_AA)
                self.camera_frame = frame
                paused = self.recorder.paused
                self.pen_status.set("Đang nhấc bút" if paused else "Đang viết" if point else "Chưa thấy bút xanh")
                self.camera_status.set("{:.0f} FPS  •  Xử lý {:.1f} ms/khung".format(self._fps, (time.perf_counter() - started) * 1000))
                if self.recorder.full:
                    self.notice.set("Bảng đã đạt giới hạn nét. Lưu ảnh rồi xóa để viết tiếp.")
            elif not self.stream.thread.is_alive():
                self.camera_status.set(self.stream.status)
                self.stream = None
                self.camera_button.configure(text="Kết nối lại")
                self.recorder.end_stroke()
                self.tracker.reset()
                self.camera_frame = None
        canvas = cv2.cvtColor(self.traced, cv2.COLOR_GRAY2BGR)
        for x, y, w, h in self.last_boxes:
            cv2.rectangle(canvas, (x, y), (x + w, y + h), (200, 145, 25), 1)
        if np.min(self.traced) == 255:
            # Native Tk overlay keeps the writing surface itself clean for OCR.
            self.canvas_label.configure(text="Viết bằng bút xanh trước camera\nhoặc kéo chuột tại đây", compound="center", fg="#647788", font=("Segoe UI", 14))
        else:
            self.canvas_label.configure(text="")
        self._display(self.canvas_label, canvas)
        if self.camera_frame is None:
            placeholder = np.full((480, 640, 3), (53, 39, 20), np.uint8)
            self._display(self.camera_label, placeholder)
            self.camera_label.configure(text="Đưa đầu bút xanh vào khung hình\nBật camera để bắt đầu", compound="center", fg="#d6e2ec", font=("Segoe UI", 14))
        else:
            self.camera_label.configure(text="")
            self._display(self.camera_label, self.camera_frame)
        self.root.after(20, self.update_loop)

    def close(self):
        self._closed = True
        if self.stream:
            self.stream.close()
        self.executor.shutdown(wait=False, cancel_futures=True)
        self.root.destroy()


def main():
    parser = argparse.ArgumentParser(description="Viết trong không gian bằng bút xanh và tính toán bằng CNN + AST.")
    parser.add_argument("--camera", type=int, default=0, help="Chỉ số webcam (mặc định 0)")
    parser.add_argument("--video", type=Path, help="Video để kiểm tra theo dõi, thay cho webcam")
    parser.add_argument("--model", type=Path, default=ROOT / "models" / "air_math_cnn.pth")
    parser.add_argument("--start-camera", action="store_true")
    args = parser.parse_args()
    try:
        import ctypes
        ctypes.windll.shcore.SetProcessDpiAwareness(2)
    except (AttributeError, OSError):
        pass
    root = tk.Tk()
    AirWritingApp(root, str(args.video.resolve()) if args.video else args.camera,
                  args.model, auto_start=args.start_camera or bool(args.video))
    root.mainloop()


if __name__ == "__main__":
    main()
