"""Capture the actual Tk window for visual review, without using a webcam."""
import sys
import ctypes
import time
from ctypes import wintypes
from pathlib import Path
import tkinter as tk
from PIL import Image

ctypes.windll.shcore.SetProcessDpiAwareness(2)

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from main_app import AirWritingApp


root = tk.Tk()
app = AirWritingApp(root)
root.geometry("1280x900+20+20")
root.attributes("-topmost", True)
root.update()
capture_started = time.monotonic()
example_requested = "--example" in sys.argv
example_submitted = False


def capture():
    global example_submitted
    if app.future is not None and time.monotonic() - capture_started < 30:
        root.after(200, capture)
        return
    if example_requested and not example_submitted and app.predictor is not None:
        from tools.evaluate_examples import vector_canvas
        app.traced[:] = vector_canvas("25+14")
        app.revision += 1
        example_submitted = True
        app.run_recognition()
        root.after(300, capture)
        return
    if example_requested and example_submitted:
        app.notice.set("Ví dụ nét vẽ 25+14 trên bảng. Camera đang tắt; bật camera để viết bằng bút xanh.")
    root.lift()
    root.focus_force()
    root.update()
    # PrintWindow captures this window directly even on an isolated desktop.
    user32, gdi32 = ctypes.windll.user32, ctypes.windll.gdi32
    user32.GetDC.restype = wintypes.HDC
    user32.GetDC.argtypes = [wintypes.HWND]
    gdi32.CreateCompatibleDC.restype = wintypes.HDC
    gdi32.CreateCompatibleDC.argtypes = [wintypes.HDC]
    gdi32.CreateCompatibleBitmap.restype = wintypes.HBITMAP
    gdi32.CreateCompatibleBitmap.argtypes = [wintypes.HDC, ctypes.c_int, ctypes.c_int]
    gdi32.SelectObject.restype = wintypes.HGDIOBJ
    gdi32.SelectObject.argtypes = [wintypes.HDC, wintypes.HGDIOBJ]
    user32.PrintWindow.argtypes = [wintypes.HWND, wintypes.HDC, wintypes.UINT]
    gdi32.GetDIBits.argtypes = [wintypes.HDC, wintypes.HBITMAP, wintypes.UINT, wintypes.UINT, ctypes.c_void_p, ctypes.c_void_p, wintypes.UINT]
    gdi32.DeleteObject.argtypes = [wintypes.HGDIOBJ]
    gdi32.DeleteDC.argtypes = [wintypes.HDC]
    user32.ReleaseDC.argtypes = [wintypes.HWND, wintypes.HDC]
    user32.GetParent.argtypes = [wintypes.HWND]
    user32.GetParent.restype = wintypes.HWND
    hwnd = user32.GetParent(root.winfo_id())
    width, height = root.winfo_width(), root.winfo_height()
    window_dc = user32.GetDC(hwnd)
    memory_dc = gdi32.CreateCompatibleDC(window_dc)
    bitmap = gdi32.CreateCompatibleBitmap(window_dc, width, height)
    old = gdi32.SelectObject(memory_dc, bitmap)
    if not user32.PrintWindow(hwnd, memory_dc, 1):
        raise RuntimeError("PrintWindow failed")
    class BitmapInfoHeader(ctypes.Structure):
        _fields_ = [("size", wintypes.DWORD), ("width", wintypes.LONG), ("height", wintypes.LONG),
                    ("planes", wintypes.WORD), ("bits", wintypes.WORD), ("compression", wintypes.DWORD),
                    ("image_size", wintypes.DWORD), ("xppm", wintypes.LONG), ("yppm", wintypes.LONG),
                    ("used", wintypes.DWORD), ("important", wintypes.DWORD)]
    info = BitmapInfoHeader(ctypes.sizeof(BitmapInfoHeader), width, -height, 1, 32, 0, 0, 0, 0, 0, 0)
    buffer = ctypes.create_string_buffer(width * height * 4)
    gdi32.GetDIBits(memory_dc, bitmap, 0, height, buffer, ctypes.byref(info), 0)
    image = Image.frombuffer("RGB", (width, height), buffer, "raw", "BGRX", 0, 1)
    gdi32.SelectObject(memory_dc, old)
    gdi32.DeleteObject(bitmap)
    gdi32.DeleteDC(memory_dc)
    user32.ReleaseDC(hwnd, window_dc)
    destination = Path(__file__).resolve().parents[1] / "docs" / ("app_example.png" if example_requested else "app_screenshot.png")
    image.save(destination)
    print("Saved app screenshot.")
    app.close()


root.after(1600, capture)
root.mainloop()
