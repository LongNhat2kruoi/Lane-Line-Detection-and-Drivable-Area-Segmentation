"""Local inference demo. Run from the repository root with python -m road.demo."""
import argparse
import base64
import json
from pathlib import Path
import shutil
import subprocess
import tempfile
import threading
import webbrowser

import cv2
from flask import Flask, jsonify, render_template, request, send_file, abort

from .predict import Predictor

SAMPLES = {
    "b22a4d9f-48b2e986": "Cầu vượt",
    "b21742c2-18d3463a": "Phố đông",
    "b20b69d2-650e674d": "Khu dân cư",
    "b1d10d08-da110fcb": "Hoàng hôn",
    "b1d10d08-743fd86c": "Đường đêm",
}
RAW = Path("data/raw/val").resolve()


def encode(image):
    return "data:image/jpeg;base64," + base64.b64encode(
        cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, 94])[1]).decode()


def video_result(path, predict, folder):
    if not shutil.which("ffmpeg"):
        abort(422, "Cần cài FFmpeg để xuất video MP4.")
    cap = cv2.VideoCapture(str(path))
    output = folder / "result.mp4"
    try:
        ok, frame = cap.read()
        if not ok:
            abort(422, "Không đọc được video.")
        fps = cap.get(cv2.CAP_PROP_FPS)
        h, w = frame.shape[:2]
        if min(h, w) < 2:
            abort(422, "Kích thước video không hợp lệ.")
        command = ["ffmpeg", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "bgr24",
                   "-s", f"{w}x{h}", "-r", str(fps if fps > 0 else 25), "-i", "-",
                   "-vf", "pad=ceil(iw/2)*2:ceil(ih/2)*2", "-c:v", "libx264",
                   "-preset", "veryfast", "-pix_fmt", "yuv420p", "-movflags", "+faststart",
                   str(output)]
        with subprocess.Popen(command, stdin=subprocess.PIPE) as proc:
            while ok:
                proc.stdin.write(predict(frame).tobytes())
                ok, frame = cap.read()
        if proc.returncode:
            abort(422, "Không mã hóa được video.")
        return output.read_bytes()
    finally:
        cap.release()


def create_app(weights):
    app = Flask(__name__)
    app.config.update(MAX_CONTENT_LENGTH=100*1024**2, TRUSTED_HOSTS=["127.0.0.1", "localhost"])
    predict = Predictor(weights, **json.loads(Path("configs/camera.json").read_text()))
    lock = threading.Lock()
    samples = {k: v for k, v in SAMPLES.items() if (RAW / (k+".jpg")).is_file()}

    @app.get("/")
    def index():
        return render_template("demo.html", samples=samples, model=weights.parent.name,
                               device="CUDA" if predict.device.type == "cuda" else "CPU")

    @app.get("/sample/<key>")
    def sample(key):
        if key not in samples:
            abort(404)
        return send_file(RAW / (key + ".jpg"))

    @app.post("/infer")
    def infer():
        if request.headers.get("X-Road-Demo") != "1":
            abort(403)
        if not lock.acquire(blocking=False):
            return "Đang xử lý một yêu cầu khác.", 409
        try:
            predict.previous = None
            with tempfile.TemporaryDirectory() as tmp:
                folder = Path(tmp)
                if "file" in request.files:
                    file = request.files["file"]
                    ext = Path(file.filename).suffix.lower()
                    if ext not in {".jpg", ".jpeg", ".png", ".webp", ".mp4", ".mov", ".avi"}:
                        return "Định dạng không hỗ trợ.", 415
                    path = folder / ("input" + ext)
                    file.save(path)
                    if ext in {".mp4", ".mov", ".avi"}:
                        return video_result(path, predict, folder), 200, {"Content-Type": "video/mp4"}
                else:
                    key = request.form.get("sample")
                    if key not in samples:
                        abort(404)
                    path = RAW / (key + ".jpg")
                frame = cv2.imread(str(path))
                if frame is None:
                    return "Không đọc được ảnh.", 422
                result = predict(frame, draw_label=False)
                return jsonify(original=encode(frame), result=encode(result),
                               coverage=predict.coverage, fit=predict.previous)
        finally:
            lock.release()

    return app


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    default = Path("runs/experiment02/best.pt")
    if not default.with_name("last.pt").exists() or not default.exists():
        default = Path("runs/experiment01/best.pt")
    parser.add_argument("--weights", type=Path, default=default if default.exists()
                        else Path("runs/baseline/best.pt"))
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--open", action="store_true")
    args = parser.parse_args()
    if not args.weights.is_file():
        parser.error("Missing checkpoint. Train the model or supply --weights.")
    app = create_app(args.weights)
    if args.open:
        threading.Timer(1, webbrowser.open, args=(f"http://127.0.0.1:{args.port}",)).start()
    app.run(host="127.0.0.1", port=args.port, use_reloader=False)
