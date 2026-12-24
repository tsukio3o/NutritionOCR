import argparse
import base64
import io
import json
from http.server import BaseHTTPRequestHandler, HTTPServer
import cv2
from pathlib import Path
import sys, zipfile
from PIL import Image
from core import extract, as_csv


class Handler(BaseHTTPRequestHandler):
    def send(self, body, mime, status=200):
        self.send_response(status)
        self.send_header("Content-Type", mime)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        if self.path != "/":
            return self.send(b"", "text/plain", 404)
        self.send(PAGE.encode(), "text/html; charset=utf-8")

    def do_POST(self):
        if self.path != "/extract":
            return self.send(b"", "text/plain", 404)
        try:
            length = int(self.headers.get("Content-Length", 0))
            if not 0 < length < 16_000_000:
                raise ValueError("Tệp cần nhỏ hơn 16 MB.")
            lang = self.headers.get("X-Language", "eng")
            if lang not in ("eng", "vie", "vie+eng"):
                raise ValueError("Ngôn ngữ không hợp lệ.")
            with Image.open(io.BytesIO(self.rfile.read(length))) as img:
                stages = {}
                data, view = extract(
                    img,
                    lang,
                    confidence=float(self.headers.get("X-Confidence", ".61")),
                    compare=True,
                    stages=stages,
                    cropped=self.headers.get("X-Cropped") == "1",
                )
            data["images"] = {}
            for key, frame in stages.items():
                scale = min(1, 1000 / max(frame.shape[:2]))
                thumbnail = cv2.resize(
                    frame, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA
                )
                encoded = cv2.imencode(
                    ".jpg", thumbnail, [cv2.IMWRITE_JPEG_QUALITY, 90]
                )[1]
                data["images"][key] = base64.b64encode(encoded).decode()
            thumb = view.copy()
            thumb.thumbnail((700, 800))
            b = io.BytesIO()
            thumb.save(b, format="PNG")
            data.update(
                preview=base64.b64encode(b.getvalue()).decode(),
                csv=as_csv(data["rows"]),
            )
            self.send(json.dumps(data).encode(), "application/json")
        except Exception as exc:
            self.send(json.dumps({"error": str(exc)}).encode(), "application/json", 400)


if zipfile.is_zipfile(sys.argv[0]):
    with zipfile.ZipFile(sys.argv[0]) as app:
        PAGE = app.read("index.html").decode()
else:
    PAGE = Path(__file__).with_name("index.html").read_text(encoding="utf8")
if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("image", nargs="?")
    p.add_argument("--lang", choices=["eng", "vie", "vie+eng"], default="eng")
    p.add_argument("--port", type=int, default=8767)
    p.add_argument("--conf", type=float, default=0.61)
    p.add_argument("--cropped", action="store_true")
    args = p.parse_args()
    if args.image:
        with Image.open(args.image) as im:
            result, _ = extract(
                im, args.lang, compare=True, confidence=args.conf, cropped=args.cropped
            )
        print(json.dumps(result, ensure_ascii=False, indent=2))
    else:
        print(f"Mở http://127.0.0.1:{args.port} trong trình duyệt.", flush=True)
        HTTPServer(("127.0.0.1", args.port), Handler).serve_forever()
