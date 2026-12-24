from functools import lru_cache
from pathlib import Path
import os
from time import perf_counter

os.environ.setdefault("OMP_NUM_THREADS", "1")
import cv2
import numpy as np
from PIL import Image, ImageOps
from fields import ROOT, parse, as_csv


@lru_cache(maxsize=1)
def detector():
    from ultralytics import YOLO

    path = Path(os.environ.get("NUTRITION_WEIGHTS", ROOT / "models" / "best.pt"))
    return YOLO(str(path))


@lru_cache(maxsize=1)
def reader(lang):
    from paddleocr import PaddleOCR

    models = ROOT / "models"
    recognition = (
        "en_PP-OCRv4_rec_infer" if lang == "en" else "latin_PP-OCRv3_rec_infer"
    )
    return PaddleOCR(
        rec_batch_num=1,
        cls_batch_num=1,
        enable_mkldnn=False,
        det_model_dir=str(models / "en_PP-OCRv3_det_infer"),
        rec_model_dir=str(models / recognition),
        cls_model_dir=str(models / "ch_ppocr_mobile_v2.0_cls_infer"),
        cpu_threads=2,
        lang=lang,
        det_algorithm="DB",
        use_angle_cls=True,
        use_gpu=False,
        show_log=False,
    )


def clean(image):
    h, w = image.shape[:2]
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    edges = cv2.Canny(gray, 50, 150)
    contours, _ = cv2.findContours(edges, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
    warped = False
    for contour in sorted(contours, key=cv2.contourArea, reverse=True):
        if cv2.contourArea(contour) < 0.55 * w * h:
            break
        poly = cv2.approxPolyDP(contour, 0.025 * cv2.arcLength(contour, True), True)
        if len(poly) != 4 or not cv2.isContourConvex(poly):
            continue
        pts = poly.reshape(4, 2).astype("float32")
        pts = pts[np.argsort(np.arctan2(*(pts - pts.mean(0)).T[::-1]))]
        pts = np.roll(pts, -np.argmin(pts.sum(axis=1)), axis=0)
        tl, tr, br, bl = pts
        width = int(max(np.linalg.norm(tr - tl), np.linalg.norm(br - bl)))
        height = int(max(np.linalg.norm(bl - tl), np.linalg.norm(br - tr)))
        if min(width, height) < 16:
            continue
        target = np.float32(
            [[0, 0], [width - 1, 0], [width - 1, height - 1], [0, height - 1]]
        )
        image = cv2.warpPerspective(
            image, cv2.getPerspectiveTransform(pts, target), (width, height)
        )
        warped = True
        break
    lab = cv2.cvtColor(image, cv2.COLOR_BGR2LAB)
    luminance = lab[:, :, 0]
    local = cv2.GaussianBlur(luminance, (0, 0), 9)
    glare = (luminance > 235) & (cv2.subtract(luminance, local) > 22)
    corrected = luminance.copy()
    corrected[glare] = ((luminance[glare].astype(float) + local[glare]) / 2).astype(
        "uint8"
    )
    lab[:, :, 0] = corrected
    highlights = cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)
    lab[:, :, 0] = cv2.createCLAHE(2.0, (8, 8)).apply(corrected)
    return (
        image,
        highlights,
        cv2.cvtColor(lab, cv2.COLOR_LAB2BGR),
        dict(rectified=warped, highlight_pixels=int(glare.sum())),
    )


def align(items):
    tokens = []
    for poly, (value, score) in items:
        p = np.asarray(poly, float)
        tokens.append(
            dict(
                text=value,
                score=float(score),
                box=p.tolist(),
                x=float(p[:, 0].min()),
                y=float(p[:, 1].mean()),
                height=max(1, float(np.ptp(p[:, 1]))),
            )
        )
    groups = []
    for t in sorted(tokens, key=lambda t: t["y"]):
        if groups:
            g = groups[-1]
            if abs(t["y"] - np.median([v["y"] for v in g])) <= 0.5 * min(
                t["height"], np.median([v["height"] for v in g])
            ):
                g.append(t)
                continue
        groups.append([t])
    return [
        dict(
            text=" ".join(v["text"] for v in sorted(g, key=lambda v: v["x"])), tokens=g
        )
        for g in groups
    ]


def read_table(view, language, timings, name):
    start = perf_counter()
    result = reader("en" if language == "eng" else "vi").ocr(view, cls=True)
    timings["ocr_" + name] = round(perf_counter() - start, 3)
    start = perf_counter()
    lines = align(result[0] or []) if result else []
    raw = "\n".join(row["text"] for row in lines)
    rows, warnings = parse(raw)
    timings["parse_" + name] = round(perf_counter() - start, 3)
    return dict(rows=rows, warnings=warnings, ocr=raw, lines=lines)


def extract(
    img,
    lang="vie+eng",
    baseline=False,
    *,
    confidence=0.61,
    compare=False,
    stages=None,
    cropped=False,
):
    start = perf_counter()
    if not 0.01 <= confidence <= 1:
        raise ValueError("Ngưỡng phải từ 0,01 đến 1.")
    if img.width * img.height > 25000000:
        raise ValueError("Ảnh vượt 25 megapixel.")
    cv2.setNumThreads(2)
    rgb = np.asarray(ImageOps.exif_transpose(img).convert("RGB"))
    photo = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
    h, w = photo.shape[:2]
    timings = {}
    table = dict(
        xyxy=[0, 0, w, h],
        confidence=None,
        threshold=confidence,
        mode="cropped",
        imgsz=640,
    )
    if not cropped:
        model = detector()
        pred = model.predict(
            photo, conf=confidence, imgsz=640, device="cpu", verbose=False
        )[0]
        if not len(pred.boxes):
            raise ValueError(
                "Chưa tìm thấy bảng. Giảm ngưỡng hoặc cắt sát bảng và chọn “Ảnh đã cắt”."
            )
        best = pred.boxes[int(pred.boxes.conf.argmax())]
        table.update(
            xyxy=best.xyxy[0].round().int().tolist(),
            confidence=float(best.conf.item()),
            mode="yolo",
            candidates=len(pred.boxes),
        )
    x1, y1, x2, y2 = table["xyxy"]
    crop = photo[y1:y2, x1:x2]
    if min(crop.shape[:2]) < 10:
        raise ValueError("Vùng bảng quá nhỏ để đọc.")
    timings["detect"] = round(perf_counter() - start, 3)
    if stages is not None:
        marked = photo.copy()
        if not cropped:
            cv2.rectangle(
                marked,
                (x1, y1),
                (x2 - 1, y2 - 1),
                (56, 210, 41),
                max(2, round(max(w, h) / 300)),
            )
        stages["detect"] = marked
    scale = min(1, 1280 / max(crop.shape[:2]))
    if scale < 1:
        crop = cv2.resize(crop, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    meta = {"rectified": False, "scale": scale}
    view = crop
    if not baseline:
        t = perf_counter()
        flat, highlights, view, details = clean(crop)
        meta.update(details)
        timings["dip"] = round(perf_counter() - t, 3)
        if stages is not None:
            stages.update(crop=crop, flat=flat, highlights=highlights, clahe=view)
    data = read_table(view, lang, timings, "raw" if baseline else "dip")
    if compare and not baseline:
        data["before"] = read_table(crop, lang, timings, "raw")
    if table.get("candidates", 0) > 1:
        data["warnings"].append(
            "Có nhiều vùng bảng. Đã chọn vùng có độ tin cậy cao nhất."
        )
    timings["total"] = round(perf_counter() - start, 3)
    data.update(processing=meta, table=table, timings=timings)
    return data, Image.fromarray(cv2.cvtColor(view, cv2.COLOR_BGR2RGB))
