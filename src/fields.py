"""OCR for a cropped, upright nutrition panel with one amount column."""

import csv
import io
import re
import sys
import unicodedata
from pathlib import Path

ROOT = Path(sys.argv[0]).resolve().parent
if ROOT.name == "src":
    ROOT = ROOT.parent

ALIASES = {
    "energy": ["nang luong", "calories", "energy"],
    "fat": ["total fat", "chat beo", "fat", "lipid"],
    "saturated_fat": ["saturated fat", "chat beo bao hoa"],
    "trans_fat": ["trans fat", "chat beo chuyen hoa"],
    "cholesterol": ["cholesterol"],
    "sodium": ["sodium", "natri"],
    "salt": ["salt", "muoi"],
    "carbohydrate": [
        "total carbohydrate",
        "carbohydrates",
        "carbohydrate",
        "carbohydrat",
        "chat bot duong",
    ],
    "fiber": ["dietary fiber", "fiber", "fibre", "chat xo"],
    "sugars": ["total sugars", "sugars", "duong tong so", "duong"],
    "protein": ["protein", "chat dam", "dam"],
}
AMOUNT = re.compile(
    r"(?<![\w.])([<>≤≥]?\s*\d+(?:[.,]\d+)?)\s*(kcal|kj|mg|mcg|μg|g)\b", re.I
)
HEADERS = ["field", "amount", "unit", "basis", "source"]


def fold(s):
    return "".join(
        c
        for c in unicodedata.normalize("NFD", s.lower().replace("đ", "d"))
        if not unicodedata.combining(c)
    )


def parse(text):
    rows, warnings = [], []
    basis = ""
    headers = []
    for line in text.splitlines():
        n = fold(line)
        if re.search(
            r"serving size|khau phan|per\s+100|tren\s+100|moi\s+100|per serving", n
        ):
            headers.append(line.strip())
    basis = " | ".join(dict.fromkeys(headers))
    if not basis:
        warnings.append("Chưa xác định được cơ sở tính. Đối chiếu tiêu đề bảng.")
    if (
        re.search(
            r"(?:100\s*(?:g|ml).*(?:serving|khau phan)|(?:serving|khau phan).*100\s*(?:g|ml))",
            fold(basis),
        )
        and "|" in basis
    ):
        warnings.append("Kiểm tra cơ sở tính nếu nhãn có nhiều cột.")
    ordered = sorted(
        ((a, k) for k, aliases in ALIASES.items() for a in aliases),
        key=lambda p: -len(p[0]),
    )
    for raw in text.splitlines():
        s = fold(raw).strip(" |:•._-")
        hit = None
        for a, k in ordered:
            match = re.match(r"\s*".join(a.split()) + r"\b", s)
            if match:
                hit = (a, k)
                break
        if not hit:
            if AMOUNT.search(s) and raw.strip() not in headers:
                warnings.append("Dòng chưa ánh xạ: " + raw)
            continue
        alias, key = hit
        tail = s[match.end() :].strip(" |:=-")
        if re.match(r"^o\s*(?:mg|g|kcal|kj)\b", tail):
            warnings.append("Đã đọc O thành 0 trước đơn vị, cần đối chiếu: " + raw)
            tail = "0" + tail[1:]
        amounts = AMOUNT.findall(tail)
        if alias == "calories" and re.match(r"^\d+(?:\s|$)", tail) and not amounts:
            amounts = [(tail.split()[0], "kcal")]
        if len(amounts) != 1 or not re.match(r"^[<>≤≥]?\s*\d", tail):
            warnings.append("Kiểm tra dòng: " + raw)
            continue
        value, unit = amounts[0]
        # Reject rows with a second unitless quantity (including split OCR digits).
        leftover = (
            AMOUNT.sub("", tail, count=1) if AMOUNT.search(tail) else tail[len(value) :]
        )
        leftover = re.sub(r"\d+(?:[.,]\d+)?\s*%", "", leftover)
        if re.search(r"\d", leftover) and not (
            alias == "calories" and re.search(r"calories\s+from[.\s]*fat", leftover)
        ):
            warnings.append("Nhiều giá trị: " + raw)
            continue
        rows.append(
            dict(
                zip(
                    HEADERS,
                    [
                        key,
                        value.strip().replace(",", ".").replace(" ", ""),
                        unit.lower(),
                        basis,
                        raw,
                    ],
                )
            )
        )
    if not rows:
        warnings.append(
            "Không đọc được dòng định lượng. Hãy cắt sát bảng và kiểm tra ảnh."
        )
    return rows, warnings


def as_csv(rows):
    buf = io.StringIO()
    w = csv.DictWriter(buf, fieldnames=HEADERS)
    w.writeheader()
    w.writerows(rows)
    return buf.getvalue()
