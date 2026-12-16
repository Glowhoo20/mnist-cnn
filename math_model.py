import ast
import base64
import io
import json
import math
import operator
import os
import random
import time
from collections import deque
from typing import Dict, Generator, List, Optional, Tuple

import numpy as np
from PIL import Image, ImageDraw, ImageFilter
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset
from torchvision import datasets
from torchvision.transforms import functional as TF

from model import BASE_DIR, DATA_DIR, MNIST_MEAN, MNIST_STD, pil_to_base64, shift_image

MATH_MODEL_PATH = os.path.join(BASE_DIR, "math_cnn.pth")
MATH_HISTORY_PATH = os.path.join(BASE_DIR, "math_history.json")

MATH_CLASSES = [
    "0", "1", "2", "3", "4", "5", "6", "7", "8", "9",
    "+", "-", "×", "÷", "(", ")"
]
NUM_MATH_CLASSES = len(MATH_CLASSES)
CLASS_TO_IDX = {c: i for i, c in enumerate(MATH_CLASSES)}
BINARY_OPS = {"+", "-", "×", "÷"}

SAFE_BIN_OPS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
}
SAFE_UNARY_OPS = {
    ast.UAdd: operator.pos,
    ast.USub: operator.neg,
}


class MathCNN(nn.Module):
    """0-9 rakamları ve 6 matematik operatörü (+, -, ×, ÷, (, )) için gelişmiş 16 sınıflı CNN."""

    def __init__(self, num_classes: int = NUM_MATH_CLASSES):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(1, 32, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.Conv2d(32, 32, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2, 2),  # 32 x 14 x 14
            nn.Dropout2d(0.15),

            nn.Conv2d(32, 64, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.Conv2d(64, 64, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2, 2),  # 64 x 7 x 7
            nn.Dropout2d(0.20),
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(64 * 7 * 7, 192),
            nn.BatchNorm1d(192),
            nn.ReLU(inplace=True),
            nn.Dropout(0.35),
            nn.Linear(192, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.features(x)
        return self.classifier(x)


def _draw_wobbly_line(
    draw: ImageDraw.ImageDraw,
    p0: Tuple[float, float],
    p1: Tuple[float, float],
    width: int,
    wobble: float = 1.8,
):
    """El yazısı hissi veren hafif titreşimli çok parçalı çizgi çizer."""
    steps = random.randint(3, 5)
    pts = []
    for i in range(steps + 1):
        t = i / steps
        x = p0[0] + (p1[0] - p0[0]) * t
        y = p0[1] + (p1[1] - p0[1]) * t
        if 0 < i < steps:
            x += random.uniform(-wobble, wobble)
            y += random.uniform(-wobble, wobble)
        pts.append((x, y))
    draw.line(pts, fill=255, width=width, joint="curve")
    # Uçları yuvarlat (HTML5 canvas lineCap="round" ile uyum için)
    r = width / 2.0
    for px, py in (pts[0], pts[-1]):
        draw.ellipse([px - r, py - r, px + r, py + r], fill=255)


def generate_synthetic_symbol(symbol: str) -> np.ndarray:
    """Gerçekçi el yazısı varyasyonlarıyla 28x28 matematik sembolü üretir."""
    size = 96
    img = Image.new("L", (size, size), 0)
    draw = ImageDraw.Draw(img)

    w = random.randint(5, 13)
    cx = size // 2 + random.randint(-5, 5)
    cy = size // 2 + random.randint(-5, 5)

    if symbol == "+":
        arm_l = random.randint(20, 34)
        arm_r = random.randint(20, 34)
        arm_u = random.randint(20, 34)
        arm_d = random.randint(20, 34)
        j1 = random.randint(-4, 4)
        j2 = random.randint(-4, 4)
        _draw_wobbly_line(draw, (cx - arm_l, cy + j1), (cx + arm_r, cy - j1), w)
        _draw_wobbly_line(draw, (cx + j2, cy - arm_u), (cx - j2, cy + arm_d), w)

    elif symbol == "-":
        arm_h = random.randint(22, 38)
        tilt = random.randint(-5, 5)
        w_minus = random.randint(5, 14)
        _draw_wobbly_line(draw, (cx - arm_h, cy + tilt), (cx + arm_h, cy - tilt), w_minus, wobble=1.5)

    elif symbol == "×":
        arm_x = random.randint(18, 32)
        arm_y = random.randint(18, 32)
        j1 = random.randint(-5, 5)
        j2 = random.randint(-5, 5)
        _draw_wobbly_line(draw, (cx - arm_x, cy - arm_y + j1), (cx + arm_x, cy + arm_y - j1), w)
        _draw_wobbly_line(draw, (cx - arm_x, cy + arm_y + j2), (cx + arm_x, cy - arm_y - j2), w)

    elif symbol == "÷":
        arm_h = random.randint(22, 35)
        tilt = random.randint(-4, 4)
        _draw_wobbly_line(draw, (cx - arm_h, cy + tilt), (cx + arm_h, cy - tilt), w, wobble=1.2)
        dot_rx1 = random.uniform(4.5, 8.5)
        dot_ry1 = random.uniform(4.5, 8.5)
        dot_rx2 = random.uniform(4.5, 8.5)
        dot_ry2 = random.uniform(4.5, 8.5)
        dot_dy1 = random.randint(16, 28)
        dot_dy2 = random.randint(16, 28)
        dx1 = random.randint(-5, 5)
        dx2 = random.randint(-5, 5)
        draw.ellipse(
            [cx + dx1 - dot_rx1, cy - dot_dy1 - dot_ry1, cx + dx1 + dot_rx1, cy - dot_dy1 + dot_ry1],
            fill=255,
        )
        draw.ellipse(
            [cx + dx2 - dot_rx2, cy + dot_dy2 - dot_ry2, cx + dx2 + dot_rx2, cy + dot_dy2 + dot_ry2],
            fill=255,
        )

    elif symbol == "(":
        rx = random.randint(12, 28)
        ry = random.randint(28, 40)
        start_deg = random.randint(105, 130)
        end_deg = random.randint(230, 255)
        pts = []
        for deg in range(start_deg, end_deg + 1, 8):
            rad = math.radians(deg)
            px = cx + rx * 0.45 + rx * math.cos(rad) + random.uniform(-1.2, 1.2)
            py = cy + ry * math.sin(rad) + random.uniform(-1.2, 1.2)
            pts.append((px, py))
        draw.line(pts, fill=255, width=w, joint="curve")
        r = w / 2.0
        for px, py in (pts[0], pts[-1]):
            draw.ellipse([px - r, py - r, px + r, py + r], fill=255)

    elif symbol == ")":
        rx = random.randint(12, 28)
        ry = random.randint(28, 40)
        start_deg = random.randint(-75, -50)
        end_deg = random.randint(50, 75)
        pts = []
        for deg in range(start_deg, end_deg + 1, 8):
            rad = math.radians(deg)
            px = cx - rx * 0.45 + rx * math.cos(rad) + random.uniform(-1.2, 1.2)
            py = cy + ry * math.sin(rad) + random.uniform(-1.2, 1.2)
            pts.append((px, py))
        draw.line(pts, fill=255, width=w, joint="curve")
        r = w / 2.0
        for px, py in (pts[0], pts[-1]):
            draw.ellipse([px - r, py - r, px + r, py + r], fill=255)

    # Hafif döndürme ve anti-aliasing yumuşatma
    angle = random.uniform(-12, 12)
    img = img.rotate(angle, resample=Image.Resampling.BILINEAR, fillcolor=0)
    if random.random() < 0.6:
        img = img.filter(ImageFilter.GaussianBlur(radius=random.uniform(0.4, 1.2)))

    arr = np.array(img, dtype=np.uint8)
    return normalize_crop_to_28x28(arr)


def normalize_crop_to_28x28(bw_crop: np.ndarray) -> np.ndarray:
    """Tek bir siyah-beyaz karakter görüntüsünü oran koruyarak 28x28 merkeze hizalar."""
    ys, xs = np.where(bw_crop > 18)
    if len(xs) == 0 or len(ys) == 0:
        return np.zeros((28, 28), dtype=np.uint8)

    x0, x1 = int(xs.min()), int(xs.max())
    y0, y1 = int(ys.min()), int(ys.max())
    cropped = Image.fromarray(bw_crop[y0:y1 + 1, x0:x1 + 1], mode="L")
    cw, ch = cropped.size

    scale = 20.0 / max(cw, ch)
    nw = max(1, int(round(cw * scale)))
    nh = max(1, int(round(ch * scale)))
    resized = cropped.resize((nw, nh), Image.Resampling.LANCZOS)

    canvas_28 = Image.new("L", (28, 28), 0)
    canvas_28.paste(resized, ((28 - nw) // 2, (28 - nh) // 2))

    arr_28 = np.array(canvas_28, dtype=np.float32)
    total_mass = arr_28.sum()
    if total_mass > 0:
        yi, xi = np.indices(arr_28.shape)
        com_y = (yi * arr_28).sum() / total_mass
        com_x = (xi * arr_28).sum() / total_mass
        arr_28 = shift_image(arr_28, int(round(13.5 - com_x)), int(round(13.5 - com_y)))

    max_val = arr_28.max()
    if max_val > 0:
        arr_28 = np.clip(arr_28 * (255.0 / max_val), 0, 255)
    return arr_28.astype(np.uint8)


def _split_wide_component(
    comp_mask: np.ndarray, bw_uint8: np.ndarray, x0: int, y0: int, x1: int, y1: int
) -> List[Dict]:
    """Birbirine hafifçe değmiş iki karakteri dikey projeksiyon vadisinden böler."""
    cw = x1 - x0 + 1
    ch = y1 - y0 + 1
    # Yatay çizgileri ('-') veya normal oranlı karakterleri bölme
    if ch < 32 or cw / max(1, ch) < 1.65:
        return [{
            "bbox": (x0, y0, x1, y1),
            "mask": comp_mask[y0:y1 + 1, x0:x1 + 1],
            "num_parts": 1,
            "area": int(comp_mask[y0:y1 + 1, x0:x1 + 1].sum()),
        }]

    sub_mask = comp_mask[y0:y1 + 1, x0:x1 + 1]
    col_profile = sub_mask.sum(axis=0).astype(np.float32)
    margin = max(6, int(cw * 0.22))
    if cw - 2 * margin < 4:
        return [{
            "bbox": (x0, y0, x1, y1),
            "mask": sub_mask,
            "num_parts": 1,
            "area": int(sub_mask.sum()),
        }]

    mid_slice = col_profile[margin:cw - margin]
    min_rel = int(np.argmin(mid_slice))
    split_x = margin + min_rel
    left_peak = float(col_profile[:split_x].max()) if split_x > 0 else 0.0
    right_peak = float(col_profile[split_x + 1:].max()) if split_x + 1 < cw else 0.0
    valley = float(col_profile[split_x])

    # Sadece belirgin bir vadi varsa böl (iki karakter ince bir köprüyle değmişse)
    if min(left_peak, right_peak) > 0 and valley <= 0.22 * min(left_peak, right_peak):
        results = []
        for sx0, sx1 in ((0, split_x), (split_x + 1, cw)):
            part_m = sub_mask[:, sx0:sx1]
            pys, pxs = np.where(part_m)
            if len(pxs) >= 20:
                px_min, px_max = int(pxs.min()), int(pxs.max())
                py_min, py_max = int(pys.min()), int(pys.max())
                ax0 = x0 + sx0 + px_min
                ax1 = x0 + sx0 + px_max
                ay0 = y0 + py_min
                ay1 = y0 + py_max
                tight_mask = part_m[py_min:py_max + 1, px_min:px_max + 1]
                results.append({
                    "bbox": (ax0, ay0, ax1, ay1),
                    "mask": tight_mask,
                    "num_parts": 1,
                    "area": int(tight_mask.sum()),
                })
        if len(results) >= 2:
            return results

    return [{
        "bbox": (x0, y0, x1, y1),
        "mask": sub_mask,
        "num_parts": 1,
        "area": int(sub_mask.sum()),
    }]


def find_character_components(bw_uint8: np.ndarray) -> List[Dict]:
    """
    Bağlı bileşen analizi + piksel maskeli segmentasyon + dikey parça birleştirme.
    Komşu karakterlerin taşan pikselleri maske sayesinde hedef karaktere karışmaz.
    """
    h, w = bw_uint8.shape
    mask = bw_uint8 > 24
    labels = np.zeros((h, w), dtype=np.int32)
    raw_comps: List[Dict] = []

    ys_all, xs_all = np.where(mask)
    if len(xs_all) == 0:
        return []

    comp_id = 0
    for y_start, x_start in zip(ys_all.tolist(), xs_all.tolist()):
        if labels[y_start, x_start] != 0:
            continue
        comp_id += 1
        q = deque([(y_start, x_start)])
        labels[y_start, x_start] = comp_id
        min_x = max_x = x_start
        min_y = max_y = y_start
        area = 0

        while q:
            cy, cx = q.popleft()
            area += 1
            if cx < min_x: min_x = cx
            if cx > max_x: max_x = cx
            if cy < min_y: min_y = cy
            if cy > max_y: max_y = cy

            for dy in (-1, 0, 1):
                ny = cy + dy
                if 0 <= ny < h:
                    for dx in (-1, 0, 1):
                        nx = cx + dx
                        if 0 <= nx < w and mask[ny, nx] and labels[ny, nx] == 0:
                            labels[ny, nx] = comp_id
                            q.append((ny, nx))

        # Küçük noktaları (÷ noktaları gibi) şimdilik tut (area >= 8)
        if area >= 8:
            raw_comps.append({
                "ids": [comp_id],
                "x0": min_x,
                "y0": min_y,
                "x1": max_x,
                "y1": max_y,
                "area": area,
                "num_parts": 1,
            })

    if not raw_comps:
        return []

    # Aynı dikey eksendeki parçaları akıllıca birleştir (÷ noktaları, iki hamleli +, =, kırık çizgiler)
    comps = raw_comps
    merged = True
    while merged:
        merged = False
        comps.sort(key=lambda c: c["x0"])
        new_comps = []
        used = [False] * len(comps)

        for i in range(len(comps)):
            if used[i]:
                continue
            a = dict(comps[i])
            a["ids"] = list(a["ids"])
            used[i] = True

            for j in range(i + 1, len(comps)):
                if used[j]:
                    continue
                b = comps[j]
                aw = a["x1"] - a["x0"] + 1
                ah = a["y1"] - a["y0"] + 1
                bw_c = b["x1"] - b["x0"] + 1
                bh = b["y1"] - b["y0"] + 1

                overlap_x = min(a["x1"], b["x1"]) - max(a["x0"], b["x0"])
                min_w = max(1, min(aw, bw_c))
                overlap_ratio = overlap_x / min_w

                cx_a = (a["x0"] + a["x1"]) / 2.0
                cx_b = (b["x0"] + b["x1"]) / 2.0

                # Dikey mesafe kontrolü
                v_gap = max(0, max(a["y0"], b["y0"]) - min(a["y1"], b["y1"]))
                max_h = max(ah, bh)

                b_is_small = max(bw_c, bh) <= 30
                a_is_small = max(aw, ah) <= 30

                dot_aligned = (
                    (b_is_small and (a["x0"] - 6) <= cx_b <= (a["x1"] + 6) and v_gap <= max(45, max_h * 2.2))
                    or (a_is_small and (b["x0"] - 6) <= cx_a <= (b["x1"] + 6) and v_gap <= max(45, max_h * 2.2))
                )

                # İki tam boy karakteri yanlışlıkla birleştirmemek için daha yüksek örtüşme iste
                both_tall = ah >= 38 and bh >= 38
                strong_vertical_overlap = (
                    overlap_ratio >= (0.58 if both_tall else 0.42)
                    and v_gap <= max(35, max_h * 1.6)
                )

                if dot_aligned or strong_vertical_overlap:
                    a["x0"] = min(a["x0"], b["x0"])
                    a["y0"] = min(a["y0"], b["y0"])
                    a["x1"] = max(a["x1"], b["x1"])
                    a["y1"] = max(a["y1"], b["y1"])
                    a["area"] += b["area"]
                    a["num_parts"] += b["num_parts"]
                    a["ids"].extend(b["ids"])
                    used[j] = True
                    merged = True

            new_comps.append(a)
        comps = new_comps

    # Birleşmemiş çok küçük gürültü noktalarını ele
    final_segments: List[Dict] = []
    for c in comps:
        if c["area"] < 18:
            continue
        comp_mask = np.isin(labels, c["ids"])
        if c["num_parts"] == 1:
            parts = _split_wide_component(comp_mask, bw_uint8, c["x0"], c["y0"], c["x1"], c["y1"])
            final_segments.extend(parts)
        else:
            x0, y0, x1, y1 = c["x0"], c["y0"], c["x1"], c["y1"]
            final_segments.append({
                "bbox": (x0, y0, x1, y1),
                "mask": comp_mask[y0:y1 + 1, x0:x1 + 1],
                "num_parts": c["num_parts"],
                "area": c["area"],
            })

    # Soldan sağa sırala
    final_segments.sort(key=lambda s: (s["bbox"][0] + s["bbox"][2]) / 2.0)
    return final_segments


def find_character_boxes(bw_uint8: np.ndarray) -> List[Tuple[int, int, int, int]]:
    """Geriye dönük uyumluluk için sadece sınır kutularını döndürür."""
    return [seg["bbox"] for seg in find_character_components(bw_uint8)]


def apply_geometric_priors(probs: np.ndarray, seg: Dict) -> np.ndarray:
    """
    28x28 ölçeklemede kaybolan en-boy oranı ve parça sayısı bilgisini kullanarak
    CNN olasılıklarını hafifçe kalibre eder.
    """
    p = probs.astype(np.float64).copy()
    x0, y0, x1, y1 = seg["bbox"]
    bw = x1 - x0 + 1
    bh = y1 - y0 + 1
    aspect = bw / max(1.0, float(bh))
    num_parts = seg.get("num_parts", 1)

    # Çok yatay ve tek parçalı şekil neredeyse kesinlikle '-' işaretidir
    if aspect >= 2.25 and num_parts == 1:
        p[CLASS_TO_IDX["-"]] *= 3.5
        for c in ("1", "(", ")", "0", "8"):
            p[CLASS_TO_IDX[c]] *= 0.25

    # Çok ince ve uzun dikey şekil '1', '(' veya ')' olabilir; geniş operatörler olamaz
    if aspect <= 0.36 and num_parts == 1:
        for c in ("-", "+", "×", "÷", "0", "8"):
            p[CLASS_TO_IDX[c]] *= 0.25

    # 3 ayrı parçanın dikey birleşimi çok güçlü '÷' işaretidir
    if num_parts >= 3:
        p[CLASS_TO_IDX["÷"]] *= 3.0

    total = p.sum()
    if total > 0:
        p /= total
    return p


def _is_valid_math_tokens(tokens: List[str]) -> bool:
    """Token dizisinin geçerli ve hesaplanabilir bir matematik ifadesi olup olmadığını kontrol eder."""
    if not tokens:
        return False
    res, err = safe_eval_math("".join(tokens))
    return res is not None and err is None


def decode_best_formula(probs_list: List[np.ndarray]) -> List[int]:
    """
    Bağlam duyarlı Beam Search çözücü:
    - Ham en yüksek olasılıklı (top-1) dizi zaten geçerliyse doğrudan onu seçer.
    - Geçersizse (ör. '(' yerine '1' veya '×' yerine '4' okunması) top-3 adaylar
      arasından makul olasılıklı ve matematiksel olarak geçerli en iyi ifadeyi bulur.
    - Kullanıcı yazmayı henüz bitirmemişse (ör. '12 +') yüksek güvenli operatörü bozmaz.
    """
    n = len(probs_list)
    raw_ids = [int(np.argmax(p)) for p in probs_list]
    raw_tokens = [MATH_CLASSES[i] for i in raw_ids]

    if n == 0 or _is_valid_math_tokens(raw_tokens):
        return raw_ids

    # Kullanıcı henüz son karakter olarak yüksek güvenli bir operatör veya '(' yazdıysa zorlama
    last_id = raw_ids[-1]
    if MATH_CLASSES[last_id] in (BINARY_OPS | {"("}) and probs_list[-1][last_id] >= 0.72:
        return raw_ids

    # Beam Search (her konumda en iyi 3 aday)
    top_k = 3
    beam_width = 24
    beams: List[Tuple[float, List[int]]] = [(0.0, [])]

    for pos in range(n):
        p = probs_list[pos]
        top_indices = np.argsort(p)[::-1][:top_k]
        next_beams: List[Tuple[float, List[int]]] = []
        for score, seq in beams:
            for idx in top_indices:
                prob = float(p[idx])
                # Çok düşük olasılıklı alternatifleri (halüsinasyonları) ele
                if idx != raw_ids[pos] and prob < 0.08:
                    continue
                next_beams.append((score + math.log(max(prob, 1e-6)), seq + [int(idx)]))
        next_beams.sort(key=lambda x: x[0], reverse=True)
        beams = next_beams[:beam_width]

    raw_score = sum(math.log(max(float(probs_list[i][raw_ids[i]]), 1e-6)) for i in range(n))

    for score, seq in beams:
        tokens = [MATH_CLASSES[i] for i in seq]
        if _is_valid_math_tokens(tokens):
            # Sadece makul bir olasılık farkı varsa düzeltmeyi kabul et
            if raw_score - score <= 2.6:
                return seq
            break

    return raw_ids


def safe_eval_math(expr_display: str) -> Tuple[Optional[str], Optional[str]]:
    """AST tabanlı güvenli matematiksel ifade çözücü."""
    if not expr_display.strip():
        return None, "İfade boş."

    py_expr = expr_display.replace("×", "*").replace("÷", "/")
    # Örtük çarpma desteği: 2(3+4) -> 2*(3+4), )( -> )*(
    fixed = []
    for i, ch in enumerate(py_expr):
        if i > 0:
            prev = py_expr[i - 1]
            if (prev.isdigit() or prev == ")") and ch == "(":
                fixed.append("*")
            elif prev == ")" and ch.isdigit():
                fixed.append("*")
        fixed.append(ch)
    py_expr = "".join(fixed)

    try:
        tree = ast.parse(py_expr, mode="eval")
    except SyntaxError:
        return None, "Formül sözdizimi eksik veya geçersiz (ör. operatör sonrası sayı ekleyin)."

    def _eval(node):
        if isinstance(node, ast.Expression):
            return _eval(node.body)
        if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
            return float(node.value)
        if isinstance(node, ast.BinOp) and type(node.op) in SAFE_BIN_OPS:
            left = _eval(node.left)
            right = _eval(node.right)
            if isinstance(node.op, ast.Div) and abs(right) < 1e-12:
                raise ZeroDivisionError("Sıfıra bölme tanımsızdır.")
            return SAFE_BIN_OPS[type(node.op)](left, right)
        if isinstance(node, ast.UnaryOp) and type(node.op) in SAFE_UNARY_OPS:
            return SAFE_UNARY_OPS[type(node.op)](_eval(node.operand))
        raise ValueError("Desteklenmeyen ifade.")

    try:
        val = _eval(tree)
        if abs(val - round(val)) < 1e-9:
            return str(int(round(val))), None
        return f"{val:.4f}".rstrip("0").rstrip("."), None
    except ZeroDivisionError as exc:
        return None, str(exc)
    except Exception:
        return None, "Formül hesaplanamadı."


def format_expression(tokens: List[str]) -> str:
    """Token listesinden okunaklı matematik ifadesi oluşturur."""
    parts = []
    for tok in tokens:
        if tok in BINARY_OPS:
            parts.append(f" {tok} ")
        else:
            parts.append(tok)
    return "".join(parts).strip()


def _augment_batch(batch: torch.Tensor) -> torch.Tensor:
    """Eğitim sırasında hafif döndürme, ölçekleme ve kaydırma (Data Augmentation) uygular."""
    aug = []
    for img in batch:
        if random.random() < 0.75:
            angle = random.uniform(-11.0, 11.0)
            tx = random.randint(-2, 2)
            ty = random.randint(-2, 2)
            scale = random.uniform(0.88, 1.12)
            shear = random.uniform(-6.0, 6.0)
            img = TF.affine(img, angle=angle, translate=[tx, ty], scale=scale, shear=[shear, 0.0], fill=0.0)
        aug.append(img)
    return torch.stack(aug, dim=0)


class MathFormulaManager:
    """16 sınıflı matematik CNN modeli ve çoklu karakter formül çözücüsü."""

    def __init__(self):
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model = MathCNN(NUM_MATH_CLASSES).to(self.device)
        self.is_trained = False
        self.history: List[Dict] = []
        self._load_saved()

    def _load_saved(self):
        if os.path.exists(MATH_MODEL_PATH):
            try:
                state = torch.load(MATH_MODEL_PATH, map_location=self.device, weights_only=True)
                self.model.load_state_dict(state)
                self.model.eval()
                self.is_trained = True
            except Exception:
                self.is_trained = False
        if os.path.exists(MATH_HISTORY_PATH):
            try:
                with open(MATH_HISTORY_PATH, "r", encoding="utf-8") as f:
                    self.history = json.load(f)
            except Exception:
                self.history = []

    def get_symbol_samples(self) -> List[Dict]:
        """Her operatör için örnek 28x28 veri seti önizlemesi döndürür."""
        samples = []
        for sym in ["+", "-", "×", "÷", "(", ")"]:
            arr = generate_synthetic_symbol(sym)
            samples.append({
                "symbol": sym,
                "image": pil_to_base64(Image.fromarray(arr, mode="L")),
            })
        return samples

    def _build_datasets(self, per_digit: int = 2600, per_symbol: int = 2400):
        mnist_train = datasets.MNIST(root=DATA_DIR, train=True, download=True)
        mnist_test = datasets.MNIST(root=DATA_DIR, train=False, download=True)

        train_imgs = []
        train_labels = []
        test_imgs = []
        test_labels = []

        # 0-9 rakamları (gerçek MNIST)
        t_data = mnist_train.data.numpy()
        t_targets = mnist_train.targets.numpy()
        for d in range(10):
            idxs = np.where(t_targets == d)[0]
            chosen = np.random.choice(idxs, size=min(per_digit, len(idxs)), replace=False)
            train_imgs.append(t_data[chosen])
            train_labels.append(np.full(len(chosen), d, dtype=np.int64))

        v_data = mnist_test.data.numpy()
        v_targets = mnist_test.targets.numpy()
        for d in range(10):
            idxs = np.where(v_targets == d)[0]
            chosen = np.random.choice(idxs, size=min(350, len(idxs)), replace=False)
            test_imgs.append(v_data[chosen])
            test_labels.append(np.full(len(chosen), d, dtype=np.int64))

        # 6 matematik sembolü (gelişmiş sentetik el yazısı)
        for cls_idx, sym in enumerate(MATH_CLASSES[10:], start=10):
            gen_train = np.stack([generate_synthetic_symbol(sym) for _ in range(per_symbol)])
            gen_test = np.stack([generate_synthetic_symbol(sym) for _ in range(350)])
            train_imgs.append(gen_train)
            train_labels.append(np.full(per_symbol, cls_idx, dtype=np.int64))
            test_imgs.append(gen_test)
            test_labels.append(np.full(350, cls_idx, dtype=np.int64))

        x_train = np.concatenate(train_imgs, axis=0).astype(np.float32) / 255.0
        y_train = np.concatenate(train_labels, axis=0)
        x_test = np.concatenate(test_imgs, axis=0).astype(np.float32) / 255.0
        y_test = np.concatenate(test_labels, axis=0)

        # Normalizasyonu augmentation sonrası uygulayabilmek için [0, 1] aralığında tut
        x_train = torch.from_numpy(x_train).unsqueeze(1)
        y_train = torch.from_numpy(y_train)
        x_test = (torch.from_numpy(x_test).unsqueeze(1) - MNIST_MEAN) / MNIST_STD
        y_test = torch.from_numpy(y_test)

        return TensorDataset(x_train, y_train), TensorDataset(x_test, y_test)

    def train_stream(self, epochs: int = 6) -> Generator[Dict, None, None]:
        epochs = max(1, min(epochs, 10))
        yield {"type": "status", "message": "Gelişmiş 16 sınıflı matematik veri seti (MNIST + Operatörler) hazırlanıyor..."}
        train_ds, test_ds = self._build_datasets()
        train_loader = DataLoader(train_ds, batch_size=128, shuffle=True)
        test_loader = DataLoader(test_ds, batch_size=256, shuffle=False)

        self.model = MathCNN(NUM_MATH_CLASSES).to(self.device)
        optimizer = torch.optim.AdamW(self.model.parameters(), lr=0.0015, weight_decay=1e-4)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
        criterion = nn.CrossEntropyLoss(label_smoothing=0.04)
        self.history = []

        for epoch in range(1, epochs + 1):
            t0 = time.time()
            self.model.train()
            correct = 0
            total = 0
            loss_sum = 0.0
            for data, target in train_loader:
                data = _augment_batch(data)
                data = (data - MNIST_MEAN) / MNIST_STD
                data, target = data.to(self.device), target.to(self.device)
                optimizer.zero_grad()
                out = self.model(data)
                loss = criterion(out, target)
                loss.backward()
                optimizer.step()
                loss_sum += loss.item() * data.size(0)
                correct += (out.argmax(dim=1) == target).sum().item()
                total += data.size(0)

            scheduler.step()
            train_acc = round(correct / total * 100.0, 2)
            train_loss = round(loss_sum / total, 4)

            self.model.eval()
            t_correct = 0
            t_total = 0
            with torch.no_grad():
                for data, target in test_loader:
                    data, target = data.to(self.device), target.to(self.device)
                    out = self.model(data)
                    t_correct += (out.argmax(dim=1) == target).sum().item()
                    t_total += data.size(0)

            test_acc = round(t_correct / t_total * 100.0, 2)
            rec = {
                "epoch": epoch,
                "epochs": epochs,
                "train_loss": train_loss,
                "train_acc": train_acc,
                "test_acc": test_acc,
                "duration": round(time.time() - t0, 2),
            }
            self.history.append(rec)
            yield {"type": "epoch_end", **rec}

        torch.save(self.model.state_dict(), MATH_MODEL_PATH)
        with open(MATH_HISTORY_PATH, "w", encoding="utf-8") as f:
            json.dump(self.history, f, ensure_ascii=False, indent=2)
        self.is_trained = True

        yield {
            "type": "done",
            "history": self.history,
            "best_test_acc": max(h["test_acc"] for h in self.history),
        }

    def solve_formula_image(self, image_data_url: str) -> Dict:
        if not self.is_trained:
            raise RuntimeError("16 sınıflı matematik modeli henüz eğitilmedi. Sağdaki butondan eğitebilirsiniz.")

        if "," in image_data_url:
            image_data_url = image_data_url.split(",", 1)[1]
        raw_bytes = base64.b64decode(image_data_url)
        rgba = Image.open(io.BytesIO(raw_bytes)).convert("RGBA")
        white_bg = Image.new("RGBA", rgba.size, (255, 255, 255, 255))
        rgb = Image.alpha_composite(white_bg, rgba).convert("RGB")

        rgb_arr = np.array(rgb, dtype=np.float32)
        dist = np.sqrt(np.sum((255.0 - rgb_arr) ** 2, axis=2))
        bw = np.clip(dist * 1.45, 0, 255)
        bw[bw < 18] = 0
        bw_uint8 = bw.astype(np.uint8)

        seg_infos = find_character_components(bw_uint8)
        if not seg_infos:
            return {"empty": True, "message": "Kanvas boş. Örnek: 12 + 5 yazın."}

        crops_28 = []
        for seg in seg_infos:
            x0, y0, x1, y1 = seg["bbox"]
            # Sadece bu karaktere ait pikselleri al (komşu karakter sızmasını engelle)
            sub_bw = bw_uint8[y0:y1 + 1, x0:x1 + 1]
            masked_crop = np.where(seg["mask"], sub_bw, 0).astype(np.uint8)
            crops_28.append(normalize_crop_to_28x28(masked_crop))

        batch_arr = np.stack(crops_28, axis=0).astype(np.float32) / 255.0
        batch_tensor = (torch.from_numpy(batch_arr).unsqueeze(1) - MNIST_MEAN) / MNIST_STD
        batch_tensor = batch_tensor.to(self.device)

        self.model.eval()
        with torch.no_grad():
            logits = self.model(batch_tensor)
            raw_probs = F.softmax(logits, dim=1).cpu().numpy()

        # Geometrik kalibrasyon + bağlam duyarlı Beam Search çözümü
        calibrated_probs = [
            apply_geometric_priors(raw_probs[i], seg_infos[i])
            for i in range(len(seg_infos))
        ]
        chosen_ids = decode_best_formula(calibrated_probs)

        segments = []
        tokens = []
        annotated = rgb.copy()
        draw = ImageDraw.Draw(annotated)

        for i, seg in enumerate(seg_infos):
            x0, y0, x1, y1 = seg["bbox"]
            probs_i = calibrated_probs[i]
            cls_id = chosen_ids[i]
            sym = MATH_CLASSES[cls_id]
            conf = round(float(probs_i[cls_id] * 100.0), 1)
            tokens.append(sym)

            top3_idx = np.argsort(probs_i)[::-1][:3]
            alternatives = [
                {"symbol": MATH_CLASSES[int(k)], "confidence": round(float(probs_i[int(k)] * 100.0), 1)}
                for k in top3_idx
            ]

            segments.append({
                "symbol": sym,
                "confidence": conf,
                "alternatives": alternatives,
                "image": pil_to_base64(Image.fromarray(crops_28[i], mode="L")),
                "bbox": {"x": x0, "y": y0, "w": x1 - x0 + 1, "h": y1 - y0 + 1},
            })
            color = (16, 185, 129) if sym.isdigit() else (99, 102, 241)
            draw.rectangle([x0 - 3, y0 - 3, x1 + 3, y1 + 3], outline=color, width=2)

        expression = format_expression(tokens)
        result, error_msg = safe_eval_math("".join(tokens))

        return {
            "empty": False,
            "segments": segments,
            "expression": expression,
            "result": result,
            "error_msg": error_msg,
            "annotated_image": pil_to_base64(annotated),
        }
