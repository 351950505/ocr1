# -*- coding: utf-8 -*-
"""
scan_ocr.py —— 扫描版 PDF 的文字识别（PP-OCRv5 + Tesseract 双引擎），在本机原生运行。

用法：
    python scan_ocr.py 文件1.pdf 文件2.pdf ...      识别没有文字层的页，生成 文件1.ocr.json ……
    python scan_ocr.py --all 文件.pdf               连有文字层的页也一起识别
    python scan_ocr.py --check                       检查环境（模型、库、Tesseract 是否就绪）
    python scan_ocr.py --serve --open                启动本机服务并打开网页：在网页里直接丢 PDF，网页自动调用本程序识别

生成的 .ocr.json 和 PDF 一起拖进「PDF 转 Excel」网页工具，网页会用里面的识别结果，
不再在浏览器里慢慢识别；两个引擎的逐处对照、条码校验位和金额验算裁决，仍由网页工具负责并写在结果最上面。

这个脚本只做两件事：把页面画成 300 DPI 的图片；让两个引擎各读一遍，原样记下各自读到的字和位置。
它自己不改任何读到的内容，也不判断谁对谁错。
"""
import os
import sys
import re
import json
import time
import shutil
import tempfile
import hashlib
import threading
from collections import deque, OrderedDict
from concurrent.futures import ThreadPoolExecutor

HERE = os.path.dirname(os.path.abspath(__file__))
MODELS = os.path.join(HERE, "models")
RAPIDOCR_RUNTIME = os.path.join(HERE, "rapidocr-runtime")
TESSDATA = os.path.join(HERE, "tessdata")
DPI = 300
DET_LONG_SIDE = 1280
PACK_VERSION = 1
API_VERSION = 3
PP_STRUCTURE_RUNTIME = os.path.join(HERE, "ppstructure-runtime")
PP_STRUCTURE_WORKER = os.path.join(HERE, "pp_structure_worker.py")

_render_cache = OrderedDict()
_render_cache_lock = threading.Lock()
_RENDER_CACHE_MAX = 24


def _get_desktop_dir():
    if os.name == "nt":
        try:
            import ctypes
            buf = ctypes.create_unicode_buffer(260)
            # CSIDL_DESKTOPDIRECTORY = 0x0010 (兼容 OneDrive\Desktop 重定向)
            if ctypes.windll.shell32.SHGetFolderPathW(None, 0x0010, None, 0, buf) == 0 and buf.value:
                if os.path.isdir(buf.value):
                    return buf.value
        except Exception:
            pass
    d = os.path.join(os.path.expanduser("~"), "Desktop")
    return d if os.path.isdir(d) else HERE

LATIN_EXTRA = set("àáâèéêìíîòóôùúûÀÈÉÌÒÙçÇ°€£§²³½ªº«»’‘“”–—•·×±®©™µ")
ZH_PUNCT = set("，。、；：？！（）【】《》“”‘’…—·％＋－＝／＜＞￥")


def log(*a):
    text = " ".join(str(x) for x in a)
    stream = getattr(sys, "stdout", None)
    if stream is not None:
        try:
            print(text, file=stream, flush=True)
            return
        except Exception:
            pass
    try:
        with open(os.path.join(HERE, "scan_ocr.log"), "a", encoding="utf-8") as f:
            f.write(text + "\n")
    except Exception:
        pass


# ------------------------------------------------------------------ PP-OCRv5
def _is_gb2312_hanzi(ch):
    try:
        b = ch.encode("gb2312")
    except Exception:
        return False
    return len(b) == 2 and 0xB0 <= b[0] <= 0xF7



def deskew_gray(gray):
    """用 4 倍下采样投影方差快速检测微小倾斜（±4°），仅在偏斜 >= 0.4° 时旋转纠偏。"""
    import numpy as np
    from PIL import Image
    H, W = gray.shape
    thr = min(200, max(120, int(np.percentile(gray[::4, ::4], 92)) - 35))
    d4 = (gray[::4, ::4] < thr).astype(np.uint8) * 255
    im4 = Image.fromarray(d4)
    best_a, best_v = 0.0, float(np.var(d4.sum(axis=1)))
    for a in (-4.0, -3.5, -3.0, -2.5, -2.0, -1.5, -1.0, -0.5, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0):
        r = np.asarray(im4.rotate(a, resample=Image.BILINEAR, fillcolor=0))
        v = float(np.var(r.sum(axis=1)))
        if v > best_v:
            best_v, best_a = v, a
    if abs(best_a) >= 0.4:
        for da in (-0.3, -0.15, 0.15, 0.3):
            a = best_a + da
            r = np.asarray(im4.rotate(a, resample=Image.BILINEAR, fillcolor=0))
            v = float(np.var(r.sum(axis=1)))
            if v > best_v:
                best_v, best_a = v, a
    if abs(best_a) < 0.4:
        return gray, 0.0
    bg_val = int(np.percentile(gray[::4, ::4], 95))
    rot = Image.fromarray(gray).rotate(best_a, resample=Image.BICUBIC, fillcolor=bg_val)
    return np.asarray(rot), best_a


def detect_table_and_clean(gray):
    """用纯 numpy 轻量检测横竖表格线：擦除框线（保留交叉笔画）并提取主表格单元格。"""
    import numpy as np
    H, W = gray.shape
    thr = min(200, max(120, int(np.percentile(gray[::4, ::4], 92)) - 35))
    # 2x 下采样检测长横线/竖线，速度提升 4 倍且几乎不占 CPU
    g2 = gray[::2, ::2]
    d2 = g2 < thr
    h2, w2 = d2.shape

    lh = max(40, w2 // 12)
    cs_h = np.cumsum(d2.astype(np.int32), axis=1)
    cs_h = np.pad(cs_h, ((0, 0), (1, 0)), mode="constant")
    run_h = (cs_h[:, lh:] - cs_h[:, :-lh]) >= int(lh * 0.90)
    h_rows = np.where(run_h.any(axis=1))[0]

    lv = max(30, h2 // 16)
    cs_v = np.cumsum(d2.astype(np.int32), axis=0)
    cs_v = np.pad(cs_v, ((1, 0), (0, 0)), mode="constant")
    run_v = (cs_v[lv:, :] - cs_v[:-lv, :]) >= int(lv * 0.90)
    v_cols = np.where(run_v.any(axis=0))[0]

    def _group_idx(idx):
        if len(idx) == 0:
            return []
        groups = []
        s = prev = int(idx[0])
        for v in idx[1:]:
            v = int(v)
            if v <= prev + 2:
                prev = v
            else:
                groups.append((s, prev))
                s = prev = v
        groups.append((s, prev))
        return groups

    h_groups = _group_idx(h_rows)
    v_groups = _group_idx(v_cols)
    if not h_groups and not v_groups:
        return gray, [], None, thr, [], []

    clean = gray.copy()
    bg_val = int(np.percentile(gray[::4, ::4], 95))
    dark = gray < thr

    h_centers = []
    for y0_2, y1_2 in h_groups:
        xs = np.where(run_h[y0_2:y1_2 + 1].any(axis=0))[0]
        if len(xs) == 0:
            continue
        x_start = max(0, int(xs[0]) * 2 - 2)
        x_end = min(W - 1, (int(xs[-1]) + lh) * 2 + 2)
        ye0, ye1 = max(0, y0_2 * 2 - 2), min(H - 1, y1_2 * 2 + 3)
        has_dark = dark[ye0:ye1 + 1, :].any(axis=0)
        above = dark[max(0, ye0 - 2)] if ye0 >= 2 else np.zeros(W, dtype=bool)
        below = dark[min(H - 1, ye1 + 2)] if ye1 + 2 < H else np.zeros(W, dtype=bool)
        keep_stroke = above & below
        seg = np.zeros(W, dtype=bool)
        seg[x_start:x_end + 1] = True
        erase_cols = seg & has_dark & (~keep_stroke)
        clean[ye0:ye1 + 1, erase_cols] = bg_val
        h_centers.append(((ye0 + ye1) // 2, x_start, x_end))

    v_centers = []
    for x0_2, x1_2 in v_groups:
        ys = np.where(run_v[:, x0_2:x1_2 + 1].any(axis=1))[0]
        if len(ys) == 0:
            continue
        y_start = max(0, int(ys[0]) * 2 - 2)
        y_end = min(H - 1, (int(ys[-1]) + lv) * 2 + 2)
        xe0, xe1 = max(0, x0_2 * 2 - 2), min(W - 1, x1_2 * 2 + 3)
        has_dark = dark[:, xe0:xe1 + 1].any(axis=1)
        left = dark[:, max(0, xe0 - 2)] if xe0 >= 2 else np.zeros(H, dtype=bool)
        right = dark[:, min(W - 1, xe1 + 2)] if xe1 + 2 < W else np.zeros(H, dtype=bool)
        keep_stroke = left & right
        seg = np.zeros(H, dtype=bool)
        seg[y_start:y_end + 1] = True
        erase_rows = seg & has_dark & (~keep_stroke)
        clean[erase_rows, xe0:xe1 + 1] = bg_val
        v_centers.append(((xe0 + xe1) // 2, y_start, y_end))

    cells = []
    table_box = None
    if len(h_centers) >= 4 and len(v_centers) >= 3:
        v_spans = sorted(v_centers, key=lambda v: v[2] - v[1], reverse=True)
        max_vh = v_spans[0][2] - v_spans[0][1]
        main_vs = sorted([v for v in v_centers if (v[2] - v[1]) >= max(lv * 2, max_vh * 0.55)], key=lambda v: v[0])
        if len(main_vs) >= 4:
            tx0, tx1 = main_vs[0][0], main_vs[-1][0]
            ty0 = min(v[1] for v in main_vs)
            ty1 = max(v[2] for v in main_vs)
            main_hs = sorted(
                [h for h in h_centers if h[0] >= ty0 - 10 and h[0] <= ty1 + 10 and (h[2] - h[1]) >= (tx1 - tx0) * 0.5],
                key=lambda h: h[0]
            )
            row_heights = [main_hs[r + 1][0] - main_hs[r][0] for r in range(len(main_hs) - 1)]
            med_rh = sorted(row_heights)[len(row_heights) // 2] if row_heights else H
            if len(main_hs) >= 5 and med_rh < H * 0.12:
                ys = [h[0] for h in main_hs]
                xs = [v[0] for v in main_vs]
                table_box = (tx0, ys[0], tx1, ys[-1])
                for r in range(len(ys) - 1):
                    cy0, cy1 = ys[r] + 3, ys[r + 1] - 3
                    if cy1 - cy0 < 12:
                        continue
                    for c in range(len(xs) - 1):
                        cx0, cx1 = xs[c] + 3, xs[c + 1] - 3
                        if cx1 - cx0 < 12:
                            continue
                        sub = clean[cy0:cy1, cx0:cx1]
                        if sub.min() < thr:
                            cells.append((cx0, cy0, cx1, cy1))
    col_xs = [v[0] for v in main_vs] if table_box else []
    row_ys = [h[0] for h in main_hs] if table_box else []
    return clean, cells, table_box, thr, col_xs, row_ys


class PPOcr:
    """PP-OCRv5 mobile（检测 + 识别），识别字典只放行：英语/数字/符号、意大利语带重音字母、GB2312 简体汉字、常用中文标点。"""

    def __init__(self, threads):
        import numpy as np
        import onnxruntime as ort
        self.np = np
        so = ort.SessionOptions()
        so.intra_op_num_threads = max(1, threads)
        det_srv = os.path.join(MODELS, "PP-OCRv5_server_det_infer.onnx")
        rec_srv = os.path.join(MODELS, "PP-OCRv5_server_rec_infer.onnx")
        det = det_srv if os.path.isfile(det_srv) else os.path.join(MODELS, "PP-OCRv5_mobile_det_infer.onnx")
        rec = rec_srv if os.path.isfile(rec_srv) else os.path.join(MODELS, "PP-OCRv5_mobile_rec_infer.onnx")
        self.model_tag = "%s + %s" % (
            "server_det" if det == det_srv else "mobile_det",
            "server_rec" if rec == rec_srv else "mobile_rec",
        )
        self.det = ort.InferenceSession(det, so, providers=["CPUExecutionProvider"])
        self.rec = ort.InferenceSession(rec, so, providers=["CPUExecutionProvider"])
        lines = open(os.path.join(MODELS, "ppocrv5_dict.txt"), encoding="utf-8").read().split("\n")
        if lines and lines[-1] == "":
            lines.pop()
        self.chars = ["<blank>"] + lines + [" "]
        n = len(self.chars)
        allowed = []
        for i in range(1, n - 1):
            ch = self.chars[i]
            if len(ch) != 1:
                continue
            o = ord(ch)
            if 0x21 <= o <= 0x7E or ch in LATIN_EXTRA or ch in ZH_PUNCT or _is_gb2312_hanzi(ch):
                allowed.append(i)
        self.allowed = np.array([0] + allowed + [n - 1], dtype=np.int64)
        mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)
        std = np.array([0.229, 0.224, 0.225], dtype=np.float32)
        self._det_scale = (1.0 / (255.0 * std)).astype(np.float32)
        self._det_shift = (mean / std).astype(np.float32)
        self._batch_ok = True

    def _detect(self, img, long_side=DET_LONG_SIDE):
        np = self.np
        from PIL import Image
        w, h = img.size
        s = long_side / max(w, h)
        nw = max(32, int(round(w * s / 32)) * 32)
        nh = max(32, int(round(h * s / 32)) * 32)
        a = np.array(img.resize((nw, nh), Image.BILINEAR), dtype=np.float32)
        a *= self._det_scale
        a -= self._det_shift
        pm = self.det.run(None, {"x": np.ascontiguousarray(a.transpose(2, 0, 1)[None])})[0][0, 0]
        return pm, nw, nh

    def _boxes(self, pm, thr=0.3, box_thr=0.6, unclip=1.5):
        np = self.np
        mask = pm > thr
        H, W = mask.shape
        mask_l = mask.tolist()
        pm_l = pm.tolist()
        seen_l = [[False] * W for _ in range(H)]
        out = []
        ys, xs = np.nonzero(mask)
        for y0, x0 in zip(ys.tolist(), xs.tolist()):
            if seen_l[y0][x0]:
                continue
            q = deque([(y0, x0)])
            seen_l[y0][x0] = True
            ymin = ymax = y0
            xmin = xmax = x0
            cnt = 0
            psum = 0.0
            while q:
                y, x = q.popleft()
                cnt += 1
                psum += pm_l[y][x]
                if y < ymin:
                    ymin = y
                elif y > ymax:
                    ymax = y
                if x < xmin:
                    xmin = x
                elif x > xmax:
                    xmax = x
                if y + 1 < H and mask_l[y + 1][x] and not seen_l[y + 1][x]:
                    seen_l[y + 1][x] = True
                    q.append((y + 1, x))
                if y > 0 and mask_l[y - 1][x] and not seen_l[y - 1][x]:
                    seen_l[y - 1][x] = True
                    q.append((y - 1, x))
                if x + 1 < W and mask_l[y][x + 1] and not seen_l[y][x + 1]:
                    seen_l[y][x + 1] = True
                    q.append((y, x + 1))
                if x > 0 and mask_l[y][x - 1] and not seen_l[y][x - 1]:
                    seen_l[y][x - 1] = True
                    q.append((y, x - 1))
            if cnt < 10:
                continue
            w, h = xmax - xmin + 1, ymax - ymin + 1
            if min(w, h) < 3 or (psum / cnt) < box_thr:
                continue
            d = (w * h * unclip) / (2 * (w + h))
            out.append((max(0, xmin - d), max(0, ymin - d), min(W, xmax + 1 + d), min(H, ymax + 1 + d)))
        return out

    def _decode(self, lg):
        sub = lg[:, self.allowed]
        k = sub.argmax(1)
        idx = self.allowed[k]
        pr = sub[range(len(k)), k]
        text, conf, prev = [], [], -1
        for i, c in enumerate(idx):
            if c != 0 and c != prev:
                text.append(self.chars[c])
                conf.append(float(pr[i]))
            prev = c
        return "".join(text), (sum(conf) / len(conf) if conf else 0.0)

    def _recognize(self, crop):
        np = self.np
        from PIL import Image
        w, h = crop.size
        nw = max(8, min(int(np.ceil(48 * w / h)), 3200))
        a = np.array(crop.resize((nw, 48), Image.BILINEAR), dtype=np.float32)
        a *= (2.0 / 255.0)
        a -= 1.0
        lg = self.rec.run(None, {"x": np.ascontiguousarray(a.transpose(2, 0, 1)[None])})[0][0]
        return self._decode(lg)

    def _recognize_batch(self, items):
        """按宽度分桶批量识别（最多 16 条一批），显著减少 ONNX 调用开销；若模型不支持动态 batch 自动回退单条。"""
        if not items:
            return []
        if not self._batch_ok or len(items) == 1:
            return [(box, *self._recognize(crop)) for box, crop, _ in items]
        np = self.np
        from PIL import Image
        ordered = sorted(range(len(items)), key=lambda i: items[i][2])
        results = [None] * len(items)
        pos = 0
        while pos < len(ordered):
            base_nw = items[ordered[pos]][2]
            grp = [ordered[pos]]
            pos += 1
            while pos < len(ordered) and len(grp) < 16:
                nw_i = items[ordered[pos]][2]
                if nw_i > base_nw * 1.4 and nw_i - base_nw > 64:
                    break
                grp.append(ordered[pos])
                pos += 1
            max_w = items[grp[-1]][2]
            batch = np.zeros((len(grp), 3, 48, max_w), dtype=np.float32)
            for bi, idx in enumerate(grp):
                _, crop, nw = items[idx]
                a = np.array(crop.resize((nw, 48), Image.BILINEAR), dtype=np.float32)
                a *= (2.0 / 255.0)
                a -= 1.0
                batch[bi, :, :, :nw] = a.transpose(2, 0, 1)
            try:
                lgs = self.rec.run(None, {"x": batch})[0]
            except Exception:
                self._batch_ok = False
                for idx in ordered[pos - len(grp):]:
                    box, crop, _ = items[idx]
                    results[idx] = (box, *self._recognize(crop))
                continue
            T = lgs.shape[1]
            for bi, idx in enumerate(grp):
                box, _, nw = items[idx]
                valid_t = max(1, int(np.ceil(T * nw / max_w)))
                text, conf = self._decode(lgs[bi, :valid_t])
                results[idx] = (box, text, conf)
        return results

    def run(self, img, long_side=DET_LONG_SIDE):
        """返回 [{x0,y0,x1,y1,text,conf}]，坐标是传入图片的像素。"""
        pm, nw, nh = self._detect(img, long_side=long_side)
        sx, sy = img.size[0] / nw, img.size[1] / nh
        items = []
        for x0, y0, x1, y1 in self._boxes(pm):
            X0, Y0, X1, Y1 = int(x0 * sx), int(y0 * sy), int(x1 * sx), int(y1 * sy)
            if X1 - X0 < 2 or Y1 - Y0 < 2:
                continue
            crop = img.crop((X0, Y0, X1, Y1))
            w, h = crop.size
            cnw = max(8, min(int(self.np.ceil(48 * w / h)), 3200))
            items.append(((X0, Y0, X1, Y1), crop, cnw))
        lines = []
        for (X0, Y0, X1, Y1), text, conf in self._recognize_batch(items):
            if text.strip():
                lines.append({"x0": X0, "y0": Y0, "x1": X1, "y1": Y1, "text": text, "conf": round(conf, 4)})
        return lines


    def run_with_table(self, rgb, gray_clean, cells, table_box, thr, long_side=DET_LONG_SIDE):
        """表内按单元格切分文本行并批量识别（免检测），表外区域走常规检测识别。"""
        if not cells or not table_box:
            return self.run(rgb, long_side=long_side)
        np = self.np
        lines = []
        W, H = rgb.size
        tx0, ty0, tx1, ty1 = table_box
        # 表外区域（表头上方、页脚下方）仍走常规 det+rec
        if ty0 > 24:
            for ln in self.run(rgb.crop((0, 0, W, min(H, ty0 + 4))), long_side=long_side):
                lines.append(ln)
        if ty1 < H - 24:
            y_off = max(0, ty1 - 4)
            for ln in self.run(rgb.crop((0, y_off, W, H)), long_side=long_side):
                ln["y0"] += y_off
                ln["y1"] += y_off
                lines.append(ln)
        # 表内：按非空单元格切出紧凑文本行，统一进 _recognize_batch
        items = []
        for cx0, cy0, cx1, cy1 in cells:
            if (cx1 - cx0) > W * 0.45 or (cy1 - cy0) > H * 0.20:
                for ln in self.run(rgb.crop((cx0, cy0, cx1, cy1)), long_side=long_side):
                    ln["x0"] += cx0; ln["x1"] += cx0
                    ln["y0"] += cy0; ln["y1"] += cy0
                    lines.append(ln)
                continue
            sub = gray_clean[cy0:cy1, cx0:cx1] < thr
            row_has = sub.any(axis=1)
            ys = np.where(row_has)[0]
            if len(ys) == 0:
                continue
            # 切分同一格内的多行文字（垂直间隔 >= 3px）
            bands = []
            s = prev = int(ys[0])
            for v in ys[1:]:
                v = int(v)
                if v <= prev + 3:
                    prev = v
                else:
                    bands.append((s, prev))
                    s = prev = v
            bands.append((s, prev))
            for by0, by1 in bands:
                if by1 - by0 < 4:
                    continue
                xs = np.where(sub[by0:by1 + 1, :].any(axis=0))[0]
                if len(xs) == 0:
                    continue
                lx0 = max(0, cx0 + int(xs[0]) - 3)
                lx1 = min(W, cx0 + int(xs[-1]) + 4)
                ly0 = max(0, cy0 + by0 - 2)
                ly1 = min(H, cy0 + by1 + 3)
                if lx1 - lx0 < 4 or ly1 - ly0 < 6:
                    continue
                crop = rgb.crop((lx0, ly0, lx1, ly1))
                cw, ch = crop.size
                cnw = max(8, min(int(np.ceil(48 * cw / ch)), 3200))
                items.append(((lx0, ly0, lx1, ly1), crop, cnw))
        for (X0, Y0, X1, Y1), text, conf in self._recognize_batch(items):
            if text.strip():
                lines.append({"x0": X0, "y0": Y0, "x1": X1, "y1": Y1, "text": text, "conf": round(conf, 4)})
        return lines


def rapidocr_is_installed():
    return os.path.isdir(os.path.join(RAPIDOCR_RUNTIME, "rapidocr_onnxruntime"))


class RapidOcr:
    """RapidOCR ONNX Runtime adapter with the same line format as PPOcr."""

    model_tag = "RapidOCR ONNX Runtime"

    def __init__(self, threads=2):
        if not rapidocr_is_installed():
            raise RuntimeError("RapidOCR 未安装，请运行 setup\\install-rapidocr.bat")
        import numpy as np
        sys.path.insert(0, RAPIDOCR_RUNTIME)
        from rapidocr_onnxruntime import RapidOCR
        self.np = np
        self.engine = RapidOCR()

    def run(self, img, long_side=DET_LONG_SIDE):
        from PIL import Image
        original_w, original_h = img.size
        scale = min(1.0, float(long_side) / max(original_w, original_h))
        if scale < 1.0:
            work = img.resize((max(32, int(original_w * scale)), max(32, int(original_h * scale))), Image.BILINEAR)
        else:
            work = img
        arr = self.np.asarray(work)[:, :, ::-1].copy()
        result, _ = self.engine(arr)
        if work is not img:
            work.close()
        if not result:
            return []
        inv = 1.0 / scale
        lines = []
        for item in result:
            if not isinstance(item, (list, tuple)) or len(item) < 3:
                continue
            points, text, conf = item[0], str(item[1] or "").strip(), item[2]
            if not text or not isinstance(points, (list, tuple)) or not points:
                continue
            coords = []
            for point in points:
                if isinstance(point, (list, tuple)) and len(point) >= 2:
                    try:
                        coords.append((float(point[0]) * inv, float(point[1]) * inv))
                    except (TypeError, ValueError):
                        pass
            if not coords:
                continue
            try:
                score = float(conf)
            except (TypeError, ValueError):
                score = 0.0
            lines.append({
                "x0": max(0.0, min(p[0] for p in coords)),
                "y0": max(0.0, min(p[1] for p in coords)),
                "x1": min(float(original_w), max(p[0] for p in coords)),
                "y1": min(float(original_h), max(p[1] for p in coords)),
                "text": text,
                "conf": round(score, 4),
            })
        return lines

    def run_with_table(self, rgb, gray_clean, cells, table_box, thr, long_side=DET_LONG_SIDE):
        return self.run(rgb, long_side=long_side)

# ------------------------------------------------------------------ Tesseract（原生程序）
def find_tesseract():
    """依次找：包里的 tesseract 文件夹 → PATH → Windows 默认安装位置（Program Files 等）→ 注册表里记的安装目录。"""
    cands = [os.path.join(HERE, "tesseract", "tesseract.exe"), shutil.which("tesseract") or ""]
    for var in ("ProgramFiles", "ProgramW6432", "ProgramFiles(x86)"):
        base = os.environ.get(var)
        if base:
            cands.append(os.path.join(base, "Tesseract-OCR", "tesseract.exe"))
    la = os.environ.get("LOCALAPPDATA")
    if la:
        cands.append(os.path.join(la, "Programs", "Tesseract-OCR", "tesseract.exe"))
    cands += [r"C:\Program Files\Tesseract-OCR\tesseract.exe", r"C:\Program Files (x86)\Tesseract-OCR\tesseract.exe"]
    try:
        import winreg
        for root in (winreg.HKEY_LOCAL_MACHINE, winreg.HKEY_CURRENT_USER):
            for sub in (r"SOFTWARE\Tesseract-OCR", r"SOFTWARE\WOW6432Node\Tesseract-OCR"):
                try:
                    with winreg.OpenKey(root, sub) as k:
                        cands.append(os.path.join(winreg.QueryValueEx(k, "InstallDir")[0], "tesseract.exe"))
                except OSError:
                    pass
    except Exception:
        pass
    for p in cands:
        if p and os.path.isfile(p):
            return p
    return None


def _is_ascii(p):
    try:
        p.encode("ascii")
        return True
    except UnicodeEncodeError:
        return False


_ASCII_CACHE = {}


def ascii_dir(d, label):
    """tesseract.exe 对路径里的中文支持不稳（命令行参数按系统代码页转换），所以语言包、临时图片都尽量放在纯英文路径里。
    顺序：本来就是纯英文 → Windows 8.3 短路径 → 复制到 C:\\Users\\Public 或系统临时目录下的纯英文文件夹。"""
    if d in _ASCII_CACHE:
        return _ASCII_CACHE[d]
    out = d
    if not _is_ascii(d):
        out = None
        try:
            import ctypes
            buf = ctypes.create_unicode_buffer(1024)
            if ctypes.windll.kernel32.GetShortPathNameW(d, buf, 1024) and _is_ascii(buf.value):
                out = buf.value
        except Exception:
            out = None
        if out is None:
            for base in (os.environ.get("PUBLIC") or "", r"C:\Users\Public", tempfile.gettempdir()):
                if base and _is_ascii(base) and os.path.isdir(base):
                    dst = os.path.join(base, label)
                    try:
                        os.makedirs(dst, exist_ok=True)
                        for fn in os.listdir(d):
                            a, b = os.path.join(d, fn), os.path.join(dst, fn)
                            if os.path.isfile(a) and (not os.path.isfile(b) or os.path.getsize(a) != os.path.getsize(b)):
                                shutil.copyfile(a, b)
                        out = dst
                        break
                    except Exception:
                        out = None
            if out is None:
                out = d
    _ASCII_CACHE[d] = out
    return out


def tessdata_dir():
    return ascii_dir(TESSDATA, "scanocr_tessdata")


def safe_tmp_root():
    t = tempfile.gettempdir()
    if _is_ascii(t):
        return t
    for base in (os.environ.get("PUBLIC") or "", r"C:\Users\Public"):
        if base and _is_ascii(base) and os.path.isdir(base):
            return base
    return t


def _tess_env():
    env = dict(os.environ)
    env["OMP_THREAD_LIMIT"] = "1"
    env["TESSDATA_PREFIX"] = tessdata_dir()
    return env


_VER_CACHE = {}


def tess_version(exe):
    import subprocess
    if exe in _VER_CACHE:
        return _VER_CACHE[exe]
    try:
        r = subprocess.run([exe, "--version"], capture_output=True, text=True, timeout=30, env=_tess_env(),
                           creationflags=0x08004000 if os.name == "nt" else 0)
        v = (r.stdout or r.stderr).splitlines()[0].strip()
    except Exception as e:
        v = "无法运行：" + str(e)[:80]
    _VER_CACHE[exe] = v
    return v


def tess_langs(exe):
    """让 tesseract 自己报出它能用的语言（用我们的语言包文件夹）。"""
    import subprocess
    try:
        r = subprocess.run([exe, "--list-langs", "--tessdata-dir", tessdata_dir()], capture_output=True, text=True, timeout=30,
                           env=_tess_env(), creationflags=0x08004000 if os.name == "nt" else 0)
        return [x.strip() for x in (r.stdout or "").splitlines()[1:] if x.strip()]
    except Exception:
        return []


def parse_tsv(text):
    """把 tesseract 的 tsv 输出解析成词列表（只要词级，level == 5）。坐标是图片像素。"""
    words = []
    for ln in text.splitlines()[1:]:
        p = ln.split("\t")
        if len(p) < 12 or p[0] != "5":
            continue
        t = "\t".join(p[11:]).strip()
        if not t:
            continue
        try:
            left, top, w, h = int(p[6]), int(p[7]), int(p[8]), int(p[9])
            conf = float(p[10])
        except ValueError:
            continue
        words.append({"text": t, "x0": left, "y0": top, "x1": left + w, "y1": top + h, "conf": round(conf, 1)})
    return words


def run_tesseract(exe, png_path, langs, timeout=300):
    import subprocess
    def _try(img_path, psm):
        cmd = [exe, img_path, "stdout", "-l", langs, "--psm", psm, "--tessdata-dir", tessdata_dir(), "-c", "tessedit_create_tsv=1"]
        r = subprocess.run(cmd, capture_output=True, timeout=timeout, env=_tess_env(),
                           creationflags=0x08004000 if os.name == "nt" else 0)
        if r.returncode != 0:
            raise RuntimeError("tesseract 返回 %d：%s" % (r.returncode, r.stderr.decode("utf-8", "replace")[:200]))
        txt = r.stdout.decode("utf-8", "replace")
        if txt.strip() and not txt.lstrip().startswith("level\t"):
            raise RuntimeError("tesseract 未输出 TSV 格式：%s" % (r.stderr.decode("utf-8", "replace")[:160] or txt[:120]))
        return parse_tsv(txt)

    for psm in ("6", "3", "11"):
        words = _try(png_path, psm)
        if words:
            return words
    # 若原图未识别出任何词（常见于底色偏灰、对比度低或密集表格），做一次灰度自动对比度增强后重试
    try:
        from PIL import Image, ImageOps
        enh_path = png_path + ".enh.bmp"
        with Image.open(png_path) as im:
            g = im if im.mode == "L" else im.convert("L")
            ImageOps.autocontrast(g, cutoff=1).save(enh_path)
        try:
            for psm in ("6", "3"):
                words = _try(enh_path, psm)
                if words:
                    return words
        finally:
            try:
                os.remove(enh_path)
            except OSError:
                pass
    except Exception:
        pass
    return []


def _tess_refine_numeric_cells(exe, clean_arr, cells, col_xs, words, langs, tmpdir, pno):
    """对表格内数值/条码列中的低置信度或异常单元格，拼接成单张白名单条带做一次高精度重扫。"""
    import numpy as np
    from PIL import Image
    if not cells or len(col_xs) < 2 or not words:
        return words
    # 统计每列词的纯数字/符号占比，识别数值/条码列
    col_stats = [[0, 0] for _ in range(len(col_xs) - 1)]
    num_re = re.compile(r"^[0-9.,+%\-/]+$")
    for w in words:
        cx = (w["x0"] + w["x1"]) * 0.5
        for ci in range(len(col_xs) - 1):
            if col_xs[ci] <= cx <= col_xs[ci + 1]:
                col_stats[ci][0] += 1
                if num_re.match(w["text"]):
                    col_stats[ci][1] += 1
                break
    num_cols = {ci for ci, (tot, numc) in enumerate(col_stats) if tot >= 3 and numc / tot >= 0.6}
    if not num_cols:
        return words

    # 找出属于数值列且有低置信度/非数字字符/漏词的单行单元格（跳过无横线分割的整列大块和含字母标签的单元格）
    bad_cells = []
    alpha_re = re.compile(r"[A-Za-zÀ-ÿ]")
    for cx0, cy0, cx1, cy1 in cells:
        if cy1 - cy0 > 130 or cx1 - cx0 < 16:
            continue
        ccx = (cx0 + cx1) * 0.5
        ci = -1
        for k in range(len(col_xs) - 1):
            if col_xs[k] <= ccx <= col_xs[k + 1]:
                ci = k
                break
        if ci not in num_cols:
            continue
        in_cell = [w for w in words if cx0 - 2 <= (w["x0"] + w["x1"]) * 0.5 <= cx1 + 2 and cy0 - 2 <= (w["y0"] + w["y1"]) * 0.5 <= cy1 + 2]
        # 单元格内若有高置信度的文字标签（如表头或合计栏 "NETTO MERCE"），不能用纯数字白名单覆盖
        if any(len(alpha_re.findall(w["text"])) >= 2 and w.get("conf", 0) >= 75 for w in in_cell):
            continue
        if not in_cell or any(w.get("conf", 0) < 75 or not num_re.match(w["text"]) for w in in_cell):
            bad_cells.append((cx0, cy0, cx1, cy1, in_cell))
    if not bad_cells or len(bad_cells) > 220:
        return words

    # 拼成一张竖向条带（间隔 32px、左右留白 28px），防止相邻单元格数字粘连，仅调用 1 次 tesseract
    pad = 32
    margin_x = 28
    max_w = max(c[2] - c[0] for c in bad_cells) + margin_x * 2
    total_h = sum(c[3] - c[1] + pad for c in bad_cells) + pad
    strip = np.full((total_h, max_w), 255, dtype=np.uint8)
    slots = []
    cur_y = pad
    for cx0, cy0, cx1, cy1, in_cell in bad_cells:
        cw, ch = cx1 - cx0, cy1 - cy0
        strip[cur_y:cur_y + ch, margin_x:margin_x + cw] = clean_arr[cy0:cy1, cx0:cx1]
        slots.append((cx0, cy0, cx1, cy1, cur_y, cur_y + ch, in_cell))
        cur_y += ch + pad

    strip_path = os.path.join(tmpdir, "p%d_num.bmp" % pno)
    Image.fromarray(strip).save(strip_path)
    try:
        import subprocess, csv, io
        cmd = [exe, strip_path, "stdout", "-l", "eng", "--psm", "6",
               "-c", "tessedit_create_tsv=1",
               "-c", "tessedit_char_whitelist=0123456789.,+-%/"]
        kw = {"capture_output": True, "text": True, "encoding": "utf-8", "errors": "replace",
              "timeout": 60, "env": _tess_env()}
        if os.name == "nt":
            kw["creationflags"] = 0x08004000
        r = subprocess.run(cmd, **kw)
        if r.returncode != 0:
            return words
        slot_words = [[] for _ in slots]
        reader = csv.DictReader(io.StringIO(r.stdout), delimiter="\t")
        for row in reader:
            t = (row.get("text") or "").strip()
            if not t:
                continue
            try:
                conf = float(row.get("conf", -1))
                x0 = int(row.get("left", 0))
                y0 = int(row.get("top", 0))
                w0 = int(row.get("width", 0))
                h0 = int(row.get("height", 0))
            except Exception:
                continue
            sy = y0 + h0 * 0.5
            for si, (cx0, cy0, cx1, cy1, sy0, sy1, _) in enumerate(slots):
                if sy0 - 4 <= sy <= sy1 + 4:
                    rx0 = max(cx0, cx0 + x0 - margin_x)
                    ry0 = max(cy0, cy0 + y0 - sy0)
                    slot_words[si].append({
                        "x0": rx0, "y0": ry0, "x1": min(cx1, rx0 + w0), "y1": min(cy1, ry0 + h0),
                        "text": t, "conf": round(conf, 1)
                    })
                    break
        replaced_old_ids = set()
        accepted_new = []
        for si, (_, _, _, _, _, _, in_cell) in enumerate(slots):
            cand = slot_words[si]
            if not cand:
                # 新扫描没读出任何词时，保留原识别结果，绝不凭空抹掉已有文字
                continue
            cand_valid = all(num_re.match(w["text"]) for w in cand)
            old_valid = bool(in_cell) and all(num_re.match(w["text"]) for w in in_cell)
            cand_avg = sum(w.get("conf", 0) for w in cand) / len(cand)
            old_avg = (sum(w.get("conf", 0) for w in in_cell) / len(in_cell)) if in_cell else -1
            if not in_cell or (cand_valid and (not old_valid or cand_avg >= old_avg)):
                replaced_old_ids.update(id(w) for w in in_cell)
                accepted_new.extend(cand)
        if not accepted_new:
            return words
        merged = [w for w in words if id(w) not in replaced_old_ids] + accepted_new
        merged.sort(key=lambda w: (w["y0"], w["x0"]))
        return merged
    except Exception:
        return words
    finally:
        try:
            os.remove(strip_path)
        except OSError:
            pass


# ------------------------------------------------------------------ PDF
def count_hanzi(lines):
    return sum(len(re.findall(r"[\u3400-\u9fff]", l["text"])) for l in lines)


def _tess_uncertain(words, nchars):
    """判断 Tesseract 结果是否存在不确定（为空、词数过少、平均置信度偏低或低置信词占比高）。"""
    if not words:
        return True, "0 词"
    confs = [w["conf"] for w in words if w.get("conf", -1) >= 0]
    if not confs:
        return True, "无置信度"
    avg = sum(confs) / len(confs)
    low60 = sum(1 for c in confs if c < 60)
    low_ratio = low60 / len(confs)
    # 电子版已有精确文字层，仅当 Tesseract 明显异常时才补跑 PP-OCRv5
    if nchars >= 20:
        if len(words) < 15 or avg < 70:
            return True, "词数=%d 平均置信度=%.1f%%" % (len(words), avg)
        return False, "平均置信度=%.1f%%" % avg
    # 扫描版：平均置信度 < 82 或低置信词(<60)超过 8% 或词数太少，均触发 PP-OCRv5 复核
    if len(words) < 15 or avg < 82 or low_ratio > 0.08:
        return True, "词数=%d 平均=%.1f%% 低置信=%.0f%%" % (len(words), avg, low_ratio * 100)
    return False, "平均=%.1f%% 低置信=%.0f%%" % (avg, low_ratio * 100)



def pp_structure_is_installed():
    return (os.path.isdir(os.path.join(PP_STRUCTURE_RUNTIME, "paddleocr")) and
            os.path.isdir(os.path.join(PP_STRUCTURE_RUNTIME, "paddle")))


def run_pp_structure(page_images, pages, tmpdir, lang, progress=None):
    """Run the optional PP-StructureV3 pass in its isolated target directory."""
    say = progress or (lambda *a, **k: None)
    if not page_images:
        return
    if not pp_structure_is_installed():
        message = "PP-StructureV3 尚未安装，请运行 setup\\install-ppstructure.bat"
        for page_number in page_images:
            pages[str(page_number)]["ppStructureError"] = message
        return

    import subprocess

    manifest_path = os.path.join(tmpdir, "ppstructure-manifest.json")
    result_path = os.path.join(tmpdir, "ppstructure-result.json")
    manifest = {"pages": [{"page": pno, "path": image_path}
                          for pno, image_path in sorted(page_images.items())]}
    with open(manifest_path, "w", encoding="utf-8") as f:
        json.dump(manifest, f, ensure_ascii=False)

    command = [sys.executable, "-S", PP_STRUCTURE_WORKER,
               "--manifest", manifest_path, "--output", result_path, "--lang", lang]
    env = os.environ.copy()
    env["PYTHONUTF8"] = "1"
    env["PYTHONPATH"] = PP_STRUCTURE_RUNTIME
    env["OMP_NUM_THREADS"] = "1"
    env["MKL_NUM_THREADS"] = "1"
    env["FLAGS_use_mkldnn"] = "0"
    model_cache_root = os.environ.get("LOCALAPPDATA") or safe_tmp_root()
    model_cache = os.path.join(model_cache_root, "PaddleOCR", "PP-StructureV3")
    os.makedirs(model_cache, exist_ok=True)
    env["PADDLE_PDX_CACHE_HOME"] = model_cache
    say(page=next(iter(page_images)), total=len(page_images), msg="PP-StructureV3 正在分析版面和表格…")
    started = time.time()
    timeout = max(900, len(page_images) * 480)
    flags = 0x08004000 if os.name == "nt" else 0
    try:
        completed = subprocess.run(command, capture_output=True, text=True, encoding="utf-8",
                                   errors="replace", timeout=timeout, env=env, creationflags=flags)
        elapsed_ms = int((time.time() - started) * 1000)
        if completed.returncode != 0:
            exit_code = completed.returncode & 0xFFFFFFFF
            if exit_code == 0xC0000005:
                message = "PP-StructureV3 本机推理进程发生访问冲突（0xC0000005）"
            else:
                message = "PP-StructureV3 运行失败（退出码 0x%08X）" % exit_code
            detail = (completed.stderr or completed.stdout or "").strip()[-700:]
            if detail:
                message += "\n" + detail
            for page_number in page_images:
                pages[str(page_number)]["ppStructureError"] = message
            log("PP-StructureV3 失败：" + message[-500:])
            return
        with open(result_path, "r", encoding="utf-8") as f:
            output = json.load(f)
        output_pages = output.get("pages") or {}
        for page_number in page_images:
            page_result = output_pages.get(str(page_number))
            if isinstance(page_result, dict):
                pages[str(page_number)]["ppStructure"] = page_result
            else:
                pages[str(page_number)]["ppStructureError"] = "PP-StructureV3 没有返回此页结果"
        log("PP-StructureV3 完成：%d 页，%.1f 秒，语言=%s" %
            (len(page_images), elapsed_ms / 1000, lang))
    except subprocess.TimeoutExpired:
        message = "PP-StructureV3 运行超时"
        for page_number in page_images:
            pages[str(page_number)]["ppStructureError"] = message
        log(message)
    except Exception as e:
        message = ("PP-StructureV3 运行失败：%s" % e)[:1200]
        for page_number in page_images:
            pages[str(page_number)]["ppStructureError"] = message
        log(message)


def build_pack(pdf_source, display_name, args, pp, tess_exe, progress=None):
    """识别一份 PDF，返回识别包（dict）。pdf_source 可以是文件路径或 PDF 的字节。"""
    import pypdfium2 as pdfium
    say = progress or (lambda *a, **k: None)
    if isinstance(pdf_source, (bytes, bytearray)):
        pdf_hash = hashlib.sha256(pdf_source).hexdigest()[:16]
    else:
        try:
            st = os.stat(pdf_source)
            pdf_hash = hashlib.sha256(f"{os.path.abspath(pdf_source)}:{st.st_size}:{st.st_mtime_ns}".encode("utf-8")).hexdigest()[:16]
        except Exception:
            pdf_hash = None
    doc = pdfium.PdfDocument(pdf_source)
    n = len(doc)
    only_pages = args.get("only_pages")
    pp_only = bool(args.get("pp_only"))
    rapid_ocr = bool(args.get("rapid_ocr"))
    pp_structure = bool(args.get("pp_structure"))
    pp_structure_lang = args.get("pp_structure_lang", "it")
    log("\n=== %s（%d 页%s）===" % (display_name, n, ("，指定页=%s" % sorted(only_pages)) if only_pages else ""))
    pages = {}
    pp_structure_images = {}
    tmpdir = tempfile.mkdtemp(prefix="scanocr_", dir=safe_tmp_root())
    pool = ThreadPoolExecutor(max_workers=max(1, args["tess_workers"])) if (tess_exe and not args["no_tess"] and not pp_only) else None
    futures = {}
    pp_tasks = []
    t_all = time.time()
    has_chi = os.path.isfile(os.path.join(TESSDATA, "chi_sim.traineddata"))
    meta = {}
    pp_label = getattr(pp, "model_tag", "PP-OCRv5")
    try:
        for i in range(n):
            pno = i + 1
            if only_pages and pno not in only_pages:
                continue
            page = doc[i]
            raw_wpt, raw_hpt = page.get_size()
            rotation = int(page.get_rotation()) % 360
            if rotation in (90, 270):
                wpt, hpt = raw_hpt, raw_wpt
            else:
                wpt, hpt = raw_wpt, raw_hpt
            try:
                page_text = (page.get_textpage().get_text_range() or "").strip()
            except Exception:
                page_text = ""
            nchars = len(page_text)
            if nchars >= 20 and not args["all"]:
                log("第 %d 页：有文字层（%d 字），跳过（要强制识别请加 --all）" % (pno, nchars))
                say(page=pno, total=n, msg="第 %d/%d 页有文字层，跳过" % (pno, n))
                continue
            page_dpi = 220 if nchars >= 20 else DPI
            scale = page_dpi / 72.0
            text_has_chi = bool(re.search(r"[\u3400-\u9fff]", page_text))
            langs = "ita+eng+chi_sim" if (has_chi and text_has_chi) else "ita+eng"
            bmp = os.path.join(tmpdir, "p%d.bmp" % pno)
            import numpy as np
            from PIL import Image
            ckey = (pdf_hash, pno, page_dpi) if pdf_hash else None
            cached = None
            gray_arr = None
            if ckey is not None:
                with _render_cache_lock:
                    cached = _render_cache.get(ckey)
                    if cached is not None:
                        _render_cache.move_to_end(ckey)
            if cached is not None:
                img_w, img_h, k_val, clean_arr, t_cells, t_box, t_thr, col_xs, row_ys, skew_deg = cached
            else:
                img = page.render(scale=scale, rotation=rotation).to_pil().convert("RGB")
                img_w, img_h = img.size[0], img.size[1]
                k_val = scale * max(raw_wpt, raw_hpt) / 842.0
                gray_arr = np.asarray(img.convert("L"))
                img.close()
                skew_deg = 0.0
                if nchars < 20:
                    gray_arr, skew_deg = deskew_gray(gray_arr)
                    if skew_deg:
                        log("第 %d 页：检测到 %.2f° 偏斜，已自动拉正" % (pno, skew_deg))
                clean_arr, t_cells, t_box, t_thr, col_xs, row_ys = detect_table_and_clean(gray_arr)
                if ckey is not None:
                    with _render_cache_lock:
                        _render_cache[ckey] = (img_w, img_h, k_val, clean_arr, t_cells, t_box, t_thr, col_xs, row_ys, skew_deg)
                        while len(_render_cache) > _RENDER_CACHE_MAX:
                            _render_cache.popitem(last=False)
            entry = {"wpt": round(wpt, 2), "hpt": round(hpt, 2), "w": img_w, "h": img_h,
                     "rotation": rotation,
                     "ppEngine": pp_label,
                     "k": k_val, "pp": None, "tess": None, "tessLang": langs,
                     "ppErr": None, "tessErr": None, "ppSkipped": False}
            pages[str(pno)] = entry
            Image.fromarray(clean_arr).save(bmp)
            if pp_structure:
                # Keep the table rules for the structure pass. The local engines
                # use the line-cleaned image in bmp.
                if gray_arr is None:
                    source_img = page.render(scale=scale, rotation=rotation).to_pil().convert("L")
                    gray_arr = np.asarray(source_img)
                    source_img.close()
                    if nchars < 20:
                        gray_arr, _ = deskew_gray(gray_arr)
                structure_image = os.path.join(tmpdir, "p%d-structure.png" % pno)
                Image.fromarray(gray_arr).save(structure_image, format="PNG")
                pp_structure_images[pno] = structure_image
            if t_box:
                k_pt = entry["k"] or 1.0
                entry["tableGrid"] = {
                    "x": [round(x / k_pt, 2) for x in col_xs],
                    "y": [round(y / k_pt, 2) for y in row_ys],
                }
                log("第 %d 页：检测到表格网格（%d 个非空单元格），已去线送 Tesseract" % (pno, len(t_cells)))
            meta[pno] = (bmp, nchars, clean_arr if t_box else None, t_cells, t_box, t_thr, col_xs)
            if pool is not None:
                say(page=pno, total=n, msg="第 %d/%d 页：Tesseract 多线程识别中…" % (pno, n))

                def job(img_path=bmp, langs=langs):
                    t1 = time.time()
                    try:
                        return run_tesseract(tess_exe, img_path, langs), int((time.time() - t1) * 1000), None
                    except Exception as e:
                        return None, int((time.time() - t1) * 1000), ("Tesseract 出错：%s" % e)[:200]
                futures[pno] = pool.submit(job)
            else:
                if not pp_only:
                    entry["tessErr"] = "按参数 --no-tess 关闭了" if args["no_tess"] else "没找到 tesseract\\tesseract.exe（请先运行 安装.bat）"
                pp_tasks.append((pno, *meta[pno]))

        done = 0
        for pno, fu in futures.items():
            say(page=pno, total=n, msg="Tesseract 完成 %d/%d，评估置信度…" % (done + 1, len(futures)))
            words, ms, err = fu.result()
            done += 1
            e = pages[str(pno)]
            e["tess"], e["tessMs"], e["tessErr"] = words, ms, err
            bmp, nchars, clean_arr, t_cells, t_box, t_thr, col_xs = meta[pno]
            if words and t_box and t_cells and clean_arr is not None and tess_exe:
                words = _tess_refine_numeric_cells(tess_exe, clean_arr, t_cells, col_xs, words, langs, tmpdir, pno)
                e["tess"] = words
            uncertain, reason = _tess_uncertain(words, nchars)
            if not uncertain and not args.get("force_pp") and not rapid_ocr:
                e["ppSkipped"] = True
                if not pp_structure:
                    try:
                        os.remove(bmp)
                    except OSError:
                        pass
                log("第 %d 页：Tesseract %.1f 秒，%d 词（%s，置信充足，跳过 %s）" % (pno, ms / 1000, len(words or []), reason, pp_label))
            else:
                log("第 %d 页：Tesseract %s，%d 词（%s），加入 %s 复核队列…" % (
                    pno, ("%.1f 秒" % (ms / 1000)) if words is not None else "失败：" + str(err), len(words or []), reason, pp_label))
                pp_tasks.append((pno, bmp, nchars, clean_arr, t_cells, t_box, t_thr, col_xs))

        if pp_tasks:
            from PIL import Image
            pp_workers = 1 if args.get("pp_threads", 2) >= 3 else min(2, len(pp_tasks))

            def _run_pp_one(item):
                pno, bmp, nchars, clean_arr, t_cells, t_box, t_thr, _col_xs = item
                e = pages[str(pno)]
                t0 = time.time()
                try:
                    with Image.open(bmp) as im:
                        rgb = im.convert("RGB")
                        ls = 960 if nchars >= 20 else DET_LONG_SIDE
                        if t_box and t_cells and clean_arr is not None:
                            e["pp"] = pp.run_with_table(rgb, clean_arr, t_cells, t_box, t_thr, long_side=ls)
                        else:
                            e["pp"] = pp.run(rgb, long_side=ls)
                    e["ppMs"] = int((time.time() - t0) * 1000)
                    log("第 %d 页：%s %.1f 秒，%d 行" % (pno, pp_label, e["ppMs"] / 1000, len(e["pp"] or [])))
                except Exception as ex:
                    e["ppErr"] = ("%s 出错：%s" % (pp_label, ex))[:200]
                finally:
                    if not pp_structure:
                        try:
                            os.remove(bmp)
                        except OSError:
                            pass

            say(page=pp_tasks[0][0], total=n, msg="%s 并行复核 %d 页中…" % (pp_label, len(pp_tasks)))
            if pp_workers == 1:
                for item in pp_tasks:
                    _run_pp_one(item)
            else:
                with ThreadPoolExecutor(max_workers=pp_workers) as pp_pool:
                    list(pp_pool.map(_run_pp_one, pp_tasks))
        if pp_structure:
            run_pp_structure(pp_structure_images, pages, tmpdir, pp_structure_lang, say)
    finally:
        if pool:
            pool.shutdown(wait=True)
        shutil.rmtree(tmpdir, ignore_errors=True)
        doc.close()
    pack = {"version": PACK_VERSION, "source": display_name, "created": time.strftime("%Y-%m-%d %H:%M:%S"),
            "ppStructureLang": pp_structure_lang if pp_structure else None,
            "engines": {"pp": "%s（本机 onnxruntime CPU）" % pp_label,
                        "tess": tess_version(tess_exe) if tess_exe and not args["no_tess"] else None},
            "pages": pages}
    ok_pp = sum(1 for e in pages.values() if e["pp"] is not None)
    ok_ts = sum(1 for e in pages.values() if e["tess"] is not None)
    log("完成：识别 %d 页（%s 成功 %d 页，Tesseract 成功 %d 页），共 %.1f 秒" % (len(pages), pp_label, ok_pp, ok_ts, time.time() - t_all))
    return pack


def process_pdf(pdf_path, args, pp, tess_exe):
    """命令行用：识别并把结果写成同名的 .ocr.json。"""
    name = os.path.basename(pdf_path)
    pack = build_pack(pdf_path, name, args, pp, tess_exe)
    out = os.path.splitext(pdf_path)[0] + ".ocr.json"
    with open(out, "w", encoding="utf-8") as f:
        json.dump(pack, f, ensure_ascii=False)
    if not pack["pages"]:
        log("这份 PDF 的每一页都有文字层，不需要识别，网页工具直接读文字层就行（已写出空的结果文件）。")
    log("结果文件：" + out)
    return out


# ------------------------------------------------------------------ 本机服务（给网页用）
def serve(host, port, args, open_browser=False, allow_any_origin=False):
    """在本机监听，网页把 PDF 交给它识别。默认只监听 127.0.0.1，只接受本机网页的请求。"""
    from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
    from urllib.parse import urlparse, parse_qs, unquote
    import uuid

    state = {"pp": None, "rapid": None, "tess": None, "tess_checked": False}
    jobs = {}
    init_lock = threading.Lock()         # 防止预加载与首个请求并发初始化模型
    jobs_lock = threading.Lock()
    run_lock = threading.Lock()          # 一次只识别一份，免得抢 CPU
    MAX_BODY = 400 * 1024 * 1024

    def get_engines(use_rapid=False):
        with init_lock:
            if use_rapid:
                if state["rapid"] is None:
                    state["rapid"] = RapidOcr(args["pp_threads"])
                engine = state["rapid"]
            else:
                if state["pp"] is None:
                    state["pp"] = PPOcr(args["pp_threads"])
                engine = state["pp"]
            if not state["tess_checked"]:
                state["tess"] = None if args["no_tess"] else find_tesseract()
                state["tess_checked"] = True
            return engine, state["tess"]

    def run_job(jid, data, name, force_all, force_pp=False, pp_only=False, only_pages=None,
                pp_structure=False, pp_structure_lang="it", rapid_ocr=False):
        job = jobs[jid]
        try:
            with run_lock:
                job["state"], job["msg"] = "running", "加载识别模型…"
                pp, tess = get_engines(rapid_ocr)
                a = dict(args)
                a["all"] = force_all
                a["force_pp"] = force_pp
                a["pp_only"] = pp_only
                a["only_pages"] = only_pages
                a["pp_structure"] = pp_structure
                a["pp_structure_lang"] = pp_structure_lang
                a["rapid_ocr"] = rapid_ocr
                job["pack"] = build_pack(data, name, a, pp, tess,
                                         progress=lambda **k: job.update({"msg": k.get("msg", ""), "page": k.get("page"), "total": k.get("total")}))
            job["state"] = "done"
        except Exception as e:
            job["state"], job["error"] = "error", ("识别出错：%s" % e)[:300]
            log("识别出错：", e)
        finally:
            job.pop("data", None)

    class H(BaseHTTPRequestHandler):
        server_version = "ScanOCR/1"

        def log_message(self, fmt, *a):
            pass

        def _origin_ok(self):
            if allow_any_origin:
                return True
            o = self.headers.get("Origin")
            host_ok = (self.headers.get("Host") or "") in ("127.0.0.1:%d" % port, "localhost:%d" % port)
            if not host_ok:
                return False          # 挡掉 DNS 重绑定之类的非本机访问
            return o in (None, "null", "http://127.0.0.1:%d" % port, "http://localhost:%d" % port)

        def _cors(self):
            o = self.headers.get("Origin")
            if o and self._origin_ok():
                self.send_header("Access-Control-Allow-Origin", o)
                self.send_header("Vary", "Origin")
                self.send_header("Access-Control-Allow-Private-Network", "true")
                self.send_header("Access-Control-Allow-Headers", "content-type")
                self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")

        def _json(self, code, obj):
            b = json.dumps(obj, ensure_ascii=False).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(b)))
            self.send_header("Cache-Control", "no-store")
            self._cors()
            self.end_headers()
            self.wfile.write(b)

        def do_OPTIONS(self):
            self.send_response(204 if self._origin_ok() else 403)
            self._cors()
            self.send_header("Content-Length", "0")
            self.end_headers()

        def do_GET(self):
            if not self._origin_ok():
                return self._json(403, {"error": "只接受本机网页的请求"})
            u = urlparse(self.path)
            if u.path == "/health":
                return self._json(200, {
                    "ok": True, "app": "scan_ocr", "version": PACK_VERSION, "apiVersion": API_VERSION,
                    "endpoints": ["/ping", "/health", "/ocr", "/job/", "/crop_ocr", "/save_excel"]
                })
            if u.path == "/ping":
                exe = find_tesseract() if not args["no_tess"] else None
                return self._json(200, {"ok": True, "app": "scan_ocr", "version": PACK_VERSION, "apiVersion": API_VERSION,
                                        "tesseract": bool(exe), "tessVersion": tess_version(exe) if exe else None,
                                        "ppStructure": pp_structure_is_installed(),
                                        "rapidOcr": rapidocr_is_installed(),
                                        "models": (os.path.isfile(os.path.join(MODELS, "ppocrv5_dict.txt")) and
                                                  any(os.path.isfile(os.path.join(MODELS, f)) for f in ("PP-OCRv5_server_det_infer.onnx", "PP-OCRv5_mobile_det_infer.onnx")) and
                                                  any(os.path.isfile(os.path.join(MODELS, f)) for f in ("PP-OCRv5_server_rec_infer.onnx", "PP-OCRv5_mobile_rec_infer.onnx")))})
            if u.path.startswith("/job/"):
                with jobs_lock:
                    j = jobs.get(u.path[5:])
                    if not j:
                        return self._json(404, {"state": "error", "error": "没有这个任务"})
                    out = {k: j.get(k) for k in ("state", "msg", "page", "total", "error")}
                    if j.get("state") == "done":
                        out["pack"] = j.get("pack")
                return self._json(200, out)
            if u.path in ("/libs/pdf.min.js", "/libs/pdf.worker.min.js", "/libs/exceljs.min.js"):
                fp = os.path.join(HERE, "libs", os.path.basename(u.path))
                if os.path.isfile(fp):
                    b = open(fp, "rb").read()
                    self.send_response(200)
                    self.send_header("Content-Type", "application/javascript; charset=utf-8")
                    self.send_header("Content-Length", str(len(b)))
                    self.send_header("Cache-Control", "no-store")
                    self.end_headers()
                    self.wfile.write(b)
                    return
                return self._json(404, {"error": "本地离线库未放置"})
            req_path = unquote(u.path)
            if req_path == "/" or req_path.lower().endswith(".html"):
                cands = []
                if req_path != "/":
                    bn = os.path.basename(req_path)
                    if bn:
                        cands.append(os.path.join(HERE, bn))
                cands += [os.path.join(HERE, "pdf转excel.html"), os.path.join(HERE, "index.html")]
                try:
                    others = [os.path.join(HERE, f) for f in os.listdir(HERE) if f.lower().endswith(".html")]
                    others.sort(key=lambda p: os.path.getmtime(p), reverse=True)
                    cands += others
                except OSError:
                    pass
                for fp in cands:
                    if os.path.isfile(fp):
                        b = open(fp, "rb").read()
                        self.send_response(200)
                        self.send_header("Content-Type", "text/html; charset=utf-8")
                        self.send_header("Content-Length", str(len(b)))
                        self.send_header("Cache-Control", "no-store")
                        self.end_headers()
                        self.wfile.write(b)
                        return
                return self._json(404, {"error": "文件夹里没有找到任何 .html 网页文件"})
            self._json(404, {"error": "没有这个地址"})

        def do_POST(self):
            if not self._origin_ok():
                return self._json(403, {"error": "只接受本机网页的请求"})
            u = urlparse(self.path)
            if u.path == "/crop_ocr":
                try:
                    n = int(self.headers.get("Content-Length") or 0)
                except ValueError:
                    n = 0
                if n <= 0 or n > 20 * 1024 * 1024:
                    return self._json(400, {"error": "截图为空或过大"})
                img_bytes = self.rfile.read(n)
                try:
                    import io
                    from PIL import Image, ImageOps, ImageFilter
                    pp, tess = get_engines()
                    im = Image.open(io.BytesIO(img_bytes)).convert("RGB")
                    # 锐化并做对比度增强，专门针对模糊小字与条码
                    enh = ImageOps.autocontrast(im.convert("L"), cutoff=1).filter(ImageFilter.SHARPEN)
                    pp_lines = pp.run(enh.convert("RGB"), long_side=max(960, max(im.size)))
                    pp_lines_sorted = sorted(pp_lines, key=lambda x: x["x0"])
                    pp_text = " ".join(l["text"] for l in pp_lines_sorted)
                    tess_text = ""
                    if tess:
                        with tempfile.TemporaryDirectory(prefix="cropocr_", dir=safe_tmp_root()) as td:
                            bmp = os.path.join(td, "crop.bmp")
                            enh.save(bmp)
                            words = []
                            for psm in ("7", "6", "11"):
                                try:
                                    import subprocess
                                    cmd = [tess, bmp, "stdout", "-l", "ita+eng", "--psm", psm, "--tessdata-dir", tessdata_dir(), "-c", "tessedit_create_tsv=1"]
                                    r = subprocess.run(cmd, capture_output=True, timeout=30, env=_tess_env(),
                                                       creationflags=0x08004000 if os.name == "nt" else 0)
                                    if r.returncode == 0:
                                        words = parse_tsv(r.stdout.decode("utf-8", "replace"))
                                        if words:
                                            break
                                except Exception:
                                    pass
                            tess_text = " ".join(w["text"] for w in sorted(words, key=lambda x: x["x0"]))
                    return self._json(200, {"ppText": pp_text, "tessText": tess_text})
                except Exception as e:
                    return self._json(500, {"error": ("重扫失败：%s" % e)[:200]})
            if u.path == "/save_excel":
                q = parse_qs(u.query)
                raw_name = unquote((q.get("name") or ["output.xlsx"])[0])
                safe_name = os.path.basename(raw_name).strip() or "output.xlsx"
                safe_name = re.sub(r'[<>:"/\\|?*\x00-\x1f]', "_", safe_name)
                if not safe_name.lower().endswith(".xlsx"):
                    safe_name += ".xlsx"
                try:
                    n = int(self.headers.get("Content-Length") or 0)
                except ValueError:
                    n = 0
                if n <= 0 or n > 50 * 1024 * 1024:
                    return self._json(400, {"error": "Excel 文件为空或超过 50MB"})
                body = self.rfile.read(n)
                try:
                    desktop = _get_desktop_dir()
                    os.makedirs(desktop, exist_ok=True)
                    out_path = os.path.join(desktop, safe_name)
                    with open(out_path, "wb") as f:
                        f.write(body)
                    log("已保存 Excel 到桌面：" + out_path)
                    return self._json(200, {"ok": True, "path": out_path})
                except Exception as e:
                    return self._json(500, {"error": ("保存桌面失败：%s" % e)[:200]})
            if u.path != "/ocr":
                return self._json(404, {"error": "没有这个地址"})
            q = parse_qs(u.query)
            name = (q.get("name") or ["scan.pdf"])[0]
            force_all = (q.get("all") or ["0"])[0] in ("1", "true")
            force_pp = (q.get("force_pp") or ["0"])[0] in ("1", "true")
            pp_only = (q.get("pp_only") or ["0"])[0] in ("1", "true")
            rapid_ocr = (q.get("rapid_ocr") or ["0"])[0] in ("1", "true")
            pp_structure = (q.get("pp_structure") or ["0"])[0] in ("1", "true")
            pp_structure_lang = (q.get("pp_structure_lang") or ["it"])[0]
            if pp_structure_lang not in ("it", "ch"):
                return self._json(400, {"error": "PP-StructureV3 语言仅支持 it 或 ch"})
            if pp_structure:
                force_all = True
            if rapid_ocr:
                force_all = True
            pages_raw = (q.get("pages") or [""])[0]
            only_pages = {int(x) for x in pages_raw.split(",") if x.strip().isdigit()} or None
            try:
                n = int(self.headers.get("Content-Length") or 0)
            except ValueError:
                n = 0
            if n <= 0 or n > MAX_BODY:
                return self._json(400, {"error": "PDF 为空或超过 400MB"})
            data = self.rfile.read(n)
            if not data.startswith(b"%PDF"):
                return self._json(400, {"error": "收到的不是 PDF"})
            jid = uuid.uuid4().hex[:12]
            with jobs_lock:
                jobs[jid] = {"state": "queued", "msg": "排队中…"}
                # 只留最近 6 个任务，免得结果占内存
                for old in list(jobs)[:-6]:
                    jobs.pop(old, None)
            threading.Thread(target=run_job,
                             args=(jid, data, name, force_all, force_pp, pp_only, only_pages,
                                   pp_structure, pp_structure_lang, rapid_ocr), daemon=True).start()
            self._json(200, {"job": jid})

    srv = None
    for p in range(port, port + 12):
        try:
            srv = ThreadingHTTPServer((host, p), H)
            port = p
            break
        except OSError:
            continue
    if srv is None:
        log("端口 %d 起的 12 个端口都被占用了，没法启动。" % port)
        return 1
    pid_file = os.path.join(HERE, "scan_ocr.pid")
    try:
        with open(pid_file, "w", encoding="ascii") as f:
            f.write(str(os.getpid()))
    except Exception:
        pid_file = None
    url = "http://%s:%d/" % (host, port)
    log("=" * 60)
    log("本机识别程序已启动：" + url)
    log("在浏览器里打开上面的地址（或本文件夹里的 pdf转excel.html），把 PDF 丢进去就行。")
    log("要停止：关闭启动.bat窗口；隐藏模式请双击本文件夹里的 停止.vbs。")
    log("=" * 60)
    if open_browser:
        try:
            import webbrowser
            webbrowser.open(url)
        except Exception:
            pass
    # 先在后台把模型加载好，第一份 PDF 就不用等
    threading.Thread(target=lambda: (get_engines(), log("识别模型已加载，可以使用")), daemon=True).start()
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        if pid_file:
            try:
                os.remove(pid_file)
            except OSError:
                pass
    return 0


def check_env():
    log("== 环境检查 ==")
    log("Python：" + sys.version.split()[0] + "  位置：" + sys.executable)
    ok = True
    for m in ("numpy", "PIL", "onnxruntime", "pypdfium2"):
        try:
            __import__(m)
            log("  库 %-12s 正常" % m)
        except Exception as e:
            ok = False
            log("  库 %-12s 缺失（%s）" % (m, str(e)[:60]))
    for f in ("PP-OCRv5_mobile_det_infer.onnx", "PP-OCRv5_mobile_rec_infer.onnx", "ppocrv5_dict.txt"):
        p = os.path.join(MODELS, f)
        good = os.path.isfile(p)
        ok = ok and good
        log("  模型 %-34s %s" % (f, ("正常（%.1f MB）" % (os.path.getsize(p) / 1e6)) if good else "缺失"))
    for l in ("ita", "eng", "chi_sim"):
        p = os.path.join(TESSDATA, l + ".traineddata")
        log("  语言包 %-8s %s" % (l, "正常" if os.path.isfile(p) else "缺失（Tesseract 将不能读这种语言）"))
    exe = find_tesseract()
    log("  PP-StructureV3: %s" % ("available" if pp_structure_is_installed() else "optional component not installed"))
    log("  RapidOCR: %s" % ("available" if rapidocr_is_installed() else "optional component not installed"))
    if exe:
        log("  Tesseract：" + exe)
        log("    版本：" + tess_version(exe))
        langs = tess_langs(exe)
        log("    语言包文件夹：" + tessdata_dir())
        log("    它能用的语言：" + (("、".join(langs)) if langs else "（读不到，Tesseract 可能没能加载语言包）"))
        for l in ("ita", "eng", "chi_sim"):
            if l not in langs:
                log("    ⚠ 语言 %s 没被 Tesseract 识别到" % l)
    else:
        log("  Tesseract：没找到（只能单引擎，没有交叉核对）。已查过：包内 tesseract 文件夹、PATH、Program Files、注册表。")
    log("== 结论：" + ("可以使用" if ok else "有缺失，请先运行 安装.bat") + " ==")
    return ok


def _lower_process_priority():
    if os.name == "nt":
        try:
            import ctypes
            BELOW_NORMAL_PRIORITY_CLASS = 0x00004000
            h = ctypes.windll.kernel32.GetCurrentProcess()
            ctypes.windll.kernel32.SetPriorityClass(h, BELOW_NORMAL_PRIORITY_CLASS)
        except Exception:
            pass


def main(argv):
    _lower_process_priority()
    args = {"all": False, "no_tess": False, "tess_workers": min(2, max(1, (os.cpu_count() or 4) // 2)), "pp_threads": max(1, min(4, (os.cpu_count() or 4) // 2)), "check": False,
            "serve": False, "open": False, "port": 8765, "host": "127.0.0.1", "any_origin": False,
            "pp_structure": False, "pp_structure_lang": "it", "rapid_ocr": False}
    files = []
    it = iter(argv)
    for a in it:
        if a == "--all":
            args["all"] = True
        elif a == "--no-tess":
            args["no_tess"] = True
        elif a == "--pp-structure":
            args["pp_structure"] = True
            args["all"] = True
        elif a == "--pp-structure-lang":
            args["pp_structure_lang"] = next(it)
            if args["pp_structure_lang"] not in ("it", "ch"):
                log("PP-StructureV3 language must be it or ch")
                return 2
        elif a == "--rapidocr":
            args["rapid_ocr"] = True
            args["all"] = True
        elif a == "--check":
            args["check"] = True
        elif a == "--tess-workers":
            args["tess_workers"] = int(next(it))
        elif a == "--pp-threads":
            args["pp_threads"] = int(next(it))
        elif a == "--serve":
            args["serve"] = True
        elif a == "--open":
            args["open"] = True
        elif a == "--port":
            args["port"] = int(next(it))
        elif a == "--host":
            args["host"] = next(it)
        elif a == "--any-origin":
            args["any_origin"] = True
        else:
            files.append(a)
    if args["check"]:
        return 0 if check_env() else 1
    if args["serve"]:
        return serve(args["host"], args["port"], args, open_browser=args["open"], allow_any_origin=args["any_origin"])
    if not files:
        log(__doc__)
        return 2
    t0 = time.time()
    pp = RapidOcr(args["pp_threads"]) if args["rapid_ocr"] else PPOcr(args["pp_threads"])
    log("%s 模型已加载（%.1f 秒）" % (getattr(pp, "model_tag", "PP-OCRv5"), time.time() - t0))
    tess_exe = None if args["no_tess"] else find_tesseract()
    if tess_exe:
        log("Tesseract：" + tess_version(tess_exe))
    elif not args["no_tess"]:
        log("提示：没找到 Tesseract，只会用 %s 一个引擎（没有交叉核对），网页工具会在最上面提示。" % getattr(pp, "model_tag", "PP-OCRv5"))
    rc = 0
    for f in files:
        f = f.strip().strip('"')
        if not os.path.isfile(f):
            log("找不到文件：" + f)
            rc = 1
            continue
        try:
            process_pdf(f, args, pp, tess_exe)
        except Exception as e:
            log("处理失败：%s —— %s" % (f, e))
            rc = 1
    return rc


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))

