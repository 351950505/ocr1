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
import threading
from collections import deque
from concurrent.futures import ThreadPoolExecutor

HERE = os.path.dirname(os.path.abspath(__file__))
MODELS = os.path.join(HERE, "models")
TESSDATA = os.path.join(HERE, "tessdata")
DPI = 300
DET_LONG_SIDE = 1280
PACK_VERSION = 1

LATIN_EXTRA = set("àáâèéêìíîòóôùúûÀÈÉÌÒÙçÇ°€£§²³½ªº«»’‘“”–—•·×±®©™µ")
ZH_PUNCT = set("，。、；：？！（）【】《》“”‘’…—·％＋－＝／＜＞￥")


def log(*a):
    print(*a, flush=True)


# ------------------------------------------------------------------ PP-OCRv5
def _is_gb2312_hanzi(ch):
    try:
        b = ch.encode("gb2312")
    except Exception:
        return False
    return len(b) == 2 and 0xB0 <= b[0] <= 0xF7


class PPOcr:
    """PP-OCRv5 mobile（检测 + 识别），识别字典只放行：英语/数字/符号、意大利语带重音字母、GB2312 简体汉字、常用中文标点。"""

    def __init__(self, threads):
        import numpy as np
        import onnxruntime as ort
        self.np = np
        so = ort.SessionOptions()
        so.intra_op_num_threads = max(1, threads)
        det = os.path.join(MODELS, "PP-OCRv5_mobile_det_infer.onnx")
        rec = os.path.join(MODELS, "PP-OCRv5_mobile_rec_infer.onnx")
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

    def _detect(self, img):
        np = self.np
        from PIL import Image
        w, h = img.size
        s = DET_LONG_SIDE / max(w, h)
        nw = max(32, int(round(w * s / 32)) * 32)
        nh = max(32, int(round(h * s / 32)) * 32)
        a = np.asarray(img.resize((nw, nh), Image.BILINEAR), dtype=np.float32) / 255.0
        a = (a - np.array([0.485, 0.456, 0.406], np.float32)) / np.array([0.229, 0.224, 0.225], np.float32)
        pm = self.det.run(None, {"x": a.transpose(2, 0, 1)[None].astype(np.float32)})[0][0, 0]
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

    def _recognize(self, crop):
        np = self.np
        from PIL import Image
        w, h = crop.size
        nw = max(8, min(int(np.ceil(48 * w / h)), 3200))
        a = (np.asarray(crop.resize((nw, 48), Image.BILINEAR), dtype=np.float32) / 255.0 - 0.5) / 0.5
        lg = self.rec.run(None, {"x": a.transpose(2, 0, 1)[None].astype(np.float32)})[0][0]
        sub = lg[:, self.allowed]
        k = sub.argmax(1)
        idx = self.allowed[k]
        pr = sub.max(1)
        text, conf, prev = [], [], -1
        for i, c in enumerate(idx):
            if c != 0 and c != prev:
                text.append(self.chars[c])
                conf.append(float(pr[i]))
            prev = c
        return "".join(text), (sum(conf) / len(conf) if conf else 0.0)

    def run(self, img):
        """返回 [{x0,y0,x1,y1,text,conf}]，坐标是传入图片的像素。"""
        pm, nw, nh = self._detect(img)
        sx, sy = img.size[0] / nw, img.size[1] / nh
        lines = []
        for x0, y0, x1, y1 in self._boxes(pm):
            X0, Y0, X1, Y1 = int(x0 * sx), int(y0 * sy), int(x1 * sx), int(y1 * sy)
            if X1 - X0 < 2 or Y1 - Y0 < 2:
                continue
            text, conf = self._recognize(img.crop((X0, Y0, X1, Y1)))
            if text.strip():
                lines.append({"x0": X0, "y0": Y0, "x1": X1, "y1": Y1, "text": text, "conf": round(conf, 4)})
        return lines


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
                           creationflags=0x08000000 if os.name == "nt" else 0)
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
                           env=_tess_env(), creationflags=0x08000000 if os.name == "nt" else 0)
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
    cmd = [exe, png_path, "stdout", "-l", langs, "--psm", "6", "--tessdata-dir", tessdata_dir(), "tsv"]
    r = subprocess.run(cmd, capture_output=True, timeout=timeout, env=_tess_env(),
                       creationflags=0x08000000 if os.name == "nt" else 0)
    if r.returncode != 0:
        raise RuntimeError("tesseract 返回 %d：%s" % (r.returncode, r.stderr.decode("utf-8", "replace")[:200]))
    return parse_tsv(r.stdout.decode("utf-8", "replace"))


# ------------------------------------------------------------------ PDF
def count_hanzi(lines):
    return sum(len(re.findall(r"[\u3400-\u9fff]", l["text"])) for l in lines)


def build_pack(pdf_source, display_name, args, pp, tess_exe, progress=None):
    """识别一份 PDF，返回识别包（dict）。pdf_source 可以是文件路径或 PDF 的字节。"""
    import pypdfium2 as pdfium
    say = progress or (lambda *a, **k: None)
    doc = pdfium.PdfDocument(pdf_source)
    n = len(doc)
    log("\n=== %s（%d 页）===" % (display_name, n))
    pages = {}
    tmpdir = tempfile.mkdtemp(prefix="scanocr_", dir=safe_tmp_root())
    pool = ThreadPoolExecutor(max_workers=max(1, args["tess_workers"])) if tess_exe and not args["no_tess"] else None
    futures = {}
    t_all = time.time()
    try:
        for i in range(n):
            pno = i + 1
            page = doc[i]
            wpt, hpt = page.get_size()
            try:
                nchars = len((page.get_textpage().get_text_range() or "").strip())
            except Exception:
                nchars = 0
            if nchars >= 20 and not args["all"]:
                log("第 %d 页：有文字层（%d 字），跳过（要强制识别请加 --all）" % (pno, nchars))
                say(page=pno, total=n, msg="第 %d/%d 页有文字层，跳过" % (pno, n))
                continue
            say(page=pno, total=n, msg="第 %d/%d 页：PP-OCRv5 识别中…" % (pno, n))
            scale = DPI / 72.0
            img = page.render(scale=scale).to_pil().convert("RGB")
            entry = {"wpt": round(wpt, 2), "hpt": round(hpt, 2), "w": img.size[0], "h": img.size[1],
                     "k": scale * max(wpt, hpt) / 842.0, "pp": None, "tess": None, "tessLang": "",
                     "ppErr": None, "tessErr": None}
            t0 = time.time()
            try:
                entry["pp"] = pp.run(img)
                entry["ppMs"] = int((time.time() - t0) * 1000)
            except Exception as e:
                entry["ppErr"] = ("PP-OCRv5 出错：%s" % e)[:200]
            langs = "ita+eng+chi_sim" if entry["pp"] and count_hanzi(entry["pp"]) >= 3 else "ita+eng"
            entry["tessLang"] = langs
            if pool is not None:
                png = os.path.join(tmpdir, "p%d.png" % pno)
                img.save(png, compress_level=1)

                def job(png=png, langs=langs):
                    t1 = time.time()
                    try:
                        return run_tesseract(tess_exe, png, langs), int((time.time() - t1) * 1000), None
                    except Exception as e:
                        return None, int((time.time() - t1) * 1000), ("Tesseract 出错：%s" % e)[:200]
                    finally:
                        try:
                            os.remove(png)
                        except OSError:
                            pass
                futures[pno] = pool.submit(job)
            else:
                entry["tessErr"] = "按参数 --no-tess 关闭了" if args["no_tess"] else "没找到 tesseract\\tesseract.exe（请先运行 安装.bat）"
            pages[str(pno)] = entry
            img.close()
            log("第 %d 页：PP-OCRv5 %s，%d 行 %s" % (pno, ("%.1f 秒" % (entry.get("ppMs", 0) / 1000)) if entry["pp"] is not None else "失败",
                                              len(entry["pp"] or []), ("；Tesseract 已排队（%s）" % langs) if pno in futures else ""))
        done = 0
        for pno, fu in futures.items():
            say(page=pno, total=n, msg="等 Tesseract 完成（%d/%d）…" % (done + 1, len(futures)))
            words, ms, err = fu.result()
            done += 1
            e = pages[str(pno)]
            e["tess"], e["tessMs"], e["tessErr"] = words, ms, err
            log("第 %d 页：Tesseract %s，%d 个词" % (pno, ("%.1f 秒" % (ms / 1000)) if words is not None else "失败：" + str(err), len(words or [])))
    finally:
        if pool:
            pool.shutdown(wait=True)
        shutil.rmtree(tmpdir, ignore_errors=True)
        doc.close()
    pack = {"version": PACK_VERSION, "source": display_name, "created": time.strftime("%Y-%m-%d %H:%M:%S"),
            "engines": {"pp": "PP-OCRv5 mobile（本机 onnxruntime，CPU）",
                        "tess": tess_version(tess_exe) if tess_exe and not args["no_tess"] else None},
            "pages": pages}
    ok_pp = sum(1 for e in pages.values() if e["pp"] is not None)
    ok_ts = sum(1 for e in pages.values() if e["tess"] is not None)
    log("完成：识别 %d 页（PP-OCRv5 成功 %d 页，Tesseract 成功 %d 页），共 %.1f 秒" % (len(pages), ok_pp, ok_ts, time.time() - t_all))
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
    from urllib.parse import urlparse, parse_qs
    import uuid

    state = {"pp": None, "tess": None, "tess_checked": False}
    jobs = {}
    init_lock = threading.Lock()         # 防止预加载与首个请求并发初始化模型
    jobs_lock = threading.Lock()
    run_lock = threading.Lock()          # 一次只识别一份，免得抢 CPU
    MAX_BODY = 400 * 1024 * 1024

    def get_engines():
        with init_lock:
            if state["pp"] is None:
                state["pp"] = PPOcr(args["pp_threads"])
            if not state["tess_checked"]:
                state["tess"] = None if args["no_tess"] else find_tesseract()
                state["tess_checked"] = True
            return state["pp"], state["tess"]

    def run_job(jid, data, name, force_all):
        job = jobs[jid]
        try:
            with run_lock:
                job["state"], job["msg"] = "running", "加载识别模型…"
                pp, tess = get_engines()
                a = dict(args)
                a["all"] = force_all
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
            if u.path == "/ping":
                exe = find_tesseract() if not args["no_tess"] else None
                return self._json(200, {"ok": True, "app": "scan_ocr", "version": PACK_VERSION,
                                        "tesseract": bool(exe), "tessVersion": tess_version(exe) if exe else None,
                                        "models": all(os.path.isfile(os.path.join(MODELS, f)) for f in
                                                      ("PP-OCRv5_mobile_det_infer.onnx", "PP-OCRv5_mobile_rec_infer.onnx", "ppocrv5_dict.txt"))})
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
                    self.send_header("Cache-Control", "max-age=86400")
                    self.end_headers()
                    self.wfile.write(b)
                    return
                return self._json(404, {"error": "本地离线库未放置"})
            if u.path in ("/", "/index.html", "/pdf转excel.html"):
                for fn in ("pdf转excel.html", "index.html"):
                    fp = os.path.join(HERE, fn)
                    if os.path.isfile(fp):
                        b = open(fp, "rb").read()
                        self.send_response(200)
                        self.send_header("Content-Type", "text/html; charset=utf-8")
                        self.send_header("Content-Length", str(len(b)))
                        self.send_header("Cache-Control", "no-store")
                        self.end_headers()
                        self.wfile.write(b)
                        return
                return self._json(404, {"error": "文件夹里没有 pdf转excel.html"})
            self._json(404, {"error": "没有这个地址"})

        def do_POST(self):
            if not self._origin_ok():
                return self._json(403, {"error": "只接受本机网页的请求"})
            u = urlparse(self.path)
            if u.path != "/ocr":
                return self._json(404, {"error": "没有这个地址"})
            q = parse_qs(u.query)
            name = (q.get("name") or ["scan.pdf"])[0]
            force_all = (q.get("all") or ["0"])[0] == "1"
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
            threading.Thread(target=run_job, args=(jid, data, name, force_all), daemon=True).start()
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
    url = "http://%s:%d/" % (host, port)
    log("=" * 60)
    log("本机识别程序已启动：" + url)
    log("在浏览器里打开上面的地址（或本文件夹里的 pdf转excel.html），把 PDF 丢进去就行。")
    log("要停止：关闭这个窗口。")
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


def main(argv):
    args = {"all": False, "no_tess": False, "tess_workers": 2, "pp_threads": max(2, (os.cpu_count() or 4) - 1), "check": False,
            "serve": False, "open": False, "port": 8765, "host": "127.0.0.1", "any_origin": False}
    files = []
    it = iter(argv)
    for a in it:
        if a == "--all":
            args["all"] = True
        elif a == "--no-tess":
            args["no_tess"] = True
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
    pp = PPOcr(args["pp_threads"])
    log("PP-OCRv5 模型已加载（%.1f 秒）" % (time.time() - t0))
    tess_exe = None if args["no_tess"] else find_tesseract()
    if tess_exe:
        log("Tesseract：" + tess_version(tess_exe))
    elif not args["no_tess"]:
        log("提示：没找到 Tesseract，只会用 PP-OCRv5 一个引擎（没有交叉核对），网页工具会在最上面提示。")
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