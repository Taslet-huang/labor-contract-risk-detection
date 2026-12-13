"""劳动合同风险识别 H5 服务端：FastAPI 同时提供页面与 /api/*。

启动：
  .venv\\Scripts\\python.exe app\\server.py --port 8000
模型在启动后后台预热，首次请求不必等待加载。
"""

from __future__ import annotations

import argparse
import io
import json
import socket
import sys
import threading
from contextlib import asynccontextmanager
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(Path(__file__).resolve().parent))

from fastapi import FastAPI, File, HTTPException, Request, UploadFile  # noqa: E402
from fastapi.responses import FileResponse  # noqa: E402
from fastapi.staticfiles import StaticFiles  # noqa: E402
from pydantic import BaseModel, Field  # noqa: E402

import extract_text  # noqa: E402
from analyzer import get_analyzer, is_ready  # noqa: E402
from textprep import MAX_TEXT  # noqa: E402

STATIC = Path(__file__).resolve().parent / "static"
MIN_CHARS = 60


def lan_ip() -> str | None:
    """取本机在局域网内的地址（不实际发包，只让系统选路由）。"""
    try:
        sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        sock.connect(("8.8.8.8", 80))
        ip = sock.getsockname()[0]
        sock.close()
        return ip if ip and not ip.startswith("127.") else None
    except OSError:
        return None


def _warmup() -> None:
    try:
        get_analyzer()
        print("[warmup] analyzer ready", flush=True)
    except Exception as exc:  # 预热失败不阻止服务启动，请求时会再报错
        print(f"[warmup] failed: {exc}", flush=True)


@asynccontextmanager
async def lifespan(_: FastAPI):
    threading.Thread(target=_warmup, daemon=True).start()
    yield


app = FastAPI(title="劳动合同风险识别", docs_url=None, redoc_url=None, lifespan=lifespan)
app.mount("/static", StaticFiles(directory=str(STATIC)), name="static")


class AnalyzeRequest(BaseModel):
    text: str = Field(..., min_length=1)


@app.get("/")
def index() -> FileResponse:
    return FileResponse(STATIC / "index.html")


@app.get("/api/health")
def health() -> dict:
    return {"status": "ok", "ready": is_ready(), "ocr": extract_text._ocr is not None}


@app.get("/api/qr")
def qr(request: Request) -> dict:
    """返回局域网地址的二维码（SVG），手机同 WiFi 扫码即可打开。"""
    ip = lan_ip()
    if not ip:
        raise HTTPException(503, "未获取到局域网地址，请检查网络连接")
    port = request.url.port or 8000
    url = f"http://{ip}:{port}"
    try:
        import qrcode
        import qrcode.image.svg
    except ImportError as exc:
        raise HTTPException(503, "缺少 qrcode 依赖：uv pip install qrcode") from exc
    img = qrcode.make(url, image_factory=qrcode.image.svg.SvgPathImage, box_size=10, border=2)
    buf = io.BytesIO()
    img.save(buf)
    return {"url": url, "svg": buf.getvalue().decode("utf-8")}


@app.get("/api/sample")
def sample() -> dict:
    """取一份测试集里的高风险合同，供页面「试试示例」使用。"""
    path = ROOT / "data" / "nfec" / "contracts.jsonl"
    if not path.exists():
        raise HTTPException(404, "示例数据不可用")
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        c = json.loads(line)
        if (c.get("split") == "test" and c.get("risk_level") == "高风险"
                and 1200 < len(c.get("full_text", "")) < 2600):
            return {"text": c["full_text"], "risk_level": c.get("risk_level")}
    raise HTTPException(404, "示例数据不可用")


@app.post("/api/extract")
def extract(file: UploadFile = File(...)) -> dict:
    data = file.file.read()
    try:
        text, method = extract_text.extract(data, file.filename or "", file.content_type or "")
    except ValueError as exc:
        raise HTTPException(400, str(exc)) from exc
    except RuntimeError as exc:
        raise HTTPException(503, f"OCR 组件不可用：{exc}") from exc
    text = (text or "").strip()
    if len(text) < 10:
        raise HTTPException(
            422,
            "没有识别出文字：扫描件请拍正、光线充足；加密或纯图片 PDF 也可能失败，可改为粘贴文本",
        )
    return {"text": text, "method": method, "chars": len(text)}


@app.post("/api/analyze")
def analyze(req: AnalyzeRequest) -> dict:
    text = req.text.strip()
    if len(text) < MIN_CHARS:
        raise HTTPException(400, f"合同文本太短（至少 {MIN_CHARS} 字）")
    if len(text) > MAX_TEXT:
        raise HTTPException(400, f"文本过长（上限 {MAX_TEXT} 字）")
    try:
        result = get_analyzer().analyze(text)
    except ValueError as exc:
        raise HTTPException(400, "合同文本为空") from exc
    except Exception as exc:
        print(f"[analyze] error: {exc}", flush=True)
        raise HTTPException(500, "分析失败，请稍后重试") from exc
    print(f"[analyze] {result['clause_count']} clauses, "
          f"{result['prediction']['risk_level']}, {result['elapsed']}s", flush=True)
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--host", default="0.0.0.0",
                        help="0.0.0.0 允许同一局域网的手机访问；仅本机用 127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    args = parser.parse_args()

    print(f"本机访问：http://127.0.0.1:{args.port}", flush=True)
    if args.host == "0.0.0.0":
        ip = lan_ip()
        if ip:
            url = f"http://{ip}:{args.port}"
            print(f"手机访问（需与电脑同一 WiFi）：{url}", flush=True)
            try:
                import qrcode
                code = qrcode.QRCode(border=1)
                code.add_data(url)
                code.make()
                code.print_ascii(invert=True)
            except ImportError:
                pass
    import uvicorn
    uvicorn.run(app, host=args.host, port=args.port, log_level="info")


if __name__ == "__main__":
    main()
