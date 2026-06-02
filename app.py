import re
import sys
import json
import queue
import asyncio
import threading
import builtins
from pathlib import Path
from dotenv import load_dotenv

load_dotenv(Path(__file__).parent / "learn-claude-code-main" / ".env", override=True)

sys.path.insert(0, str(Path(__file__).parent))

from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse

from main import agent_loop

app = FastAPI()
app.mount("/static", StaticFiles(directory="static"), name="static")

_ANSI = re.compile(r'\033\[[0-9;]*m')


@app.get("/")
def index():
    return FileResponse("static/index.html")


@app.websocket("/ws")
async def ws_endpoint(ws: WebSocket):
    await ws.accept()

    out_q      = queue.Queue()       # agent print → 前端（thread-safe）
    in_q       = queue.Queue()       # 前端 input 响应 → agent 线程（thread-safe）
    user_msg_q = asyncio.Queue()     # 新用户消息

    history = []
    _orig_stdout = sys.stdout
    _orig_input  = builtins.input

    class Capture:
        def write(self, text):
            clean = _ANSI.sub('', text).strip()
            if clean:
                out_q.put({"type": "log", "text": clean})
        def flush(self): pass

    def web_input(prompt=""):
        clean = _ANSI.sub('', str(prompt)).strip()
        out_q.put({"type": "input_required", "text": clean or "请完成操作后点击继续"})
        return in_q.get()

    async def drain():
        while not out_q.empty():
            try:
                item = out_q.get_nowait()
                print(f"[DEBUG drain] sending: {item}", file=sys.__stderr__, flush=True)
                await ws.send_text(json.dumps(item))
            except Exception as e:
                print(f"[DEBUG drain] error: {e}", file=sys.__stderr__, flush=True)
                break

    async def receiver():
        """专门接收 WebSocket 消息，分发到对应队列，避免 wait_for 破坏连接"""
        try:
            while True:
                raw  = await ws.receive_text()
                print(f"[DEBUG receiver] got: {raw[:80]}", file=sys.__stderr__, flush=True)
                data = json.loads(raw)
                if data.get("type") == "input":
                    in_q.put(data.get("text", ""))
                else:
                    await user_msg_q.put(data)
        except Exception as e:
            print(f"[DEBUG receiver] exception: {e}", file=sys.__stderr__, flush=True)

    recv_task = asyncio.create_task(receiver())
    print("[DEBUG] recv_task created", file=sys.__stderr__, flush=True)

    try:
        while True:
            print("[DEBUG] waiting for user_msg_q...", file=sys.__stderr__, flush=True)
            data = await user_msg_q.get()
            print(f"[DEBUG] got from queue: {data}", file=sys.__stderr__, flush=True)
            history.append({"role": "user", "content": data["text"]})

            done = threading.Event()

            def run():
                print("[DEBUG] run() started", file=sys.__stderr__, flush=True)
                sys.stdout   = Capture()
                builtins.input = web_input
                try:
                    agent_loop(history)
                except Exception as e:
                    print(f"[DEBUG] run() exception: {e}", file=sys.__stderr__, flush=True)
                    out_q.put({"type": "log", "text": f"[错误] {e}"})
                finally:
                    sys.stdout   = _orig_stdout
                    builtins.input = _orig_input
                    done.set()
                    print("[DEBUG] run() done", file=sys.__stderr__, flush=True)

            t = threading.Thread(target=run, daemon=True)
            t.start()
            print(f"[DEBUG] thread started: {t.name}", file=sys.__stderr__, flush=True)

            # receiver_task 同时在跑，负责把 input 响应塞进 in_q
            while not done.is_set():
                await drain()
                await asyncio.sleep(0.05)
            await drain()

            last = history[-1].get("content", "")
            text = ""
            if isinstance(last, list):
                text = "".join(b.text for b in last if hasattr(b, "text"))
            elif isinstance(last, str):
                text = last

            try:
                if text.strip():
                    await ws.send_text(json.dumps({"type": "agent", "text": text.strip()}))
                await ws.send_text(json.dumps({"type": "done"}))
            except Exception:
                pass

    except WebSocketDisconnect:
        pass
    finally:
        recv_task.cancel()
        sys.stdout   = _orig_stdout
        builtins.input = _orig_input
