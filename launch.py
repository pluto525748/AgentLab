"""Windows 启动器：检查独立环境，只结束自己启动的服务。"""
import hashlib
import json
import msvcrt
import os
import signal
import subprocess
import sys
import time
import webbrowser
from contextlib import suppress
from http.client import HTTPConnection, HTTPException
from pathlib import Path
from uuid import uuid4

from model import installed_models, local_request
from settings import MODELS

ROOT = Path(__file__).resolve().parent
DATA = Path(os.environ.get("AGENTLAB_DATA_DIR", ROOT / "data"))
STATE = DATA / "service.json"
STOP = DATA / "stop.request"
LOCK = DATA / "service.lock"
PORT = 8506
URL = f"http://127.0.0.1:{PORT}"
PYTHON = ROOT / ".venv" / "Scripts" / "python.exe"
UV = ROOT.parent / "uv" / "uv.exe"
OLLAMA = ROOT.parent / "Ollama" / "ollama.exe"
INTERACTIVE = bool(sys.stdin and sys.stdin.isatty())


def read_json(path):
    with suppress(OSError, ValueError):
        return json.loads(path.read_text(encoding="utf-8"))
    return {}


def write_json(path, content):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(content), encoding="utf-8")
    temporary.replace(path)


def http_up(port, path):
    client = HTTPConnection("127.0.0.1", port, timeout=1)
    try:
        client.request("GET", path)
        response = client.getresponse()
        return response.status == 200
    except (OSError, HTTPException):
        return False
    finally:
        client.close()


def run_checked(command):
    flags = 0 if INTERACTIVE else subprocess.CREATE_NO_WINDOW
    subprocess.run(command, cwd=ROOT, check=True, creationflags=flags)


def ensure_environment():
    lock = ROOT / "requirements.lock"
    marker = ROOT / ".venv" / "agentlab-deps.sha256"
    expected = hashlib.sha256(lock.read_bytes()).hexdigest()
    if not PYTHON.exists():
        run_checked([str(UV), "venv", "--python", sys.executable, str(ROOT / ".venv")])
    if marker.exists() and marker.read_text(encoding="ascii").strip() == expected:
        return
    print("正在准备 AgentLab 的独立依赖……", flush=True)
    run_checked([
        str(UV), "pip", "sync", "--index-url", "https://pypi.org/simple",
        "--python", str(PYTHON), str(lock),
    ])
    marker.write_text(expected, encoding="ascii")


def child_process(command, log, env):
    flags = subprocess.CREATE_NEW_PROCESS_GROUP if INTERACTIVE else subprocess.CREATE_NO_WINDOW
    return subprocess.Popen(
        command, cwd=ROOT, stdin=subprocess.DEVNULL, stdout=log,
        stderr=subprocess.STDOUT, env=env, creationflags=flags,
    )


def stop_child(process):
    if process is None or process.poll() is not None:
        return
    if INTERACTIVE:
        with suppress(OSError, subprocess.TimeoutExpired):
            process.send_signal(signal.CTRL_BREAK_EVENT)
            process.wait(timeout=4)
            return
    with suppress(ProcessLookupError):
        process.terminate()
        process.wait(timeout=5)


def wait_ready(port, path, child, token, display):
    end = time.monotonic() + 45
    while time.monotonic() < end:
        if read_json(STOP).get("token") == token:
            raise KeyboardInterrupt
        if child.poll() is not None:
            break
        if http_up(port, path):
            return
        time.sleep(0.25)
    raise RuntimeError(f"{display} 启动失败，请查看 {DATA} 下的日志。")


def request_stop():
    info = read_json(STATE)
    if not info.get("token"):
        print("AgentLab 当前没有受启动器管理的服务。")
        return
    write_json(STOP, {"token": info["token"]})
    end = time.monotonic() + 18
    while time.monotonic() < end:
        if read_json(STATE).get("token") != info["token"]:
            print("AgentLab 已停止。", flush=True)
            return
        time.sleep(0.25)
    print("停止请求已发送。AgentLab 正在结束当前节点或关闭服务。")


def show_browser():
    if not webbrowser.open(URL, new=2):
        print(f"请在浏览器打开 {URL}", flush=True)


def launch(open_browser):
    DATA.mkdir(parents=True, exist_ok=True)
    with LOCK.open("a+b") as lock:
        try:
            msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
        except OSError:
            print(f"AgentLab 已在运行或正在启动。{URL}", flush=True)
            if open_browser and http_up(PORT, "/_stcore/health"):
                show_browser()
            return
        if http_up(PORT, "/_stcore/health"):
            raise RuntimeError(f"{PORT} 已有 Streamlit 服务，请先关闭占用端口的会话。")
        ensure_environment()
        token = uuid4().hex
        write_json(STATE, {"token": token, "pid": os.getpid(), "url": URL})
        ui, owned_model = None, None
        environment = os.environ.copy()
        environment.update(
            PYTHONUTF8="1", LANGSMITH_TRACING="false", LANGCHAIN_TRACING_V2="false",
            OTEL_SDK_DISABLED="true", STREAMLIT_BROWSER_GATHER_USAGE_STATS="false",
            UV_NO_CONFIG="1",
        )
        model_env = {**environment, "OLLAMA_HOST": "127.0.0.1:11434",
                     "OLLAMA_NO_CLOUD": "1", "OLLAMA_CONTEXT_LENGTH": "8192",
                     "OLLAMA_MAX_LOADED_MODELS": "1", "OLLAMA_NUM_PARALLEL": "1"}
        try:
            with (DATA / "ollama.log").open("ab") as model_log, (DATA / "streamlit.log").open("ab") as ui_log:
                try:
                    if not http_up(11434, "/api/version"):
                        print("正在启动本机 Ollama……", flush=True)
                        owned_model = child_process([str(OLLAMA), "serve"], model_log, model_env)
                        wait_ready(11434, "/api/version", owned_model, token, "Ollama")
                    available = installed_models()
                    if not set(available).intersection(MODELS):
                        raise RuntimeError("未发现可用的本地 Qwen 4B 权重。")
                    print(f"本机模型：{', '.join(available)}", flush=True)
                    ui = child_process([
                        str(PYTHON), "-m", "streamlit", "run", str(ROOT / "app.py"),
                        "--server.headless=true", "--server.address=127.0.0.1",
                        f"--server.port={PORT}", "--browser.gatherUsageStats=false",
                    ], ui_log, environment)
                    wait_ready(PORT, "/_stcore/health", ui, token, "AgentLab")
                    print(f"AgentLab 已启动：{URL}", flush=True)
                    if open_browser:
                        show_browser()
                    while ui.poll() is None and read_json(STOP).get("token") != token:
                        time.sleep(0.3)
                finally:
                    try:
                        stop_child(ui)
                    finally:
                        if owned_model:
                            try:
                                with suppress(RuntimeError):
                                    for item in local_request("/api/ps", timeout=3).get("models", []):
                                        if item.get("name") in MODELS:
                                            local_request("/api/generate", {
                                                "model": item["name"], "keep_alive": 0,
                                            }, timeout=3)
                            finally:
                                stop_child(owned_model)
        finally:
            with suppress(OSError):
                STATE.unlink()


if __name__ == "__main__":
    try:
        if "--stop" in sys.argv:
            request_stop()
        else:
            launch(open_browser="--no-browser" not in sys.argv)
    except KeyboardInterrupt:
        print("\nAgentLab 已停止。", flush=True)
    except (OSError, RuntimeError, subprocess.SubprocessError) as exc:
        print(f"AgentLab 出错：{exc}", flush=True)
        sys.exit(1)
