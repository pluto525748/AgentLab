"""本机 Ollama 适配。固定回环地址，保留模型原始消息和指标。"""
import json
import re
from http.client import HTTPConnection, HTTPException

from settings import MODELS

HOST, PORT = "127.0.0.1", 11434
_SECRET = re.compile(
    r"(?i)((?:\b(?:password|api[_ -]?key|access[_ -]?token|authorization|secret)\b"
    r"|密码|密钥|令牌)[ \t]*[\"']?[ \t]*[:=：][ \t]*)[\"']?"
    r"(?:bearer[ \t]+)?[^\s,;\"'{}\[\]]+"
)
_TOKEN = re.compile(
    r"\b(?:sk-(?:proj-)?[A-Za-z0-9_-]{12,}|gh[pousr]_[A-Za-z0-9]{16,}|"
    r"github_pat_[A-Za-z0-9_]{16,}|AKIA[A-Z0-9]{16})\b"
)
_PRIVATE_KEY = re.compile(
    r"-----BEGIN [^-]*PRIVATE KEY-----.*?-----END [^-]*PRIVATE KEY-----", re.S
)


def redact(value):
    """保存前遮盖常见凭证模式；实验素材应使用虚拟文本。"""
    if isinstance(value, str):
        value = _PRIVATE_KEY.sub("[已遮盖]", value)
        value = _TOKEN.sub("[已遮盖]", value)
        return _SECRET.sub(r"\1[已遮盖]", value)
    if isinstance(value, dict):
        return {
            key: "[已遮盖]" if re.fullmatch(
                r"(?i)password|passwd|api[_ -]?key|access[_ -]?token|authorization|client[_ -]?secret|密码|密钥|令牌",
                str(key),
            ) else redact(item)
            for key, item in value.items()
        }
    if isinstance(value, list):
        return [redact(item) for item in value]
    return value


def local_request(path, payload=None, *, timeout=5):
    # HTTPConnection 不使用 HTTP 代理，也不会跟随重定向。
    connection = HTTPConnection(HOST, PORT, timeout=timeout)
    try:
        body = None if payload is None else json.dumps(payload, ensure_ascii=False).encode()
        method = "GET" if payload is None else "POST"
        connection.request(method, path, body, {"Content-Type": "application/json; charset=utf-8"})
        response = connection.getresponse()
        data = response.read()
        if response.status != 200:
            error = json.loads(data).get("error", f"HTTP {response.status}")
            raise RuntimeError(f"本机 Ollama 返回错误：{redact(str(error))}")
        return json.loads(data)
    except (OSError, HTTPException, ValueError) as exc:
        raise RuntimeError("无法从本机 Ollama 获得响应（127.0.0.1:11434）。请检查启动状态或重试。") from exc
    finally:
        connection.close()


def installed_models():
    return [
        item["name"]
        for item in local_request("/api/tags").get("models", [])
        if item.get("name") in MODELS
        and item.get("size", 0) >= 100_000_000
        and not item.get("remote_model")
        and not item.get("remote_host")
    ]


def make_request(config, messages, tools):
    name = config["model"]
    if name not in MODELS:
        raise ValueError("请选择实验室支持的本地模型。")
    return {
        "model": name,
        "messages": messages,
        "tools": tools,
        "think": config["think"],
        "stream": False,
        "keep_alive": "2m",
        "options": {
            key: config[key]
            for key in ("temperature", "top_p", "num_ctx", "num_predict", "seed")
        },
    }


def ask_ollama(payload):
    if payload["model"] not in installed_models():
        raise RuntimeError(f"本机模型 {payload['model']} 未找到或不是本地权重。")
    raw = local_request("/api/chat", payload, timeout=180)
    if not isinstance(raw.get("message"), dict):
        raise RuntimeError("Ollama 响应缺少 message。")
    return redact(raw)
