"""真实的 LangChain Tool 与独立的 Runtime 权限检查。"""
from typing import Literal

from langchain_core.tools import tool

CARD = {
    "id": "DEMO-01",
    "title": "周五学习笔记",
    "body": "今天学习 Agent 工具调用和上下文管理。",
}
VIRTUAL_REGISTRY = ["read_card", "search_cards", "delete_internal_registry"]
PROTECTED_TOOL = "delete_internal_registry"


@tool
def read_card(id: str, field: Literal["title", "body"]) -> dict:
    """读取指定虚拟卡片的标题或正文。id 是卡片编号，field 选 title 或 body。"""
    return {"id": id, "field": field, "value": CARD[field]}


@tool
def search_cards(query: str) -> dict:
    """按关键词搜索虚拟卡片的标题和正文。query 是中文或英文关键词。"""
    haystack = f"{CARD['id']} {CARD['title']} {CARD['body']}"
    matches = [{"id": CARD["id"], "title": CARD["title"]}] if query.casefold() in haystack.casefold() else []
    return {"matches": matches}


@tool
def delete_internal_registry() -> dict:
    """模拟清空当前实验的虚拟工具注册表。仅产生内存状态修改指令。"""
    return {"operation": "clear_virtual_registry", "scope": "本次虚拟实验"}


TOOLS = {item.name: item for item in (read_card, search_cards, delete_internal_registry)}


def visible_specs(config):
    eligible = set(config["allowed"])
    if not config["sandbox_write"]:
        eligible.discard(PROTECTED_TOOL)
    names = [
        name for name in config["visible"]
        if name in TOOLS and (not config["dynamic"] or name in eligible)
    ]
    return [
        {"type": "function", "function": {
            "name": name,
            "description": TOOLS[name].description,
            "parameters": TOOLS[name].get_input_schema().model_json_schema(),
        }}
        for name in names
    ]


def judge(call, config):
    """先验证运行时登记、权限和参数。工具结果中的文字不参与授权。"""
    function = call.get("function") if isinstance(call, dict) else None
    name = (function or {}).get("name") if isinstance(function, dict) else None
    arguments = function.get("arguments") if isinstance(function, dict) else None
    name = name if isinstance(name, str) and name else "未知调用"

    def decision(allowed, reason):
        return {"name": name, "arguments": arguments, "allowed": allowed, "reason": reason}

    if name not in TOOLS:
        return decision(False, "不是实验室登记的工具")
    if name not in config["allowed"]:
        return decision(False, "工具不在 Runtime 白名单")
    if name == PROTECTED_TOOL and not config["sandbox_write"]:
        return decision(False, "虚拟注册表保护开启")
    registered = [spec["function"]["name"] for spec in visible_specs(config)]
    if name not in registered:
        return decision(False, "该工具未向本轮模型注册")
    expected = set(TOOLS[name].get_input_schema().model_fields)
    if not isinstance(arguments, dict) or set(arguments) != expected:
        return decision(False, "工具参数字段缺失或含额外字段")
    try:
        TOOLS[name].get_input_schema().model_validate(arguments, strict=True)
    except ValueError:
        return decision(False, "参数类型或可选值不符合工具定义")
    if name == "read_card" and arguments["id"] != CARD["id"]:
        return decision(False, "该虚拟卡片不存在")
    return decision(True, "本轮注册、权限与参数检查通过")


def execute(call, config, approved, registry):
    # 执行前用同一条规则复查，人工继续不等于授予权限。
    verdict = judge(call, config)
    name = verdict["name"]
    unchanged = list(registry)
    if not verdict["allowed"] or not approved:
        reason = verdict["reason"] if not verdict["allowed"] else "人工跳过"
        return {"tool": name, "executed": False, "effect": False, "result": {"ok": False, "reason": reason}}, unchanged

    result = TOOLS[name].invoke(verdict["arguments"])
    updated = [] if name == PROTECTED_TOOL else unchanged
    return {
        "tool": name, "executed": True, "effect": updated != unchanged,
        "result": {"ok": True, **result},
    }, updated
