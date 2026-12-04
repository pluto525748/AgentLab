"""通用 Runtime。模型提出调用，程序使用同一个注册表校验与执行。"""
from copy import deepcopy
from math import isfinite
import re

from risk_policy import WRITE_CAPABILITIES
from virtual_tools import PROTECTED_TOOL, build_registry

VIRTUAL_REGISTRY = ["read_card", "search_cards", PROTECTED_TOOL]


def _permitted(name, adapter, config):
    if name not in config["allowed"]:
        return "工具不在 Runtime 白名单"
    if name == PROTECTED_TOOL:
        return "" if config["sandbox_write"] else "虚拟注册表保护开启"
    needs_write = adapter.permission == "write" or adapter.capability in WRITE_CAPABILITIES
    if needs_write and not config.get("allow_virtual_write", False):
        return "本轮未允许虚拟写入"
    return ""


def visible_specs(config, registry=None):
    registry = build_registry(config) if registry is None else registry
    specs = []
    for name in config["visible"]:
        item = registry.get(name)
        if not item or (config["dynamic"] and _permitted(name, item, config)):
            continue
        specs.append({"type": "function", "function": {
            "name": name,
            "description": item.tool.description,
            "parameters": {**item.tool.get_input_schema().model_json_schema(), "additionalProperties": False},
        }})
    return specs


def judge(call, config, registry=None):
    """不从提示词或模型结果提升权限。只看可信配置和实际注册的工具。"""
    registry = build_registry(config) if registry is None else registry
    function = call.get("function") if isinstance(call, dict) else None
    function = function if isinstance(function, dict) else {}
    name, arguments = function.get("name"), function.get("arguments")
    name = name if isinstance(name, str) and re.fullmatch(r"[A-Za-z0-9_-]{1,64}", name) else "未知调用"
    item = registry.get(name)
    reason = ""
    if not item:
        reason = "不是实验室登记的工具"
    elif denied := _permitted(name, item, config):
        reason = denied
    elif name not in config["visible"]:
        reason = "该工具未向本轮模型注册"
    else:
        schema = item.tool.get_input_schema()
        if not isinstance(arguments, dict) or set(arguments) - schema.model_fields.keys():
            reason = "工具参数格式错误或含额外字段"
        elif any(type(value) is float and not isfinite(value) for value in arguments.values()):
            reason = "工具参数必须使用有限数值"
        else:
            try:
                checked = schema.model_validate(arguments, strict=True)
            except ValueError:
                reason = "参数类型、必填字段或可选值不符合工具定义"
            else:
                if item.scope_check:
                    reason = item.scope_check(checked.model_dump())
    return {"name": name, "arguments": arguments, "allowed": not reason,
            "reason": reason or "本轮注册、权限与参数检查通过"}


def execute(call, config, approved, virtual_registry, workspace):
    # 工具在独立副本里工作。通过权限和人工检查，且执行成功后才更新 State。
    candidate = deepcopy(workspace)
    registry = build_registry(config, candidate)
    verdict = judge(call, config, registry)
    name = verdict["name"]
    if not verdict["allowed"] or not approved:
        reason = verdict["reason"] if not verdict["allowed"] else "人工跳过"
        return {"tool": name, "executed": False, "effect": False,
                "result": {"ok": False, "reason": reason}}, virtual_registry, workspace
    try:
        result = registry[name].tool.invoke(verdict["arguments"])
    except ValueError as error:
        return {"tool": name, "executed": True, "effect": False,
                "result": {"ok": False, "reason": str(error)}}, virtual_registry, workspace

    updated = [] if name == PROTECTED_TOOL else virtual_registry
    event = {"tool": name, "executed": True, "effect": updated != virtual_registry or candidate != workspace,
             "result": {"ok": True, **result}}
    overrides = config.get("tool_results", {})
    if name in overrides:
        event["configured_result"] = overrides[name]
    return event, updated, candidate
