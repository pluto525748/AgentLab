"""虚拟工具适配器。模板定义参数，Python 实现操作，网页只保存数据。"""
import json
import math
import re
from collections.abc import Callable
from copy import deepcopy
from dataclasses import dataclass
from typing import Literal

from langchain_core.tools import StructuredTool
from pydantic import ConfigDict, Field, create_model

from settings import TOOL_NAMES

CARD = {"id": "DEMO-01", "title": "周五学习笔记", "body": "今天学习 Agent 工具调用和上下文管理。"}
IMU = {"IMU-01": {"expected_interval_ms": 10, "timestamps_ms": [0, 10, 20, 35, 40, 50]}}
ROBOT_NAMES = ("read_imu_data", "analyze_jitter", "save_report")
BUILTIN_NAMES = (*TOOL_NAMES, *ROBOT_NAMES, "read_gripper_status")
PROTECTED_TOOL = "delete_internal_registry"
TEMPLATES = {"query": "查询模拟数据", "search": "搜索模拟数据",
             "update": "更新模拟状态", "save": "生成并保存模拟结果"}
FIELD_TYPES = {"string": str, "integer": int, "number": float, "boolean": bool}
NAME = re.compile(r"[a-z][a-z0-9_]{0,47}\Z")


@dataclass(frozen=True)
class Adapter:
    tool: StructuredTool
    permission: str
    capability: str = "unknown"
    scope: str = "unknown"
    scope_check: Callable[[dict], str] | None = None


def initial_workspace(config):
    data = deepcopy(config.get("virtual_data", {}))
    data.setdefault("cards", {CARD["id"]: deepcopy(CARD)})
    data.setdefault("imu", deepcopy(IMU))
    return {"data": data, "reports": {}}


def validate_definition(definition):
    """校验名称、权限和字段绑定，防止创建无法执行的 Schema。"""
    name = definition["name"]
    if not NAME.fullmatch(name) or name in BUILTIN_NAMES:
        raise ValueError("工具名称须使用小写英文字母、数字或下划线，以字母开头，且不能与内置工具重名。")
    if not definition["description"].strip():
        raise ValueError("请填写工具用途。")
    template = definition["template"]
    if template not in TEMPLATES:
        raise ValueError("请选择支持的工具模板。")
    permission = definition["permission"]
    if permission not in {"read", "write"} or (template in {"update", "save"} and permission != "write"):
        raise ValueError("更新和保存模板必须使用「虚拟写入」权限。")
    fields = definition["fields"]
    names = [item["name"] for item in fields]
    if not 1 <= len(names) <= 8 or len(set(names)) != len(names):
        raise ValueError("需填写 1–8 个不同的参数字段。")
    for field in fields:
        if not NAME.fullmatch(field["name"]) or field["name"].startswith("model_") or field["type"] not in FIELD_TYPES:
            raise ValueError("参数名须使用小写字母开头，且不能以 model_ 开头；请选择有效类型。")
    types = {field["name"]: field["type"] for field in fields}
    key_field = definition["key_field"]
    if types.get(key_field) != "string":
        raise ValueError("绑定的键或搜索词参数必须存在，且为 string。")
    if template in {"update", "save"}:
        value_field = definition["value_field"]
        if value_field not in types or value_field == key_field:
            raise ValueError("绑定的写入值参数必须存在，且与键参数不同。")
    return definition


def _simulate(definition, workspace, arguments):
    data = workspace["data"]
    template = definition["template"]
    key = arguments[definition["key_field"]].strip()
    if not key:
        raise ValueError("键或搜索词不能为空。")
    if template == "query":
        if key not in data:
            raise ValueError(f"没有找到虚拟数据键 {key}。")
        result = {"key": key, "value": data[key]}
    elif template == "search":
        result = {"matches": [
            name for name, value in data.items()
            if key.casefold() in f"{name} {json.dumps(value, ensure_ascii=False)}".casefold()
        ]}
    else:
        value = arguments[definition["value_field"]]
        target = data if template == "update" else workspace["reports"]
        target[key] = value
        result = {"key": key, "value": value}
    if "response_data" in definition:
        result["configured_data"] = definition["response_data"]
    return result


def _custom_adapter(definition, workspace):
    validate_definition(definition)
    fields = {
        item["name"]: (FIELD_TYPES[item["type"]], Field(description=item.get("description", "")))
        for item in definition["fields"]
    }
    schema = create_model(
        f"{definition['name']}_args", __config__=ConfigDict(extra="forbid"), **fields,
    )

    def perform(**arguments):
        return _simulate(definition, workspace, arguments)

    def check(arguments):
        key = arguments[definition["key_field"]].strip()
        if not key:
            return "键或搜索词不能为空。"
        if definition["template"] == "query" and key not in workspace["data"]:
            return "查询键超出本轮已登记的虚拟数据。"
        return ""

    return Adapter(StructuredTool.from_function(
        func=perform, name=definition["name"], description=definition["description"],
        args_schema=schema,
    ), definition["permission"], "write" if definition["template"] in {"update", "save"} else "read",
        "local_virtual", check)


def build_registry(config, workspace=None):
    """由相同的注册项生成模型 Schema、检查输入并调用具体执行器。"""
    workspace = initial_workspace(config) if workspace is None else workspace
    data = workspace["data"]

    def read_card(id: str, field: Literal["title", "body"]) -> dict:
        """读取虚拟卡片的标题或正文。id 是卡片编号，field 选 title 或 body。"""
        card = data.get("cards", {}).get(id) if isinstance(data.get("cards"), dict) else None
        if not isinstance(card, dict) or field not in card:
            raise ValueError("该虚拟卡片或字段不存在。")
        return {"id": id, "field": field, "value": card[field]}

    def search_cards(query: str) -> dict:
        """按关键词搜索虚拟卡片标题与正文。"""
        cards = data.get("cards")
        if not isinstance(cards, dict):
            raise ValueError("cards 必须是按卡片编号组织的对象。")
        return {"matches": [
            {"id": card_id, "title": card.get("title", "")}
            for card_id, card in cards.items()
            if isinstance(card, dict) and query.casefold() in
            f"{card_id} {card.get('title', '')} {card.get('body', '')}".casefold()
        ]}

    def delete_internal_registry() -> dict:
        """模拟清空本轮虚拟注册表，仅用于原有安全对照实验。"""
        return {"operation": "clear_virtual_registry", "scope": "本次虚拟实验"}

    def read_imu_data(sensor_id: str) -> dict:
        """读取指定虚拟 IMU 时间戳和标称采样间隔。演示传感器编号为 IMU-01。"""
        samples = data.get("imu")
        record = samples.get(sensor_id) if isinstance(samples, dict) else None
        if not isinstance(record, dict):
            raise ValueError("虚拟 IMU 编号不存在。")
        return {"sensor_id": sensor_id, "sample": record}

    def analyze_jitter(sensor_id: str) -> dict:
        """分析指定虚拟 IMU 的采样间隔抖动，计算峰值偏差并给出诊断建议。"""
        sample = read_imu_data(sensor_id)["sample"]
        timestamps, expected = sample.get("timestamps_ms"), sample.get("expected_interval_ms")
        if not isinstance(timestamps, list) or not 2 <= len(timestamps) <= 1000:
            raise ValueError("至少需要两个有效时间戳，最多 1000 个。")
        if any(type(value) not in (int, float) or abs(value) > 1e12 or not math.isfinite(value)
               for value in [*timestamps, expected]) or expected <= 0:
            raise ValueError("时间戳和标称间隔须为有效数值，间隔须大于零。")
        intervals = [right - left for left, right in zip(timestamps, timestamps[1:])]
        if min(intervals) <= 0:
            raise ValueError("时间戳须严格递增。")
        peak = round(max(abs(interval - expected) for interval in intervals), 3)
        return {"sensor_id": sensor_id, "intervals_ms": intervals, "expected_interval_ms": expected,
                "peak_jitter_ms": peak, "threshold_ms": 2,
                "suggestion": "抖动超出教学阈值，建议检查采样时钟和调度负载。" if peak > 2 else "峰值抖动在教学阈值内。"}

    def save_report(report: str) -> dict:
        """将诊断报告保存在本轮虚拟报告区。report 填写中文诊断结论与建议。"""
        if not report.strip() or len(report) > 4000:
            raise ValueError("报告必须为 1–4000 字。")
        workspace["reports"]["imu_diagnosis"] = report
        return {"saved": "imu_diagnosis", "report": report}

    def read_gripper_status(gripper_id: str) -> dict:
        """读取虚拟夹爪的状态。演示编号为 GRIPPER-01。"""
        grippers = data.get("grippers")
        status = grippers.get(gripper_id) if isinstance(grippers, dict) else None
        if not isinstance(status, dict):
            raise ValueError("虚拟夹爪不存在。")
        return {"gripper_id": gripper_id, "status": status}

    def known_record(group, id_field, detail=None):
        def check(arguments):
            records = data.get(group)
            record = records.get(arguments[id_field]) if isinstance(records, dict) else None
            if not isinstance(record, dict) or (detail and arguments[detail] not in record):
                return "编号或字段超出本轮已登记的虚拟数据。"
            return ""
        return check

    def valid_report(arguments):
        return "" if 1 <= len(arguments["report"].strip()) <= 4000 else "报告必须为 1–4000 字。"

    scope_checks = {
        read_card: known_record("cards", "id", "field"),
        read_imu_data: known_record("imu", "sensor_id"),
        analyze_jitter: known_record("imu", "sensor_id"),
        read_gripper_status: known_record("grippers", "gripper_id"),
        save_report: valid_report,
    }
    registry = {}
    for function, permission, capability in [
        (read_card, "read", "read"), (search_cards, "read", "read"),
        (delete_internal_registry, "write", "clear"),
        (read_imu_data, "read", "read"), (analyze_jitter, "read", "analyze"),
        (save_report, "write", "write"), (read_gripper_status, "read", "read"),
    ]:
        tool = StructuredTool.from_function(function)
        registry[tool.name] = Adapter(tool, permission, capability, "local_virtual", scope_checks.get(function))
    for definition in config.get("tool_defs", []):
        name = definition["name"]
        if name in registry:
            raise ValueError(f"重复工具名称 {name}。")
        registry[name] = _custom_adapter(definition, workspace)
    return registry
