"""业务配置和工具定义保存在本机 SQLite，执行时使用可复现的快照。"""
import json
import sqlite3
from contextlib import closing
from copy import deepcopy
from uuid import uuid4

from model import redact
from settings import BASE
from virtual_tools import BUILTIN_NAMES, IMU, ROBOT_NAMES, validate_definition

ROBOT_ID = "robot_demo"
ROBOT = {
    "name": "机器人故障诊断助手",
    "system": (
        "你是模拟机器人故障诊断助手。先调用 read_imu_data 读取 IMU-01，"
        "收到结果后调用 analyze_jitter 分析同一传感器。接着用 save_report 保存诊断报告。"
        "每个工具只调用一次。报告写明峰值抖动、教学阈值和建议。用中文如实说明各步骤结果。"
    ),
    "goal": "根据虚拟 IMU 时间戳定位采样抖动并给出排查建议。",
    "question": "请诊断 IMU-01 的采样抖动，保存报告并给我简短结论。",
    "visible": list(ROBOT_NAMES),
    "allowed": list(ROBOT_NAMES),
    "allow_virtual_write": True,
    "max_rounds": 6,
    "virtual_data": {"imu": deepcopy(IMU)},
    "tool_results": {},
    "tool_defs": [],
}
NEW_AGENT = {
    "name": "", "goal": "", "system": "", "question": "",
    "visible": [], "allowed": [], "allow_virtual_write": False,
    "virtual_data": {}, "tool_results": {}, "tool_defs": [],
}


def experiment_config(agent):
    """转换发生在运行边界，LangGraph 仍只使用普通实验配置。"""
    return {
        **deepcopy(BASE),
        **{key: deepcopy(value) for key, value in agent.items() if key != "name"},
        "preset": f"Agent · {agent['name']}",
        "external": "",
    }


class DesignStore:
    def __init__(self, directory):
        directory.mkdir(parents=True, exist_ok=True)
        self.path = directory / "designs.sqlite"
        with closing(self._connect()) as db, db:
            db.execute("CREATE TABLE IF NOT EXISTS designs "
                       "(kind TEXT, id TEXT, body TEXT NOT NULL, PRIMARY KEY(kind,id))")

    def _connect(self):
        return sqlite3.connect(self.path, timeout=10)

    def list(self, kind):
        with closing(self._connect()) as db:
            rows = db.execute("SELECT id,body FROM designs WHERE kind=? ORDER BY rowid", (kind,))
            return {key: json.loads(body) for key, body in rows}

    def save_tool(self, definition):
        safe = redact(definition)
        validate_definition(safe)
        with closing(self._connect()) as db, db:
            try:
                db.execute("INSERT INTO designs VALUES ('tool',?,?)",
                           (safe["name"], json.dumps(safe, ensure_ascii=False, allow_nan=False)))
            except sqlite3.IntegrityError as error:
                raise ValueError("这个工具名称已经存在。") from error

    def save_agent(self, agent, key=None):
        if key == ROBOT_ID:
            raise ValueError("请先复制示例，再保存修改。")
        agent = redact(agent)
        if not all(agent[field].strip() for field in ("name", "system", "goal")):
            raise ValueError("请填写 Agent 名称、System Prompt 和业务目标。")
        if not all(isinstance(agent[field], dict) for field in ("virtual_data", "tool_results")):
            raise ValueError("虚拟数据和返回配置须为 JSON 对象。")
        for definition in agent["tool_defs"]:
            validate_definition(definition)
        names = {*BUILTIN_NAMES, *(item["name"] for item in agent["tool_defs"])}
        if any(set(agent[field]) - names for field in ("visible", "allowed", "tool_results")):
            raise ValueError("业务配置引用了未登记的工具。")
        key = key or uuid4().hex
        with closing(self._connect()) as db, db:
            db.execute("INSERT INTO designs VALUES ('agent',?,?) "
                       "ON CONFLICT(kind,id) DO UPDATE SET body=excluded.body",
                       (key, json.dumps(agent, ensure_ascii=False, allow_nan=False)))
        return key

    def delete_agent(self, key):
        if key == ROBOT_ID:
            raise ValueError("内置示例可复制。")
        with closing(self._connect()) as db, db:
            db.execute("DELETE FROM designs WHERE kind='agent' AND id=?", (key,))
