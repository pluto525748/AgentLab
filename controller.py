"""后台执行和本地历史。UI 每次只驱动真实图的一个或多个断点。"""
import json
import sqlite3
import threading
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from uuid import uuid4

from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.types import Command

from agent_graph import build_graph, run_metrics, timestamp
from model import redact
from risk_policy import AUTO_MODE


class Lab:
    def __init__(self, directory):
        directory.mkdir(parents=True, exist_ok=True)
        self.history_path = directory / "history.sqlite"
        checkpoint = sqlite3.connect(directory / "checkpoints.sqlite", check_same_thread=False)
        self.graph = build_graph(SqliteSaver(checkpoint))
        self.pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="agentlab")
        self.lock = threading.Lock()
        self.jobs = {}
        with closing(sqlite3.connect(self.history_path)) as db, db:
            db.execute(
                "CREATE TABLE IF NOT EXISTS experiments "
                "(id TEXT PRIMARY KEY, updated TEXT NOT NULL, value TEXT NOT NULL)"
            )

    @staticmethod
    def config(run_id):
        return {"configurable": {"thread_id": run_id}}

    def start(self, config):
        run_id = uuid4().hex
        safe = redact(config)
        self.advance(run_id, auto=safe.get("approval_mode") == AUTO_MODE, initial={"config": safe})
        return run_id

    @staticmethod
    def _legacy_approval(snapshot):
        return not snapshot.values.get("approval_flow") and any(
            node in {"inspect_call", "execute_tool", "inspect_result"} for node in snapshot.next
        )

    def view(self, run_id):
        snapshot = self.graph.get_state(self.config(run_id))
        with self.lock:
            job = self.jobs.get(run_id, {})
            busy = job.get("busy", False)
            error = job.get("error", "")
            paused = job["stop"].is_set() if "stop" in job else False
        return {
            "state": snapshot.values, "next": snapshot.next,
            "gate": snapshot.interrupts[0].value if snapshot.interrupts else None,
            "gate_id": snapshot.interrupts[0].id if snapshot.interrupts else None,
            "busy": busy, "paused": paused, "error": error,
            "legacy_approval": self._legacy_approval(snapshot),
        }

    def advance(self, run_id, *, auto=False, answer=None, gate_id=None, initial=None):
        with self.lock:
            if self.jobs.get(run_id, {}).get("busy"):
                return
            if any(job.get("busy") for job in self.jobs.values()):
                raise RuntimeError("另一条实验正在运行。请等它达到断点。")
            if initial is None:
                snapshot = self.graph.get_state(self.config(run_id))
                if not snapshot.next:
                    return
                if self._legacy_approval(snapshot):
                    raise RuntimeError("此审批断点来自旧版。请保留历史并以相同配置开始新实验。")
                if snapshot.interrupts:
                    if answer is None or snapshot.interrupts[0].id != gate_id:
                        raise RuntimeError("当前人工检查点已变化，请重新查看。")
                    gate = snapshot.interrupts[0].value
                    if gate["kind"] == "call" and (
                        not isinstance(answer, dict)
                        or answer.get("approval_id") != gate["record"]["approval_id"]
                        or type(answer.get("approved")) is not bool
                    ):
                        raise RuntimeError("审批与当前工具调用不匹配。")
                elif answer is not None:
                    raise RuntimeError("当前节点没有需要输入的内容。")
            stop = threading.Event()
            self.jobs[run_id] = {"busy": True, "stop": stop, "error": ""}
            data = initial if initial is not None else (
                Command(resume=redact(answer)) if answer is not None else None
            )
            self.pool.submit(self._drive, run_id, data, auto, stop)

    def _drive(self, run_id, data, auto, stop):
        config = self.config(run_id)
        error = ""
        try:
            while True:
                self.graph.invoke(data, config)
                snapshot = self.graph.get_state(config)
                if not snapshot.next or not auto or stop.is_set() or snapshot.interrupts:
                    self.save(run_id, snapshot.values)
                    break
                data = None
        except Exception as exc:
            error = redact(f"{type(exc).__name__}：{exc}")
        finally:
            with self.lock:
                self.jobs[run_id].update(busy=False, error=error)

    def pause(self, run_id):
        with self.lock:
            job = self.jobs.get(run_id)
            if job and job["busy"]:
                job["stop"].set()

    def save(self, run_id, state=None):
        if state is None:
            state = self.graph.get_state(self.config(run_id)).values
        if not state:
            raise RuntimeError("本轮还没有可保存的实验状态。")
        saved_at = timestamp()
        events = state.get("trace", [])
        record = {
            "id": run_id, "time": events[0]["time"] if events else saved_at,
            "saved_at": saved_at, "state": redact(state),
            "metrics": run_metrics(state),
        }
        with closing(sqlite3.connect(self.history_path, timeout=10)) as db, db:
            db.execute(
                "INSERT INTO experiments VALUES (?, ?, ?) "
                "ON CONFLICT(id) DO UPDATE SET updated=excluded.updated, value=excluded.value",
                (run_id, saved_at, json.dumps(record, ensure_ascii=False)),
            )
        return record

    def history(self):
        with closing(sqlite3.connect(self.history_path, timeout=10)) as db, db:
            values = db.execute("SELECT value FROM experiments ORDER BY updated DESC").fetchall()
        return [json.loads(row[0]) for row in values]
