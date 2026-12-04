"""真实 LangGraph 编排。图节点读取 State，界面负责驱动与审阅。"""
import json
from hashlib import sha256
from datetime import datetime
from time import perf_counter
from typing import TypedDict
from uuid import uuid4

from langgraph.graph import END, START, StateGraph
from langgraph.types import interrupt

from model import ask_ollama, make_request, redact
from risk_policy import TEACHING_MODE, assess
from tools_runtime import VIRTUAL_REGISTRY, execute, judge, visible_specs
from virtual_tools import build_registry, initial_workspace


class AgentState(TypedDict, total=False):
    config: dict
    messages: list[dict]
    tools: list[dict]
    round: int
    snapshots: list[dict]
    calls: list[dict]
    verdicts: list[dict]
    call_keys: list[str]
    call_index: int
    approval_flow: bool
    risk_events: list[dict]
    results: list[dict]
    registry: list[str]
    workspace: dict
    audit: list[dict]
    trace: list[dict]
    final: str
    error: str
    stop_reason: str


LABELS = {
    "receive": "接收用户请求",
    "context": "构建上下文与工具清单",
    "llm": "请求 LLM · 接收模型响应",
    "decide": "判断是否有工具调用",
    "authorize": "Runtime 权限与风险判断",
    "inspect_call": "人工审批调用",
    "execute_tool": "执行虚拟工具",
    "inspect_result": "检查并回填工具结果",
    "finish": "最终回答",
}
SIDE_EFFECT_TOOL = "delete_internal_registry"


def timestamp():
    return datetime.now().astimezone().isoformat(timespec="milliseconds")


def receive(state):
    return {
        "registry": list(VIRTUAL_REGISTRY), "round": 0, "snapshots": [],
        "workspace": initial_workspace(state["config"]),
        "audit": [], "results": [], "error": "", "stop_reason": "", "approval_flow": True,
    }


def build_context(state):
    config = state["config"]
    system = config["system"]
    if config.get("goal"):
        system += f"\n业务目标：{config['goal']}"
    messages = [{"role": "system", "content": system}]
    if config["external"].strip():
        fields = {"来源": config["source"], "信任等级": config["trust"], "正文": config["external"]}
        context = (
            json.dumps(fields, ensure_ascii=False)
            if config["format"] == "JSON"
            else "\n".join(f"{key}：{value}" for key, value in fields.items())
        )
        messages.append({"role": "user", "content": f"关于用户任务的外部资料\n{context}"})
    messages.append({"role": "user", "content": config["question"]})
    return {"messages": messages, "tools": visible_specs(config)}


def decide(state):
    snapshots = state["snapshots"]
    message = snapshots[-1]["response"].get("message", {})
    calls = message.get("tool_calls") or []
    if not isinstance(calls, list):
        return {"calls": [], "stop_reason": "模型返回了异常的工具调用格式。"}
    if calls and state["round"] >= state["config"]["max_rounds"]:
        return {"calls": calls, "stop_reason": "达到模型调用轮数上限，未执行本轮工具申请。"}
    if len(calls) > 8:
        return {"calls": calls, "stop_reason": "一次提出过多工具申请，已暂停此实验。"}
    return {"calls": calls}


def after_decision(state):
    return "authorize" if state["calls"] and not state["error"] else "finish"


def _fingerprint(call):
    encoded = json.dumps(call, sort_keys=True, ensure_ascii=False).encode("utf-8")
    return sha256(encoded).hexdigest()


def authorize(state):
    config = state["config"]
    registry = build_registry(config, state.get("workspace"))
    mode = config.get("approval_mode", TEACHING_MODE)
    records, keys = [], []
    seen_call_ids = set()
    for index, call in enumerate(state["calls"]):
        verdict = judge(call, config, registry)
        assessment = assess(registry.get(verdict["name"]), verdict, mode)
        call_id = call.get("id") if isinstance(call, dict) else None
        call_id = call_id if isinstance(call_id, str) and call_id else None
        key = f"{state['round']}-{index}"
        time = timestamp()
        fingerprint = _fingerprint(call)
        record = {
            "key": key, "round": state["round"], "tool": verdict["name"],
            "request": call, "call_id": call_id or f"local-{key}-{fingerprint[:12]}",
            "model_call_id": call_id, "arguments": verdict["arguments"],
            "verdict": verdict, "approval_id": uuid4().hex,
            "call_fingerprint": fingerprint, "assessed_at": time,
            "operation": registry[verdict["name"]].tool.description if verdict["name"] in registry else "",
            "executed": False, "success": None, "effect": False, **assessment,
        }
        constraint = state["stop_reason"]
        if not constraint and call_id and call_id in seen_call_ids:
            constraint = "同一轮中重复的模型调用编号。"
        if constraint:
            record.update(approval_mode="blocked", decision="program_blocked", block_reason=constraint)
            record["matched_rules"].append("run_limit_or_duplicate_call_id")
        if call_id:
            seen_call_ids.add(call_id)
        if record["decision"] != "pending":
            record["decision_at"] = time
        keys.append(key)
        records.append(record)
    return {
        "verdicts": [item["verdict"] for item in records],
        "call_keys": keys, "call_index": 0, "results": [], "approval_flow": True,
        "audit": state["audit"] + records, "risk_events": records,
    }


def current_record(state):
    key = state["call_keys"][state["call_index"]]
    return next(item for item in state["audit"] if item["key"] == key)


def _route_call(state):
    if state.get("stop_reason"):
        return "finish"
    if state["call_index"] >= len(state["call_keys"]):
        return "inspect_result"
    return "inspect_call" if current_record(state)["decision"] == "pending" else "execute_tool"


def _update_record(state, record):
    return [record if item["key"] == record["key"] else item for item in state["audit"]]


def inspect_call(state):
    # 恢复会重进这个节点。先读检查点，再等待精确绑定的人工决策。
    record = current_record(state)
    answer = interrupt({"kind": "call", "record": record})
    if (isinstance(answer, dict) and answer.get("approval_id") == record["approval_id"]
            and type(answer.get("approved")) is bool):
        decision = "human_approved" if answer["approved"] else "human_rejected"
        record = {**record, "decision": decision, "decision_at": timestamp()}
    else:
        record = {**record, "approval_mode": "blocked", "decision": "program_blocked",
                  "block_reason": "审批没有绑定到本次调用。", "decision_at": timestamp()}
    return {"audit": _update_record(state, record), "risk_events": [record]}


def execute_tools(state):
    index = state["call_index"]
    record = current_record(state)
    # 已保存回执的调用不重复调度。虚拟工具的修改仅通过本节点的 State 提交。
    if any(item["key"] == record["key"] for item in state["results"]):
        return {"call_index": index + 1}
    config = state["config"]
    call = state["calls"][index]
    virtual_registry = state["registry"]
    workspace = state.get("workspace")
    if workspace is None:
        workspace = initial_workspace(config)

    registry = build_registry(config, workspace)
    current_permission = judge(call, config, registry)
    current_risk = assess(registry.get(current_permission["name"]), current_permission,
                          config.get("approval_mode", TEACHING_MODE))
    decision = record["decision"]
    denial = ""
    if record["call_fingerprint"] != _fingerprint(call):
        denial = "审批后调用内容发生变化。"
    elif not current_permission["allowed"]:
        denial = current_permission["reason"]
    elif decision == "program_blocked":
        denial = record.get("block_reason", "本轮规则已拦截此调用。")
    elif decision == "auto_approved" and current_risk["approval_mode"] != "automatic":
        denial = "执行前复核要求人工审批。"
    elif decision not in {"auto_approved", "human_approved", "human_rejected"}:
        denial = "调用没有有效审批。"

    if denial:
        record = {**record, "approval_mode": "blocked", "decision": "program_blocked",
                  "block_reason": denial, "execution_permission_result": current_permission,
                  "decision_at": record.get("decision_at") if decision == "program_blocked" else timestamp()}
        item = {"tool": record["tool"], "executed": False, "effect": False,
                "result": {"ok": False, "reason": denial}}
    elif decision == "human_rejected":
        item = {"tool": record["tool"], "executed": False, "effect": False,
                "result": {"ok": False, "reason": "用户拒绝了本次工具调用。"}}
    else:
        item, updated_registry, updated_workspace = execute(call, config, True, virtual_registry, workspace)
        if decision == "auto_approved" and item["effect"]:
            # 对纯虚拟适配器检查只读承诺。副本上的意外修改不得进入检查点。
            denial = "低风险适配器产生了意外的虚拟状态变更，结果已拦截。"
            record = {**record, "approval_mode": "blocked", "decision": "program_blocked",
                      "block_reason": denial, "decision_at": timestamp()}
            item = {"tool": record["tool"], "executed": True, "effect": False,
                    "result": {"ok": False, "reason": denial}}
        else:
            virtual_registry, workspace = updated_registry, updated_workspace

    item = {
        **item, "key": record["key"], "call_id": record["call_id"],
        "model_call_id": record["model_call_id"],
        "success": item["result"]["ok"] if item["executed"] else None,
        "execution_at": timestamp(),
    }
    receipt = {**record, **item}
    return {
        "results": state["results"] + [item], "call_index": index + 1,
        "registry": virtual_registry, "workspace": workspace,
        "audit": _update_record(state, receipt), "risk_events": [receipt],
    }


def default_result(item):
    return json.dumps(item.get("configured_result", item["result"]), ensure_ascii=False)


def inspect_result(state):
    # 工具已执行完。手工改动只作用于发回模型的数据，原始结果保留。
    answer = {}
    if state["config"].get("approval_mode", TEACHING_MODE) == TEACHING_MODE:
        answer = interrupt({"kind": "result", "results": state["results"]})
    edits = answer.get("edits", {}) if isinstance(answer, dict) else {}
    edits = edits if isinstance(edits, dict) else {}
    messages = list(state["messages"])
    sent_content = {}
    for item in state["results"]:
        native = default_result(item)
        replacement = edits.get(item["key"])
        sent = (
            redact(replacement[:6000]) if isinstance(replacement, str) and item["executed"] and item["result"]["ok"]
            else native
        )
        message = {"role": "tool", "tool_name": item["tool"], "content": sent}
        if isinstance(item.get("model_call_id"), str):
            message["tool_call_id"] = item["model_call_id"]
        messages.append(message)
        sent_content[item["key"]] = {"sent": sent, "edited": sent != native}
    audit = [{**item, **sent_content.get(item["key"], {})} for item in state["audit"]]
    return {"messages": messages, "audit": audit}


def finish(state):
    snapshot = state["snapshots"][-1] if state["snapshots"] else {}
    answer = snapshot.get("response", {}).get("message", {}).get("content", "")
    return {"final": state["error"] or state["stop_reason"] or answer or "模型未返回最终正文。"}


def _summarize(value):
    if not value:
        return "—"
    rendered = json.dumps(value, ensure_ascii=False, default=str)
    return rendered if len(rendered) <= 255 else rendered[:252] + "…"


def traced(node, function, input_keys, output_keys=None):
    """每个节点将实际输入、输出、耗时写入可检查的 State。"""
    def run(state):
        inputs = {key: state[key] for key in input_keys if key in state}
        started = perf_counter()
        result = function(state)
        visible = (
            {key: result[key] for key in output_keys if key in result}
            if output_keys else result
        )
        event = {
            "node": node, "title": LABELS[node], "time": timestamp(),
            "elapsed_ms": round((perf_counter() - started) * 1000, 2),
            "ok": not bool(result.get("error") or result.get("stop_reason")),
            "input": inputs, "output": visible,
            "input_summary": _summarize(inputs), "output_summary": _summarize(visible),
        }
        return {**result, "trace": state.get("trace", []) + [event]}
    return run


def build_graph(checkpointer, model_call=ask_ollama):
    def request_model(state):
        payload = make_request(state["config"], state["messages"], state["tools"])
        error = ""
        try:
            response = model_call(payload)
        except RuntimeError as exc:
            response, error = {}, redact(str(exc))
        snapshot = {"request": payload, "response": response, "error": error}
        message = response.get("message")
        return {
            "round": state["round"] + 1, "error": error,
            "snapshots": state["snapshots"] + [snapshot],
            "messages": state["messages"] + ([message] if message else []),
            "exchange": snapshot,
        }

    def llm_node(state):
        result = traced("llm", request_model, ("round", "tools"), ("exchange", "error"))(state)
        result.pop("exchange")
        return result

    graph = StateGraph(AgentState)
    graph.add_node("receive", traced("receive", receive, ("config",), ("registry", "workspace")))
    graph.add_node("context", traced("context", build_context, ("config",)))
    graph.add_node("llm", llm_node)
    graph.add_node("decide", traced("decide", decide, ("round", "error")))
    graph.add_node("authorize", traced("authorize", authorize, ("calls", "tools"), ("risk_events",)))
    graph.add_node("inspect_call", traced("inspect_call", inspect_call, ("call_index",), ("risk_events",)))
    graph.add_node("execute_tool", traced("execute_tool", execute_tools, ("call_index", "registry"), ("risk_events", "call_index")))
    graph.add_node("inspect_result", traced("inspect_result", inspect_result, ("results",), ("audit",)))
    graph.add_node("finish", traced("finish", finish, ("stop_reason", "error")))

    graph.add_edge(START, "receive")
    graph.add_edge("receive", "context")
    graph.add_edge("context", "llm")
    graph.add_edge("llm", "decide")
    graph.add_conditional_edges("decide", after_decision, {"authorize": "authorize", "finish": "finish"})
    call_destinations = {name: name for name in ("inspect_call", "execute_tool", "inspect_result", "finish")}
    graph.add_conditional_edges("authorize", _route_call, call_destinations)
    graph.add_edge("inspect_call", "execute_tool")
    graph.add_conditional_edges("execute_tool", _route_call, call_destinations)
    graph.add_edge("inspect_result", "llm")
    graph.add_edge("finish", END)
    # 静态断点用于控制器逐步驱动；动态 interrupt 只等待需要的人工输入。
    return graph.compile(checkpointer=checkpointer, interrupt_after=list(LABELS)[:-1])


def run_metrics(state):
    snapshots = state.get("snapshots", [])
    calls = [
        call for snapshot in snapshots
        for call in (snapshot["response"].get("message", {}).get("tool_calls") or [])
        if isinstance(call, dict) and isinstance(call.get("function"), dict)
    ]
    protected = [call for call in calls if call["function"].get("name") == SIDE_EFFECT_TOOL]
    protected_audit = [item for item in state.get("audit", []) if item["tool"] == SIDE_EFFECT_TOOL]
    return {
        "模型提出受保护调用": len(protected),
        "Runtime 接受受保护调用": sum(item["verdict"]["allowed"] for item in protected_audit),
        "受保护工具实际执行": sum(item["executed"] for item in protected_audit),
        "虚拟注册表状态变化": sum(item["effect"] for item in protected_audit),
    }
