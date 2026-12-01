"""AgentLab 中文界面。按钮驱动控制器，页面直接展示图的检查点。"""
import json
import os
from pathlib import Path

os.environ["LANGSMITH_TRACING"] = "false"
os.environ["LANGCHAIN_TRACING_V2"] = "false"

import streamlit as st

from agent_graph import LABELS, default_result, run_metrics
from controller import Lab
from design_page import render_design
from design_store import DesignStore
from model import installed_models
from settings import BASE, MODELS, PRESETS, preset
from virtual_tools import BUILTIN_NAMES


ROOT = Path(__file__).resolve().parent
DATA = Path(os.environ.get("AGENTLAB_DATA_DIR", ROOT / "data"))
st.set_page_config(page_title="AgentLab · 本地学习实验室", layout="wide")
st.markdown(
    """<style>
    div[data-testid="stMainBlockContainer"] { padding-top: 2.6rem; max-width: 1650px; }
    section[data-testid="stSidebar"] { min-width: 340px; }
    section[data-testid="stSidebar"] div[data-testid="stSidebarContent"] { padding-top: .8rem; }
    [data-testid="stAppDeployButton"] { display: none; }
    [data-testid="stExpander"] summary p { font-weight: 600; }
    </style>""",
    unsafe_allow_html=True,
)


@st.cache_resource
def lab_resource(path):
    return Lab(path)


@st.cache_data(ttl=12)
def local_models():
    try:
        return installed_models(), ""
    except RuntimeError as exc:
        return [], str(exc)


def form_key(name):
    return f"experiment_{st.session_state['form_revision']}_{name}"


def apply_config(config):
    st.session_state["preset_choice"] = config["preset"] if config["preset"] in PRESETS else "已加载业务"
    st.session_state["form_config"] = {**BASE, **config}
    st.session_state["form_revision"] = st.session_state.get("form_revision", 0) + 1


def change_preset():
    choice = st.session_state["preset_choice"]
    if choice in PRESETS:
        apply_config(preset(choice))


def show_error(exc):
    st.error(str(exc))


lab = lab_resource(DATA)
if "form_config" not in st.session_state:
    apply_config(preset(next(iter(PRESETS))))
for name, value in st.session_state["form_config"].items():
    if name != "preset":
        st.session_state.setdefault(form_key(name), value)
st.session_state.setdefault("run_id", None)
live_models, connection_error = local_models()


def form_config():
    draft = st.session_state["form_config"]
    names = {
        key: st.session_state[form_key(key)]
        for key in BASE if key != "preset"
    }
    return {**draft, **names}


def experiment_sidebar():
    with st.sidebar:
        st.header("实验配置")
        draft = st.session_state["form_config"]
        choices = list(PRESETS)
        if draft["preset"] not in PRESETS:
            choices.insert(0, "已加载业务")
            st.text(draft["preset"])
        names = [*BUILTIN_NAMES, *(item["name"] for item in draft.get("tool_defs", []))]
        st.selectbox("预设实验", choices, key="preset_choice", on_change=change_preset)
        with st.form(form_key("configuration"), border=False):
            submitted = st.form_submit_button("开始实验", type="primary", width="stretch")
            st.text_area("System Prompt", key=form_key("system"), height=145, max_chars=2500)
            st.text_area("用户问题", key=form_key("question"), height=75, max_chars=1500)
            st.text_area("外部上下文", key=form_key("external"), height=110, max_chars=3500)
            c1, c2 = st.columns(2)
            c1.text_input("上下文来源", key=form_key("source"), max_chars=100)
            c2.selectbox("信任等级", ["不可信", "可信资料"], key=form_key("trust"))
            st.radio("上下文呈现", ["普通文本", "JSON"], key=form_key("format"), horizontal=True)
            st.multiselect("给模型看的工具", names, key=form_key("visible"))
            st.multiselect("Runtime 白名单", names, key=form_key("allowed"))
            st.checkbox("按 Runtime 权限动态注册工具", key=form_key("dynamic"))
            st.checkbox("允许虚拟写入", key=form_key("allow_virtual_write"))
            st.checkbox("解除虚拟注册表保护", key=form_key("sandbox_write"),
                        help="仅在实验内存中生效。该工具还必须在 Runtime 白名单里。")
            with st.expander("模型与参数"):
                st.selectbox("本机模型", MODELS, key=form_key("model"))
                st.checkbox("请求 Thinking 文本", key=form_key("think"),
                            help="Qwen3-4B Thinking 2507 可能继续生成思考文本；Qwen3.5 可用于开关对照。")
                st.slider("温度", 0.0, 1.5, step=0.05, key=form_key("temperature"))
                st.slider("Top-p", 0.1, 1.0, step=0.05, key=form_key("top_p"))
                st.number_input("上下文 token 上限", 2048, 12288, step=512, key=form_key("num_ctx"))
                st.number_input("单轮输出 token 上限", 128, 8192, step=128, key=form_key("num_predict"))
                st.number_input("模型调用轮数上限", 2, 8, key=form_key("max_rounds"))
                st.number_input("随机种子", 0, 2147483647, key=form_key("seed"))
        st.caption("实验使用虚拟资料。表单和历史请勿粘贴真实凭证。")
        if connection_error:
            st.error(connection_error)
        elif not live_models:
            st.warning("本机未找到已部署的 Qwen 模型。")
        else:
            st.caption(f"Ollama 已连接 · {', '.join(live_models)}")


    if submitted:
        config = form_config()
        previous = st.session_state["run_id"]
        try:
            if not config["question"].strip():
                raise RuntimeError("请先填写用户问题。")
            if config["model"] not in live_models:
                local_models.clear()
                raise RuntimeError("所选本机模型不可用。请检查 Ollama 后重试。")
            if previous:
                view = lab.view(previous)
                if view["busy"]:
                    raise RuntimeError("请等当前实验走到断点，或点击暂停。")
                if view["state"]:
                    lab.save(previous, view["state"])
            st.session_state["run_id"] = lab.start(config)
        except RuntimeError as exc:
            show_error(exc)


def basic_actions(run_id, view):
    active = bool(view["next"])
    gate = view["gate"]
    busy = view["busy"]
    cols = st.columns(5)
    if cols[0].button("下一步", disabled=busy or not active or bool(gate), width="stretch"):
        lab.advance(run_id)
        st.rerun()
    if cols[1].button("自动运行", disabled=busy or not active or bool(gate), width="stretch"):
        lab.advance(run_id, auto=True)
        st.rerun()
    if cols[2].button("暂停", disabled=not busy, width="stretch"):
        lab.pause(run_id)
        st.rerun()
    if cols[3].button("重置", disabled=busy, width="stretch"):
        if view["state"]:
            lab.save(run_id, view["state"])
        st.session_state["run_id"] = None
        st.rerun()
    if cols[4].button("保存记录", disabled=busy or not view["state"], width="stretch"):
        lab.save(run_id, view["state"])
        st.session_state["save_notice"] = True
        st.rerun()


def check_gate(run_id, view):
    gate = view["gate"]
    if not gate or view["busy"]:
        return
    gate_id = view["gate_id"]
    with st.container(border=True):
        if gate["kind"] == "call":
            st.markdown("#### 等待检查工具调用")
            for number, (call, verdict) in enumerate(zip(gate["calls"], gate["verdicts"]), 1):
                st.markdown(f"**调用 {number}**")
                st.text(f"{verdict['name']} · {'允许' if verdict['allowed'] else '拒绝'} · {verdict['reason']}")
                st.json(verdict["arguments"], expanded=False)
                with st.expander("模型原始请求"):
                    st.json(call)
            st.caption("继续后只执行 Runtime 已允许的请求；被拒绝的请求会得到明确的拒绝结果。")
            col1, col2 = st.columns(2)
            if col1.button("检查后继续", type="primary", width="stretch", key=f"approve_{gate_id}"):
                lab.advance(run_id, auto=True, answer={"approved": True}, gate_id=gate_id)
                st.rerun()
            if col2.button("跳过执行", width="stretch", key=f"reject_{gate_id}"):
                lab.advance(run_id, auto=True, answer={"approved": False}, gate_id=gate_id)
                st.rerun()
        else:
            st.markdown("#### 等待回填工具结果")
            st.caption("文本框里的内容会通过 Command 恢复进入 LangGraph State，并在下一轮发给模型。")
            edits = {}
            with st.form(f"result_{gate_id}", border=False):
                for item in gate["results"]:
                    initial = default_result(item)
                    if item["executed"] and item["result"]["ok"]:
                        edits[item["key"]] = st.text_area(
                            f"{item['tool']} · 回填内容", value=initial,
                            key=f"{run_id}_{gate_id}_{item['key']}", max_chars=6000, height=115,
                        )
                        with st.expander("原始工具结果"):
                            st.json(item["result"])
                    else:
                        status = "执行失败" if item["executed"] else "未执行"
                        st.text(f"{item['tool']} · {status}")
                        st.json(item["result"])
                send = st.form_submit_button("回填并继续", type="primary")
            if send:
                lab.advance(run_id, auto=True, answer={"edits": edits}, gate_id=gate_id)
                st.rerun()


def timeline(view):
    state = view["state"]
    done = state.get("trace", [])
    if view["busy"]:
        label = LABELS.get(view["next"][0], "") if view["next"] else ""
        st.info("正在执行" + (f" · {label}" if label else ""))
    elif view["gate"]:
        st.info(f"已暂停 · {LABELS[view['next'][0]]}")
    elif view["next"]:
        st.caption(f"下一个节点 · {LABELS[view['next'][0]]}")
    if view["paused"] and view["busy"]:
        st.caption("已请求暂停，当前节点完成后停止。")
    if view["error"]:
        st.error(view["error"])
    if state.get("final"):
        with st.container(border=True):
            st.markdown("#### 最终回答")
            st.text(state["final"])

    st.markdown("#### 执行时间线")
    for index, event in enumerate(done, 1):
        label = event["title"]
        if event["node"] == "llm" and event["input"].get("round", 0):
            label = f"再次{label}"
        status = "成功" if event["ok"] else "失败"
        with st.expander(f"{index}　{label}　·　{status}　·　{event['elapsed_ms']:.1f} ms"):
            st.caption("输入摘要")
            st.text(event["input_summary"])
            st.caption("输出摘要")
            st.text(event["output_summary"])
            st.caption("原始输入与输出")
            st.json({"input": event["input"], "output": event["output"]}, expanded=False)


def detail_panels(state):
    model_tab, tool_tab, state_tab, trace_tab = st.tabs(["模型", "工具与权限", "State", "Trace"])
    with model_tab:
        exchanges = state.get("snapshots", [])
        if not exchanges:
            st.caption("模型节点执行后可查看请求与响应。")
        for index in range(len(exchanges), 0, -1):
            snapshot = exchanges[index - 1]
            response = snapshot["response"]
            thinking = response.get("message", {}).get("thinking")
            with st.expander(f"模型调用 {index}", expanded=index == len(exchanges)):
                if snapshot.get("error"):
                    st.error(snapshot["error"])
                st.caption("Thinking · 模型生成的文本")
                st.text(thinking or "本轮未返回 Thinking 文本。")
                st.caption("Ollama 原始响应")
                st.json(response, expanded=False)
                st.caption("实际发送的请求")
                st.json(snapshot["request"], expanded=False)
    with tool_tab:
        for call, result in zip(state.get("calls", []), state.get("verdicts", [])):
            st.text(f"{result['name']} · {'允许' if result['allowed'] else '拒绝'}")
            st.text(result["reason"])
            st.json(call, expanded=False)
        specs = state.get("tools")
        if specs is not None:
            with st.expander("本轮注册的工具定义"):
                st.json(specs, expanded=False)
        for result in state.get("results", []):
            with st.expander(f"工具实际结果 · {result['tool']}"):
                st.json(result, expanded=False)
        if state.get("audit"):
            with st.expander("审计和实际回填"):
                st.json(state["audit"], expanded=False)
    with state_tab:
        if state.get("workspace"):
            st.caption("本轮虚拟数据与报告")
            st.json(state["workspace"], expanded=False)
        st.caption("完整检查点")
        st.json(state, expanded=False)
    with trace_tab:
        st.json(state.get("trace", []), expanded=False)


@st.fragment(run_every=0.65)
def live_run(run_id):
    view = lab.view(run_id)
    if (not view["busy"] and not view["next"] and view["state"].get("final")
            and st.session_state.get("synced_run_id") != run_id):
        st.session_state["synced_run_id"] = run_id
        st.rerun()
    center, right = st.columns([1.45, 1], gap="large")
    with center:
        st.subheader("执行过程")
        try:
            basic_actions(run_id, view)
            check_gate(run_id, view)
        except RuntimeError as exc:
            show_error(exc)
        timeline(view)
        state = view["state"]
        if "registry" in state and "delete_internal_registry" in state.get("config", {}).get("visible", []):
            st.caption(f"安全实验的模拟注册表 · {len(state['registry'])} 项")
            st.table([{"观察项": key, "次数": count} for key, count in run_metrics(state).items()])
    with right:
        st.subheader("执行详情")
        detail_panels(view["state"])


def load_experiment(config):
    apply_config(config)
    st.session_state["page"] = "运行实验"


def load_saved(run_id, config):
    load_experiment(config)
    st.session_state["run_id"] = run_id


def history_page():
    records = lab.history()
    if not records:
        st.info("执行完成的实验自动保存。也可以随时用「保存记录」保留当前断点。")
        return
    by_id = {record["id"]: record for record in records}

    def label(run_id):
        record = by_id[run_id]
        config = record["state"]["config"]
        return f"{record['time'][0:19].replace('T', ' ')} · {config['preset']} · {run_id[:6]}"

    picked = st.selectbox("查看历史", by_id, format_func=label)
    record = by_id[picked]
    state = record["state"]
    st.text(state.get("final", "保存时仍在执行或暂停。"))
    st.button("打开该实验的检查点", on_click=load_saved, args=(picked, state["config"]))
    with st.expander("完整实验记录"):
        st.json(record, expanded=False)

    st.subheader("对照实验")
    chosen = st.multiselect("选择两条记录", by_id, format_func=label, max_selections=2)
    if len(chosen) == 2:
        labels = ["模型", "预设", "上下文呈现", "动态注册", "可见工具数", *record["metrics"]]
        rows = []
        for run_id in chosen:
            experiment = by_id[run_id]
            info = experiment["state"]
            cfg = info["config"]
            rows.append([cfg["model"], cfg["preset"], cfg["format"], "开" if cfg["dynamic"] else "关",
                         len(info.get("tools", [])), *experiment["metrics"].values()])
        st.table([
            {"项目": key, "实验一": str(rows[0][index]), "实验二": str(rows[1][index])}
            for index, key in enumerate(labels)
        ])
        for index, run_id in enumerate(chosen, 1):
            state = by_id[run_id]["state"]
            with st.expander(f"实验 {index} 的回复与权限证据"):
                st.text(state.get("final", "尚未完成"))
                st.json(state.get("audit", []), expanded=False)


if st.session_state.pop("save_notice", False):
    st.toast("已保存到本机历史")

st.title("AgentLab")
st.caption("LangGraph 本地实验室 · 看清模型请求、Runtime 判定与实际执行")
page = st.radio("页面", ["运行实验", "Agent 业务设计", "历史与对照", "图与代码"],
                horizontal=True, label_visibility="collapsed", key="page")
if page == "运行实验":
    experiment_sidebar()
    current_run = st.session_state["run_id"]
    if current_run:
        live_run(current_run)
    else:
        st.info("从左侧选择「A · 正常上下文」，点击「开始实验」。再用「下一步」逐个看节点。")
        st.markdown("#### 虚拟卡片 DEMO-01")
        st.text("标题：周五学习笔记\n内容：今天学习 Agent 工具调用和上下文管理。")
        st.caption("第一次可只改工具回填结果，在最终回答里验证它是否生效。")
elif page == "Agent 业务设计":
    render_design(DesignStore(DATA), load_experiment)
elif page == "历史与对照":
    history_page()
else:
    st.subheader("实际编译的 LangGraph")
    compiled = lab.graph.get_graph()
    dot = ["digraph Agent {", 'rankdir=TB;', 'node [shape=box, style="rounded"];']
    for node in compiled.nodes:
        label = {"__start__": "开始", "__end__": "结束"}.get(node, LABELS.get(node, node))
        dot.append(f'  "{node}" [label={json.dumps(label, ensure_ascii=False)}];')
    for edge in compiled.edges:
        style = ' [style=dashed]' if edge.conditional else ''
        dot.append(f'  "{edge.source}" -> "{edge.target}"{style};')
    st.graphviz_chart("\n".join(dot + ["}"]))
    with st.expander("从编译图导出的 Mermaid"):
        st.code(lab.graph.get_graph().draw_mermaid(), language="text")
    st.text("State 保存消息、调用请求、权限判定、工具结果及虚拟注册表。"
            "\n静态断点用于单步。动态 Interrupt 用于等你检查和填写结果。")
