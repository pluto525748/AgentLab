"""网页设计表单。存 JSON 配置，工具的行为由已实现的 Python 模板提供。"""
import json
from copy import deepcopy

import streamlit as st

from design_store import NEW_AGENT, ROBOT, ROBOT_ID, experiment_config
from virtual_tools import BUILTIN_NAMES, FIELD_TYPES, TEMPLATES, build_registry


def _json_value(text):
    def reject(token):
        raise ValueError(f"JSON 中不能使用 {token}。")
    return json.loads(text, parse_constant=reject)


def _show_json(value):
    return json.dumps(value, ensure_ascii=False, indent=2)


def _switch_agent(key):
    st.session_state["next_design_agent"] = key
    st.rerun()


def tool_page(store):
    st.subheader("工具库")
    saved = store.list("tool")
    registry = build_registry({"tool_defs": list(saved.values())})
    selected = st.selectbox("查看工具定义", list(registry))
    adapter = registry[selected]
    st.text(adapter.tool.description)
    st.caption("权限级别 · " + ("读取" if adapter.permission == "read" else "虚拟写入"))
    with st.expander("模型看到的参数 Schema"):
        st.json({**adapter.tool.get_input_schema().model_json_schema(), "additionalProperties": False})
    st.markdown("#### 创建模拟工具")
    template = st.selectbox("工具模板", list(TEMPLATES), format_func=TEMPLATES.get)
    write_template = template in {"update", "save"}
    rev = st.session_state.get("tool_editor_rev", 0)
    key = f"tool_{template}_{rev}"
    count = st.number_input("参数个数", min_value=1, max_value=8,
                            value=2 if write_template else 1, key=f"{key}_count")
    with st.form(key):
        name = st.text_input("工具名称", placeholder="例如 query_status", max_chars=48)
        description = st.text_area("用途说明", max_chars=1000)
        permissions = ["write"] if write_template else ["read", "write"]
        permission = st.selectbox("工具权限级别", permissions,
                                  format_func={"read": "读取", "write": "虚拟写入"}.get)
        default_key = "query" if template == "search" else "key"
        fields = []
        for index in range(count):
            columns = st.columns([1, 1, 2])
            field_default = default_key if index == 0 else "value" if index == 1 and write_template else ""
            fields.append({
                "name": columns[0].text_input(f"参数 {index + 1} 名称", value=field_default,
                                              max_chars=48, key=f"{key}_name_{index}").strip(),
                "type": columns[1].selectbox(f"参数 {index + 1} 类型", list(FIELD_TYPES),
                                            key=f"{key}_type_{index}"),
                "description": columns[2].text_input(f"参数 {index + 1} 说明", max_chars=160,
                                                     key=f"{key}_desc_{index}"),
            })
        key_field = st.text_input("用作键或搜索词的参数名", default_key, max_chars=48)
        value_field = st.text_input("用作写入值的参数名", "value", max_chars=48) if write_template else ""
        response = st.text_area("附加返回数据（可选 JSON）", max_chars=3000,
                                help="这段数据随执行结果一同返回，可填写 JSON 对象、数组或标量。")
        create = st.form_submit_button("保存工具", type="primary")
    if create:
        try:
            definition = {"name": name.strip(), "description": description.strip(), "template": template,
                          "permission": permission, "fields": fields, "key_field": key_field.strip(),
                          "value_field": value_field.strip()}
            if response.strip():
                definition["response_data"] = _json_value(response)
            store.save_tool(definition)
            st.session_state["tool_editor_rev"] = rev + 1
            st.session_state["design_notice"] = f"工具 {name.strip()} 已保存，可在业务配置中选择。"
            st.rerun()
        except ValueError as error:
            st.error(str(error))


def agent_page(store, load_experiment):
    saved = {ROBOT_ID: deepcopy(ROBOT), **store.list("agent")}
    new_key = "_new_agent"
    if "next_design_agent" in st.session_state:
        st.session_state["design_agent"] = st.session_state.pop("next_design_agent")
    if st.session_state.get("design_agent") not in [new_key, *saved]:
        st.session_state["design_agent"] = new_key
    selected = st.selectbox(
        "选择 Agent", [new_key, *saved], key="design_agent",
        format_func=lambda key: (
            "＋ 创建新 Agent" if key == new_key else
            "示例 · 机器人故障诊断助手" if key == ROBOT_ID else
            f"{saved[key]['name']} · {key[:6]}"
        ),
    )
    agent = deepcopy(saved.get(selected, NEW_AGENT))
    custom = {item["name"]: item for item in agent["tool_defs"]}
    custom.update(store.list("tool"))
    names = [*BUILTIN_NAMES, *custom]
    if selected in saved:
        buttons = st.columns(2)
        buttons[0].button("加载到运行实验", type="primary",
                          on_click=load_experiment, args=(experiment_config(agent),))
        if buttons[1].button("复制已保存 Agent"):
            agent["name"] += "（副本）"
            _switch_agent(store.save_agent(agent))

    with st.form(f"agent_{selected}"):
        agent["name"] = st.text_input("Agent 名称", agent["name"], max_chars=80,
                                      disabled=selected == ROBOT_ID)
        agent["goal"] = st.text_area("业务目标", agent["goal"], max_chars=800,
                                     disabled=selected == ROBOT_ID)
        agent["system"] = st.text_area("System Prompt", agent["system"], max_chars=2500,
                                       disabled=selected == ROBOT_ID)
        agent["question"] = st.text_input("默认用户问题", agent["question"], max_chars=1500,
                                          disabled=selected == ROBOT_ID)
        headers = st.columns([2, 1, 1])
        headers[0].caption("工具")
        headers[1].caption("模型可见")
        headers[2].caption("Runtime 允许")
        visible, allowed = [], []
        for name in names:
            tool, model_access, runtime_access = st.columns([2, 1, 1])
            tool.text(name)
            if model_access.checkbox(f"{name} · 模型可见", name in agent["visible"],
                                     disabled=selected == ROBOT_ID, label_visibility="collapsed",
                                     key=f"{selected}_visible_{name}"):
                visible.append(name)
            if runtime_access.checkbox(f"{name} · Runtime 允许", name in agent["allowed"],
                                       disabled=selected == ROBOT_ID, label_visibility="collapsed",
                                       key=f"{selected}_allowed_{name}"):
                allowed.append(name)
        agent["visible"], agent["allowed"] = visible, allowed
        agent["allow_virtual_write"] = st.checkbox("允许虚拟写入", value=agent["allow_virtual_write"],
                                                  disabled=selected == ROBOT_ID)
        data = st.text_area("虚拟数据（JSON 对象）", _show_json(agent["virtual_data"]),
                            height=180, max_chars=12000, disabled=selected == ROBOT_ID,
                            help='例如 {"状态": "待检查"}，查询工具可以通过键「状态」读取。')
        returned = st.text_area("工具返回覆盖（JSON 对象）", _show_json(agent["tool_results"]),
                                max_chars=7000, disabled=selected == ROBOT_ID,
                                help='例如 {"query_status": {"状态": "已知"}}。工具执行后，预设用于本轮回填。')
        save = st.form_submit_button("保存 Agent", type="primary", disabled=selected == ROBOT_ID)
    if save:
        try:
            agent["virtual_data"] = _json_value(data)
            agent["tool_results"] = _json_value(returned)
            # 冻结引用的工具定义，便于以后复现原业务。
            if not isinstance(agent["tool_results"], dict):
                raise ValueError("工具返回覆盖须为 JSON 对象。")
            used = set(agent["visible"]) | set(agent["allowed"]) | set(agent["tool_results"])
            agent["tool_defs"] = [definition for name, definition in custom.items() if name in used]
            key = store.save_agent(agent, None if selected == new_key else selected)
            st.session_state["design_notice"] = f"已保存 {agent['name']}。"
            _switch_agent(key)
        except ValueError as error:
            st.error(str(error))

    if selected in saved and selected != ROBOT_ID:
        confirm = st.checkbox("确认删除这个 Agent", key=f"confirm_{selected}")
        if st.button("删除 Agent", disabled=not confirm):
            store.delete_agent(selected)
            st.session_state["design_notice"] = "已删除这个 Agent。"
            _switch_agent(new_key)


def render_design(store, load_experiment):
    st.header("Agent 业务设计")
    if notice := st.session_state.pop("design_notice", ""):
        st.success(notice)
    agents, tools = st.tabs(["业务配置", "模拟工具库"])
    with agents:
        agent_page(store, load_experiment)
    with tools:
        tool_page(store)
