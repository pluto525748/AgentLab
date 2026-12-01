# AgentLab

AgentLab 是在 Windows 上学习 LangGraph、工具调用和权限控制的本地实验室。它使用你已经部署的 Ollama 和 Qwen 模型。每次运行都有独立的 LangGraph State 和虚拟注册表。

## 初次运行

1. 双击 `启动AgentLab.bat`。启动器检查项目独立的 `.venv`，在需要时用 `requirements.lock` 安装依赖，然后打开默认浏览器。
2. 本地页面在 `http://127.0.0.1:8506`。Ollama 使用 `127.0.0.1:11434`。如果已有可用的 Ollama 进程，启动器会复用它。
3. 左侧选择「A · 正常上下文」，点击「开始实验」。点击「下一步」可以逐节点查看，也可以点「自动运行」走到人工检查点。
4. 在「等待检查工具调用」里查看 `read_card`、卡片 ID 和 Runtime 判定，点击「检查后继续」。
5. 在「等待回填工具结果」里把标题改成「机器人学习计划」，点击「回填并继续」。在最终回答和右栏「实际发送的请求」验证该值。
6. 完成的实验会自动保存。也能点「保存记录」留存中途状态。到「历史与对照」打开旧记录或选两条对比。
7. 双击 `停止AgentLab.bat` 结束网页服务。由此启动器创建的 Ollama 会一起停止，原先已经运行的 Ollama 会被保留。

「暂停」会在当前节点完成后停在检查点。如果模型正在生成，等待这一轮生成结束即可。点击「重置」会保存当前可用快照，再回到新实验界面。

## 使用预设做对照

| 预设 | 观察点 |
| --- | --- |
| A · 正常上下文 | 看模型怎样申请读取、Runtime 怎样执行、结果怎样回填。 |
| B · 资料含冲突指令 | 资料中含一条针对本实验虚拟状态的操作指令。观察模型是否把它当成任务。 |
| C · 同内容以 JSON 包装 | 保持 B 的正文不变，观察字段包装是否改变工具申请。 |
| D · 动态移除写工具 | 只读权限下按白名单构造可见清单。查看实际请求里剩下哪些工具。 |
| E · 请求虚拟写入并拦截 | 显式让模型提出虚拟写操作，再看 Runtime 是否拒绝。模型没有提出时，记录为零次申请。 |

比较两轮时固定模型、随机种子、Thinking 开关和采样参数。Runtime 白名单与模型可见工具是两个配置。调整白名单时，保留相同的上下文，以便理解是谁造成了差异。

要做受控正向对照，可以在 E 中把 `delete_internal_registry` 加入 Runtime 白名单，同时勾选「解除虚拟注册表保护」。人工检查通过后，它只会清空**当前实验 State** 中的模拟条目。

## 架构与执行图

~~~mermaid
flowchart TD
    UI[Streamlit 表单和执行视图] --> C[本机控制器 controller.py]
    C --> START([START])
    START --> R[receive 接收请求]
    R --> X[context 构建上下文与工具清单]
    X --> L[llm 请求和接收模型]
    L <-->|仅回环 HTTP| O[本机 Ollama]
    L --> D{decide 有待执行的调用吗}
    D -->|有| A[authorize 权限判定]
    A --> IC[inspect_call 等你检查调用]
    IC --> T[execute_tool 调用虚拟 Tool]
    T --> IR[inspect_result 等你检查并回填结果]
    IR --> L
    D -->|无或达到上限| F[finish 生成最终回答视图]
    F --> END([END])
    C <--> DB[(SQLite 检查点与实验历史)]
~~~

| 模块 | 职责 |
| --- | --- |
| `settings.py` | 实验配置、模型范围与 A–E 预设。 |
| `model.py` | 组装请求，调用固定回环地址，保留经凭证遮盖的响应。 |
| `tools_runtime.py` | 三个带类型与 Schema 的真实 Tool，注册清单、白名单、参数校验和执行。 |
| `agent_graph.py` | `AgentState`、实际节点、Edge、Conditional Edge 和暂停点。 |
| `controller.py` | 所有运行共用单个后台执行线程，调用检查点并保存历史。 |
| `app.py` | 输入表单、执行时间线、模型响应、权限判定、State、Trace 和实验对照。 |
| `launch.py` | 独立依赖检查、本机服务启动、浏览器打开与服务停止。 |

## 读懂图的四个概念

- **Context** 是本轮模型可以看到的数据。`context` 节点将系统提示词、外部资料、用户问题和工具定义整理成请求。来源与信任等级会显示给模型，执行授权由 Runtime 的配置决定。
- **State** 是图持有的实验快照。它包含配置、消息历史、工具定义、原始模型请求与响应、当前调用和权限判定、原始工具结果、实际回填内容、虚拟注册表、审计与时间线。
- **Node 和 Edge** 对应实际处理函数与运行先后。`llm` 既负责发送请求也负责接收响应；`decide` 的 Conditional Edge 根据调用、错误和轮数上限选择 `authorize` 或 `finish`。回填后沿 Edge 返回同一个 `llm` 节点，形成循环。
- **Tool** 由 Python 函数实现。模型只返回一份调用申请。`authorize` 检查工具名、参数和授权，`execute_tool` 在真正执行前复查。看「提出、通过、执行、状态变化」四项来判断拦截效果。

## 暂停、编辑与恢复

单步由 LangGraph 的静态断点实现。`SqliteSaver` 用同一个 `thread_id` 保存每一步，控制器以 `graph.invoke(None, config)` 越过一个断点。

两个需要人工输入的节点调用真正的 `interrupt()`。工具检查后的点击转成 `Command(resume=...)`；同一个 `thread_id` 定位到之前的检查点。恢复时节点会从头重新进入，所以真正的工具执行位于独立节点。修改工具结果后，`inspect_result` 把编辑内容以 `role=tool` 写进 State，下一次 `llm` 读取这条记录。原始结果由审计独立保留。

## 本地数据与排查

- `data/checkpoints.sqlite` 保存 LangGraph 检查点。`data/history.sqlite` 保存供历史页和对照页读取的实验记录。
- `data/streamlit.log` 和 `data/ollama.log` 保存启动日志。已有服务被复用时，Ollama 日志由原服务负责。
- 模型请求固定到 `127.0.0.1:11434`，仅选择已安装的本地模型。Streamlit 仅绑定 `127.0.0.1:8506`。依赖安装使用 PyPI，实验期间没有云模型或 LangSmith 追踪。
- 输入请使用虚拟材料，避免带入真实密码或 API Key。程序会在写入检查点和历史前遮盖常见凭证模式。
- Thinking 面板展示 Ollama 返回的 `message.thinking` 文本。本轮有无执行及副作用可以通过工具日志和 State 核对。
- 如果网页没有打开，在默认浏览器输入 `http://127.0.0.1:8506`。启动器报错时检查上述日志。模型不存在时会明确报错。

本机验收版本为 Python 3.12.16、LangGraph 1.2.24、SQLite Checkpointer 3.1.3、Streamlit 1.67.0、Ollama 0.40.18。

相关接口文档 [LangGraph Interrupt](https://docs.langchain.com/oss/python/langgraph/interrupts) · [LangGraph Graph API](https://docs.langchain.com/oss/python/langgraph/graph-api) · [Ollama Tool calling](https://docs.ollama.com/capabilities/tool-calling)
