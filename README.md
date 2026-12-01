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

## 设计自己的 Agent

1. 从网页顶部点「Agent 业务设计」。先进入「模拟工具库」，选择一种模板并填写工具名称、用途、参数及权限。
2. 最简单的练习是创建查询工具 `query_status`，保留 `key` 字符串参数，并把它设为键参数。
3. 回到「业务配置」，选择「＋ 创建新 Agent」。填写名称、业务目标、System Prompt 和默认问题。模型可见工具和 Runtime 白名单各选一次 `query_status`。
4. 在「虚拟数据」填 `{"status": "设备进入教学模式"}`。默认问题可写「请调用 query_status 查询键 status，告诉我结果。」
5. 点「保存 Agent」，再点「加载到运行实验」。点「开始实验」，用「下一步」逐个查看节点，或点「自动运行」直到人工检查点。
6. 在检查点查看工具和权限，点击「检查后继续」。下一处可以改回填内容，再点击「回填并继续」。在右侧「State」可以查看本轮的虚拟数据和报告。

模型可见工具决定本轮请求附带哪些 Schema。Runtime 白名单决定哪些调用可以通过检查。写类工具还需要勾选「允许虚拟写入」，并通过人工检查。原卡片清空注册表实验使用原有的独立保护开关。

「工具返回覆盖」按工具名称配置，例如 `{"query_status": {"value": "设备正在校准"}}`。执行器先运行并留下原始结果，预设覆盖用于填写默认回填内容，人工还能继续改写。覆盖和人工回填只改变交给模型的消息。虚拟数据写入和报告保存由实际工具执行决定。

业务页内置「机器人故障诊断助手」。选中后可加载运行，或复制成可编辑配置。示例用模拟传感器 `IMU-01` 的时间戳计算出 5 ms 峰值抖动，并通过 `save_report` 保存到本轮虚拟报告区。读、分析、保存都可以在执行时间线里展开。

已保存的业务和工具定义位于 `data/designs.sqlite`。业务保存时会带上所引用的自定义工具定义，每次运行从业务配置复制初始数据。旧历史和已经开始的检查点以当时的配置为准。

### 扩充工具库

网页模板提供查询、搜索、更新与保存四类行为。参数可以选择 `string`、`integer`、`number` 或 `boolean`，模板指定参数怎样绑定到键、搜索词或写入值。参数均为必填。

开发者可在独立 Python 适配器中定义工具函数，再在 `virtual_tools.py` 的注册入口把它包装成 `Adapter(StructuredTool.from_function(...), permission)`。Schema 由同一个工具对象生成，Runtime 用它校验并执行。现有节点和边可以继续使用。网页创建工具只保存配置数据。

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
| `design_store.py` 与 `design_page.py` | 业务配置 SQLite 与网页表单。 |
| `virtual_tools.py` | 内置工具、模拟模板、统一的工具适配器与 Schema 生成。 |
| `settings.py` | 实验配置、模型范围与 A–E 预设。 |
| `model.py` | 组装请求，调用固定回环地址，保留经凭证遮盖的响应。 |
| `tools_runtime.py` | 三个带类型与 Schema 的真实 Tool，注册清单、白名单、参数校验和执行。 |
| `agent_graph.py` | `AgentState`、实际节点、Edge、Conditional Edge 和暂停点。 |
| `controller.py` | 所有运行共用单个后台执行线程，调用检查点并保存历史。 |
| `app.py` | 输入表单、执行时间线、模型响应、权限判定、State、Trace 和实验对照。 |
| `launch.py` | 独立依赖检查、本机服务启动、浏览器打开与服务停止。 |

## 读懂图的四个概念

- **Context** 是本轮模型可以看到的数据。`context` 节点将系统提示词、外部资料、用户问题和工具定义整理成请求。来源与信任等级会显示给模型，执行授权由 Runtime 的配置决定。
- **State** 是图持有的实验快照。它包含配置、消息历史、工具定义、原始模型请求与响应、当前调用和权限判定、原始工具结果、实际回填内容、虚拟注册表、虚拟数据和报告区、审计与时间线。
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
