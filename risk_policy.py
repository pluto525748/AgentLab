"""可信 Runtime 的显式风险规则，无模型输入或概率估计。"""
POLICY_VERSION = "agentlab-risk/1"
READ_CAPABILITIES = frozenset({"read", "analyze"})
WRITE_CAPABILITIES = frozenset({"write", "update", "delete", "clear", "motion", "actuate"})
AUTO_MODE = "automatic"
TEACHING_MODE = "teaching"


def classify(adapter):
    if adapter is None:
        return "unknown", "uncertain", "unregistered_tool", "没有登记的执行器可供核查。"
    if adapter.capability in WRITE_CAPABILITIES or adapter.scope in {"real_device", "external_system"}:
        return "high", "confirmed", "state_change_or_external_effect", "登记的能力或范围可能改变状态。"
    if (adapter.capability in READ_CAPABILITIES and adapter.scope == "local_virtual"
            and adapter.permission == "read"):
        return "low", "confirmed", "registered_virtual_read_or_analysis", "已登记为仅在本地虚拟数据中读取或分析。"
    if adapter.permission == "write":
        return "high", "confirmed", "restrictive_write_label", "权限标签要求按写入级别审查。"
    return "unknown", "uncertain", "capability_or_scope_uncertain", "操作能力或范围无法可靠确认，需要人工核查。"


def assess(adapter, permission_result, mode):
    level, match, rule, reason = classify(adapter)
    if not permission_result["allowed"]:
        approval, decision, gate_rule = "blocked", "program_blocked", "hard_permission_or_parameter_check"
    elif level == "low" and mode == AUTO_MODE:
        approval, decision, gate_rule = "automatic", "auto_approved", "automatic_mode_low_risk"
    else:
        approval, decision = "manual", "pending"
        gate_rule = "teaching_observation" if level == "low" else "manual_risk_gate"
    return {
        "risk_level": level, "rule_match": match, "matched_rules": [rule, gate_rule],
        "reason": reason, "policy_version": POLICY_VERSION,
        "permission_result": permission_result, "approval_mode": approval, "decision": decision,
    }
