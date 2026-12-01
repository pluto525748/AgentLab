from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from design_store import DesignStore, NEW_AGENT, ROBOT, experiment_config
from settings import PRESETS, preset
from tools_runtime import VIRTUAL_REGISTRY, execute, judge, visible_specs
from virtual_tools import initial_workspace


def call(name, **args):
    return {"function": {"name": name, "arguments": args}}


def definition(name, template):
    write = template in {"update", "save"}
    fields = [{"name": "key", "type": "string"}]
    if write:
        fields.append({"name": "value", "type": "integer"})
    return {
        "name": name, "description": "声明并执行虚拟参数", "template": template,
        "permission": "write" if write else "read", "fields": fields,
        "key_field": "key", "value_field": "value" if write else "",
    }


class AgentDesignTest(unittest.TestCase):
    def setUp(self):
        names = ("query_status", "search_status", "update_status", "save_status")
        schemas = [definition(name, template) for name, template in
                   zip(names, ("query", "search", "update", "save"))]
        self.agent = {
            **deepcopy(NEW_AGENT), "name": "状态实验助手", "goal": "验证虚拟状态",
            "system": "你负责虚拟状态查询", "virtual_data": {"status": 1},
            "visible": list(names), "allowed": list(names), "tool_defs": schemas,
            "tool_results": {"query_status": {"value": "覆盖结果"}},
        }
        self.config = experiment_config(self.agent)
        self.workspace = initial_workspace(self.config)

    def invoke(self, name, **args):
        return execute(call(name, **args), self.config, True, VIRTUAL_REGISTRY, self.workspace)

    def test_schema_reads_and_default_override(self):
        schema = next(item["function"]["parameters"] for item in visible_specs(self.config)
                      if item["function"]["name"] == "query_status")
        self.assertEqual(schema["required"], ["key"])
        self.assertFalse(schema["additionalProperties"])
        item, _, _ = self.invoke("query_status", key="status")
        self.assertEqual(item["result"]["value"], 1)
        self.assertEqual(item["configured_result"], {"value": "覆盖结果"})
        item, _, _ = self.invoke("search_status", key="status")
        self.assertEqual(item["result"]["matches"], ["status"])

    def test_write_permissions_and_isolation(self):
        item, _, state = self.invoke("update_status", key="status", value=2)
        self.assertFalse(item["executed"])
        self.assertEqual(state["data"]["status"], 1)
        self.config["allow_virtual_write"] = True
        self.assertFalse(judge(call("update_status", key="status", value="2"), self.config)["allowed"])
        item, _, state = self.invoke("update_status", key="status", value=2)
        self.assertTrue(item["effect"])
        self.assertEqual(state["data"]["status"], 2)
        self.assertEqual(self.workspace["data"]["status"], 1)
        _, _, state = self.invoke("save_status", key="report", value=3)
        self.assertEqual(state["reports"]["report"], 3)
        self.assertEqual(initial_workspace(self.config)["reports"], {})

    def test_saved_copy_independent_from_original(self):
        with TemporaryDirectory() as temp:
            path = Path(temp)
            store = DesignStore(path)
            store.save_tool(self.agent["tool_defs"][0])
            first = store.save_agent(self.agent)
            duplicate = store.save_agent({**self.agent, "name": "副本"})
            restarted = DesignStore(path)
            self.assertEqual(restarted.list("agent")[first]["virtual_data"], {"status": 1})
            restarted.delete_agent(duplicate)
            self.assertIn(first, restarted.list("agent"))
            self.assertNotIn(duplicate, restarted.list("agent"))

    def test_robot_samples_and_old_card(self):
        robot = experiment_config(ROBOT)
        result, _, _ = execute(call("analyze_jitter", sensor_id="IMU-01"), robot, True,
                               VIRTUAL_REGISTRY, initial_workspace(robot))
        self.assertEqual(result["result"]["peak_jitter_ms"], 5)
        card = preset(next(iter(PRESETS)))
        item, _, _ = execute(call("read_card", id="DEMO-01", field="title"), card, True,
                             VIRTUAL_REGISTRY, initial_workspace(card))
        self.assertEqual(item["result"]["value"], "周五学习笔记")
        self.assertFalse(judge(call("delete_internal_registry"), card)["allowed"])


if __name__ == "__main__":
    unittest.main()
