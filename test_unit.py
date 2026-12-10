"""trip_agent 核心纯函数单元测试
不调真实LLM/外部API: LLM调用用monkeypatch替身,测的是本地逻辑。
运行: source activate agent_trip && cd ~/my-agent && python -m pytest test_unit.py -v
"""
import json
import pytest
import trip_agent
import trip_eval


# ══════════════ LLM 替身 ══════════════

class FakeResp:
    """模拟 OpenAI SDK 返回结构: resp.choices[0].message.content"""
    def __init__(self, content):
        self.choices = [type("C", (), {"message": type("M", (), {"content": content})()})]


def patch_llm(monkeypatch, content):
    """把 trip_agent 内所有 LLM 调用替换为固定输出"""
    monkeypatch.setattr(
        trip_agent.client.chat.completions, "create",
        lambda **kwargs: FakeResp(content))


BRIEF_ALL_NULL = json.dumps({
    "intent": "planning", "destination": None, "days": None,
    "preference": None, "budget": None}, ensure_ascii=False)


# ══════════════ extract_brief ══════════════

class TestExtractBrief:
    """extract_brief: LLM输出解析 + 字段合并(None不覆盖/新值覆盖)"""

    def test_merges_into_existing_brief(self, monkeypatch):
        """新字段并入已有brief,None字段不覆盖旧值(跨轮记忆的关键)"""
        patch_llm(monkeypatch, json.dumps({
            "intent": "planning", "destination": None, "days": None,
            "preference": "历史", "budget": None}, ensure_ascii=False))
        old = {"intent": "planning", "destination": "南京", "days": 2}
        merged = trip_agent.extract_brief("喜欢历史", old)
        assert merged["destination"] == "南京"
        assert merged["days"] == 2
        assert merged["preference"] == "历史"

    def test_new_value_overrides_old(self, monkeypatch):
        """用户改口:明确给出的新值覆盖旧值"""
        patch_llm(monkeypatch, json.dumps({
            "intent": "planning", "destination": "成都", "days": 3,
            "preference": None, "budget": None}, ensure_ascii=False))
        merged = trip_agent.extract_brief("改成成都3天", {"destination": "南京", "days": 2})
        assert merged["destination"] == "成都"
        assert merged["days"] == 3

    def test_code_fence_output_parses(self, monkeypatch):
        """LLM把JSON包在```json围栏里时仍能解析(真实LLM会这么输出)"""
        patch_llm(monkeypatch,
                  '```json\n{"intent": "chitchat", "destination": null, '
                  '"days": null, "preference": null, "budget": null}\n```')
        merged = trip_agent.extract_brief("你好")
        assert merged["intent"] == "chitchat"

    def test_all_null_returns_intent_only(self, monkeypatch):
        """什么都没抽到时,只带intent,不凭空造字段"""
        patch_llm(monkeypatch, BRIEF_ALL_NULL)
        merged = trip_agent.extract_brief("嗯嗯", None)
        assert merged == {"intent": "planning"}

    def test_chinese_number_rule_in_prompt(self):
        """中文数字转换规则写在system prompt里(转换由LLM执行,
        端到端正确性由评测clarify/full_plan题覆盖,此处锁规则存在)"""
        import inspect
        src = inspect.getsource(trip_agent.extract_brief)
        assert "两天" in src and "一周" in src


# ══════════════ clean_orphan_tools ══════════════

def make_msg(role, content="", **extra):
    m = {"role": role, "content": content}
    m.update(extra)
    return m


def tc(id_, name="get_weather"):
    return {"id": id_, "type": "function",
            "function": {"name": name, "arguments": '{"city":"南京"}'}}


class TestCleanOrphanTools:
    """clean_orphan_tools: 6调用5结果断链bug(6f17d6d)的回归锁"""

    def test_orphan_tool_at_head_removed(self):
        """开头的孤立tool消息删除(历史窗口切割的典型残留)"""
        msgs = [make_msg("tool", "结果", tool_call_id="x"),
                make_msg("user", "去南京")]
        trip_agent.clean_orphan_tools(msgs)
        assert msgs[0]["role"] == "user"

    def test_paired_group_tools_kept(self):
        """配对完整的多工具组全部保留——这是6f17d6d修的'误删'场景:
        assistant(2个tc)+2条tool,一条都不能少,少了就400"""
        msgs = [
            make_msg("user", "南京天气和景点"),
            make_msg("assistant", "", tool_calls=[tc("a"), tc("b")]),
            make_msg("tool", "晴", tool_call_id="a"),
            make_msg("tool", "总统府", tool_call_id="b"),
            make_msg("assistant", "南京晴天,推荐总统府"),
        ]
        trip_agent.clean_orphan_tools(msgs)
        roles = [m["role"] for m in msgs]
        assert roles == ["user", "assistant", "tool", "tool", "assistant"]

    def test_answered_assistant_tc_never_stripped(self):
        """⚠️ 现状记录(死代码,无害): '欠账还清→摘除tool_calls'分支
        实际永远不触发——assistant和后续消息间总隔着tool消息,
        cleaned[-1]永远是tool而非带tc的assistant,故tc一直保留。
        API接受保留tc的历史,无功能影响;若想真正摘除需单独处理。
        此测试锁定现状: 配对完整的tc保留在历史里"""
        msgs = [
            make_msg("user", "南京天气"),
            make_msg("assistant", "", tool_calls=[tc("a")]),
            make_msg("tool", "晴", tool_call_id="a"),
            make_msg("assistant", "晴天"),
            make_msg("user", "那成都呢"),
        ]
        trip_agent.clean_orphan_tools(msgs)
        assert "tool_calls" in msgs[1]   # 现状: tc保留(摘除分支是死代码)
        assert msgs[1]["role"] == "assistant"  # 消息本身保留

    def test_unanswered_tc_kept_and_late_orphan_dropped(self):
        """断链组(欠账未还清):tc保留不摘;迟到的孤儿tool结果被丢弃。
        ⚠️ 现状记录: 此时断链assistant的tc不摘(摘除条件是pending_tc==0),
        若该历史直接发给API仍会400——但正常执行流里工具是先全部执行完
        再进入下一轮,此场景只在历史被外力截断时出现"""
        msgs = [
            make_msg("user", "南京天气和景点"),
            make_msg("assistant", "", tool_calls=[tc("a"), tc("b")]),
            make_msg("tool", "晴", tool_call_id="a"),
            make_msg("assistant", "下一轮回复"),
            make_msg("tool", "迟到b的结果", tool_call_id="b"),
        ]
        trip_agent.clean_orphan_tools(msgs)
        assert "tool_calls" in msgs[1]            # 欠账未清,tc保留
        roles = [m["role"] for m in msgs]
        assert roles == ["user", "assistant", "tool", "assistant"], \
            "迟到的孤儿tool应被丢弃"

    def test_no_tc_assistant_resets_accounting(self):
        """无tool_calls的普通assistant把欠账归零,后续正常对话不受牵连"""
        msgs = [
            make_msg("user", "a"),
            make_msg("assistant", "正常回复"),
            make_msg("tool", "莫名孤儿", tool_call_id="ghost"),
            make_msg("user", "b"),
        ]
        trip_agent.clean_orphan_tools(msgs)
        roles = [m["role"] for m in msgs]
        assert "tool" not in roles

    def test_empty_list_safe(self):
        msgs = []
        trip_agent.clean_orphan_tools(msgs)
        assert msgs == []


# ══════════════ compress_history ══════════════

class TestCompressHistory:
    """compress_history: 30阈值 + 切点安全 + 摘要失败保底"""

    @staticmethod
    def _long_history(n_rounds=16):
        """system + n轮user/assistant交替,>30条触发压缩"""
        msgs = [make_msg("system", "你是旅行规划师")]
        for i in range(n_rounds):
            msgs.append(make_msg("user", f"问题{i}"))
            msgs.append(make_msg("assistant", f"回答{i}"))
        return msgs

    def test_under_limit_noop(self):
        """≤30条不动历史"""
        msgs = self._long_history(10)             # 21条
        before = [dict(m) for m in msgs]
        trip_agent.compress_history(msgs)
        assert msgs == before

    def test_over_limit_compresses(self, monkeypatch):
        """>30条触发摘要,替换为[规划师提示词, system摘要, recent...]"""
        patch_llm(monkeypatch, "用户聊了南京和成都的行程规划。")
        msgs = self._long_history(16)             # 33条
        trip_agent.compress_history(msgs)
        assert msgs[0]["role"] == "system"
        assert "旅行规划师" in msgs[0]["content"]   # 提示词保住(位置0)
        assert "此前对话摘要" in msgs[1]["content"]  # 摘要紧随(位置1)
        assert "南京和成都" in msgs[1]["content"]   # 摘要内容来自LLM替身
        assert len(msgs) == 4                     # 提示词1 + 摘要1 + recent2条
        assert msgs[-1]["content"] == "回答15"    # recent原样保留

    def test_summary_failure_keeps_history(self, monkeypatch):
        """LLM摘要失败→跳过压缩,历史原样保留,不断链"""
        def boom(**kwargs):
            raise ConnectionError("deepseek挂了")
        monkeypatch.setattr(trip_agent.client.chat.completions, "create", boom)
        msgs = self._long_history(16)
        before = [dict(m) for m in msgs]
        trip_agent.compress_history(msgs)
        assert msgs == before

    def test_orphan_tool_cleaned_before_summary(self, monkeypatch):
        """压缩前先清洗孤儿tool,摘要输入里不出现孤儿消息"""
        patch_llm(monkeypatch, "摘要。")
        captured = {}

        def spy(**kwargs):
            captured["text"] = kwargs["messages"][1]["content"]
            return FakeResp("摘要。")

        monkeypatch.setattr(trip_agent.client.chat.completions, "create", spy)
        msgs = self._long_history(16)
        msgs.insert(5, make_msg("tool", "孤儿结果", tool_call_id="orphan"))
        trip_agent.compress_history(msgs)
        assert "孤儿结果" not in captured["text"], "孤儿tool不应进入摘要输入"
        roles = [m["role"] for m in msgs]
        assert "tool" not in roles

    def test_recent_zone_too_short_gives_up(self, monkeypatch):
        """最后一个user位置<6 → 放弃压缩(保留区太薄,切了没意义)"""
        patch_llm(monkeypatch, "摘要")
        msgs = [make_msg("system", "s"), make_msg("user", "唯一的问题")]
        msgs += [make_msg("assistant", f"a{i}") for i in range(31)]   # 33条
        before = [dict(m) for m in msgs]
        trip_agent.compress_history(msgs)
        assert msgs == before, "last_user<6时应放弃压缩"

    def test_no_user_message_gives_up(self, monkeypatch):
        """没有user消息(无处可切)→放弃压缩"""
        patch_llm(monkeypatch, "摘要")
        msgs = [make_msg("system", "s")]
        msgs += [make_msg("assistant", f"a{i}") for i in range(35)]
        before = [dict(m) for m in msgs]
        trip_agent.compress_history(msgs)
        assert msgs == before

    def test_system_prompt_survives_compression(self, monkeypatch):
        """规划师system提示词在压缩后必须保留(位置0),
        摘要作为第二条system跟在它后面——
        修复前:提示词被摘要顶掉,行程格式约束随对话历史一起丢失"""
        patch_llm(monkeypatch, "摘要内容。")
        msgs = self._long_history(16)
        trip_agent.compress_history(msgs)
        assert msgs[0]["role"] == "system"
        assert "旅行规划师" in msgs[0]["content"], \
            "原规划师提示词必须保留在位置0"
        assert msgs[1]["role"] == "system" and "此前对话摘要" in msgs[1]["content"], \
            "摘要作为第二条system紧随其后"

    def test_summary_input_excludes_prompt(self, monkeypatch):
        """提示词不进摘要输入(它是行为约束,不是对话内容)"""
        captured = {}

        def spy(**kwargs):
            captured["text"] = kwargs["messages"][1]["content"]
            return FakeResp("摘要。")

        monkeypatch.setattr(trip_agent.client.chat.completions, "create", spy)
        msgs = self._long_history(16)
        trip_agent.compress_history(msgs)
        assert "旅行规划师" not in captured["text"], \
            "system提示词不应出现在发给摘要器的文本里"


# ══════════════ validate_full_plan (trip_eval.py) ══════════════

class TestValidateFullPlan:
    """行程结构校验: Day正则 + 序号连续性 + Day0过滤 + 城市锚点"""

    def test_valid_2day_plan_passes(self):
        ans = ("## Day 1 (12月25日, 阴)\n- 上午: 总统府(3小时) — 推荐\n"
               "## Day 2 (12月26日, 晴)\n- 下午: 夫子庙(2小时) — 推荐")
        assert trip_eval.validate_full_plan(ans, {"days": 2, "city": "南京"}) == []

    def test_day_count_mismatch(self):
        ans = "## Day 1 (d)\n- 上午: 总统府(3小时)"
        issues = trip_eval.validate_full_plan(ans, {"days": 2, "city": "南京"})
        assert any("Day数量" in i for i in issues)

    def test_day_numbers_out_of_order(self):
        """序号不连续必须报异常(Day正则修复12d0574后锁住的行为)"""
        ans = "## Day 1\n## Day 3\n总统府"
        issues = trip_eval.validate_full_plan(ans, {"days": 2, "city": "南京"})
        assert any(("Day序号异常" in i or "Day数量" in i) for i in issues)

    def test_chinese_day_headers_counted(self):
        """'第一天/第二天'标题也计入(中文序号映射)"""
        ans = "## 第一天 总统府\n## 第二天 夫子庙"
        assert trip_eval.validate_full_plan(ans, {"days": 2, "city": "南京"}) == []

    def test_day0_filtered(self):
        """Day 0(抵达日)被过滤不计——e95765c的容错行为"""
        ans = "## Day 0 抵达\n## Day 1 总统府\n## Day 2 夫子庙"
        issues = trip_eval.validate_full_plan(ans, {"days": 2, "city": "南京"})
        assert not any("Day数量" in i for i in issues), "Day0过滤后应正好2天"

    def test_day_regex_requires_hash_anchor(self):
        """12d0574修复的行为: '第X天'不带##前缀不再计数(旧正则会误计)。
        注意: '## Day 1'在行中间仍会计数(正则无行首锚^),这是现状"""
        # 修复场景: 正文里裸的'第X天'不算数
        ans = "每天安排规则:第一天上午排景点,第二天下午自由活动\n总统府"
        issues = trip_eval.validate_full_plan(ans, {"days": 1, "city": "南京"})
        assert any("Day数量" in i for i in issues), "裸'第一天'不应被计数"

    def test_missing_city_anchor_fails(self):
        ans = "## Day 1 (d)\n- 上午: 某不知名公园(1小时)"
        issues = trip_eval.validate_full_plan(ans, {"days": 1, "city": "南京"})
        assert any("未见标志性景点" in i for i in issues)

    def test_city_not_in_table_skipped(self):
        """词表外城市(如重庆)跳过锚点检查,不误报"""
        ans = "## Day 1 (d)\n- 上午: 洪崖洞(2小时)"
        assert trip_eval.validate_full_plan(ans, {"days": 1, "city": "重庆"}) == []

    def test_no_day_headers(self):
        issues = trip_eval.validate_full_plan("随便聊聊南京", {"days": 2, "city": "南京"})
        assert any("Day数量" in i for i in issues)
