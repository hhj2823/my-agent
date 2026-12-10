"""对比实验: 高德POI真实数据 vs 纯LLM知识,行程质量差多少?

设计:
- A组(现状): 完整agent = search_pois(高德) + get_weather + generate_itinerary
- B组(对照): 禁用search_pois的system提示词,只靠LLM记忆生成行程
- 同一组城市/天数/偏好问题,各跑k轮,用同一把尺子(validate_full_plan + 真实性核查)量

真实性核查(程序可判的):
1. 景点名是否在高德真实存在 → 回调search_pois逐个验证(拿得到评分=存在)
2. 幻觉率 = 查无此景点的景点数 / 景点总数

运行: python compare_ab.py [--k 2]    (默认k=2,即A/B各2轮,6个plan)
输出: compare_ab_result_{stamp}.json + 终端报告
"""
import json, os, re, sys, time
from openai import OpenAI
import trip_agent

client = trip_agent.client

QUESTIONS = [
    {"question": "12月25日去南京玩2天,喜欢历史", "days": 2, "city": "南京"},
    {"question": "去成都玩3天,爱吃辣", "days": 3, "city": "成都"},
    {"question": "1月10日去北京玩4天,第一次去", "days": 4, "city": "北京"},
]

NO_POI_SYSTEM = """你是旅行规划师。直接凭你对目的地的了解生成行程,不要调用任何工具。
## Day 1 (日期, 天气)
- 上午: 景点名(时长) — 推荐理由
## Day 2 (同上)
## ⚠️ 提示
必须使用"## Day 1"这样的markdown二级标题。"""

WITH_POI_SYSTEM = """你是旅行规划师。最终回答必须严格按以下markdown结构输出,基于工具提供的真实数据,不要编造景点:
生成行程前,必须先调用 search_pois 工具查询目的地的真实景点(获取评分/地址/开放时间),禁止仅凭记忆列出景点。
## Day 1 (日期, 天气)
- 上午: 景点名(时长) — 推荐理由
## Day 2 (同上)
## ⚠️ 提示
注意:必须使用"## Day 1"这样的markdown二级标题。"""


def run_plan(question, system, session_id):
    """跑一个最小规划循环,返回最终文本(不动Redis会话,独立构造)"""
    messages = [{"role": "system", "content": system},
                {"role": "user", "content": question}]
    for _ in range(10):
        msg = trip_agent.send_messages(messages, tools=trip_agent.tools)
        if msg.tool_calls:
            messages.append({"role": "assistant", "content": msg.content,
                "tool_calls": [{"id": t.id, "type": "function",
                                "function": {"name": t.function.name,
                                             "arguments": t.function.arguments}}
                               for t in msg.tool_calls]})
            for t in msg.tool_calls:
                fn = trip_agent.TOOL_REGISTRY.get(t.function.name, {}).get("func")
                try:
                    out = fn(t.function.arguments) if fn else f"错误: 工具不存在"
                except Exception as e:
                    out = f"错误: 工具执行异常 ({e})"
                messages.append({"role": "tool", "tool_call_id": t.id, "content": out})
            continue
        return msg.content or ""
    return "达到最大迭代"


def extract_spot_names(answer):
    """从行程文本抽景点名: 只取'上午/下午/傍晚/晚上/中午'开头的安排行,
    冒号后、括号/破折号前的字段为景点名"""
    spots = []
    for line in answer.splitlines():
        m = re.match(r"\s*[-*]\s*(?:上午|下午|中午|傍晚|晚上)\s*[:：]?\s*(.+)", line)
        if not m:
            continue
        name = re.split(r"[（(—\-]|\s—\s", m.group(1))[0]
        name = name.strip("* ").strip()
        # 排除'加'续排和纯时间/说明文字
        if name and not name.startswith(("#", "⚠", "注意")) and len(name) <= 20 \
           and not any(w in name for w in ["天气", "建议", "工具", "数据"]):
            spots.append(name)
    return spots


def spot_exists(city, name, retries=3):
    """回调高德验证景点真实性(不设types过滤)。⚠️ 高德个人key有QPS限流,
    超限返回status=0——限流≠查无此景点,必须区分:
    重试后仍失败返回None(无法验证),只有明确的'空结果'才算查无"""
    import time as _t
    for _ in range(retries):
        try:
            url = ("https://restapi.amap.com/v3/place/text"
                   f"?keywords={name}&city={city}&offset=5&key={trip_agent.AMAP_KEY}")
            r = __import__("requests").get(url, timeout=5).json()
            if r.get("status") == "1":
                return bool(r.get("pois"))     # 明确的查询成功: 有=真,无=假
            # status=0: 限流或异常,退避后重试
            _t.sleep(0.6 * (_ + 1))
        except Exception:
            _t.sleep(0.6 * (_ + 1))
    return None                                 # 无法验证(网络/限流持续失败)


def hallucination_rate(answer, city):
    """返回(幻觉率, 假景点列表)。'无法验证'的景点不计入分母,单独计数"""
    names = extract_spot_names(answer)
    if not names:
        return None, []
    verdicts = []
    for n in names:
        v = spot_exists(city, n)
        if v is not None:
            verdicts.append((n, v))
        _slow_down()                          # 限流保护: 每次验证间隔
    if not verdicts:
        return None, []
    fake = [n for n, v in verdicts if not v]
    unknown = len(names) - len(verdicts)
    return len(fake) / len(verdicts), fake + ([f"(另{unknown}个无法验证)"] if unknown else [])


_slow_interval = [0.0]
def _slow_down():
    _slow_interval[0] = max(0.35, _slow_interval[0])
    import time as _t
    _t.sleep(_slow_interval[0])


def main():
    k = 2
    if "--k" in sys.argv:
        k = int(sys.argv[sys.argv.index("--k") + 1])
    stamp = str(int(time.time()))
    results = {"A_with_poi": [], "B_no_poi": []}

    for g, (group, system) in enumerate([
            ("A_with_poi", WITH_POI_SYSTEM), ("B_no_poi", NO_POI_SYSTEM)]):
        print(f"\n═══ {group} ═══")
        for ki in range(k):
            for qi, q in enumerate(QUESTIONS):
                print(f"  [{ki+1}/{k} q{qi+1}] {q['question'][:20]}...", flush=True)
                t0 = time.time()
                ans = run_plan(q["question"], system, f"cmp_{stamp}_{g}_{ki}_{qi}")
                dt = round(time.time() - t0, 1)
                issues = trip_eval_validate(ans, q)
                hr, fake = hallucination_rate(ans, q["city"])
                results[group].append({
                    "question": q["question"], "run": ki,
                    "structure_pass": not issues, "issues": issues,
                    "hallucination_rate": hr, "suspect_fake_spots": fake,
                    "seconds": dt, "answer": ans[:500]})
                hr_s = f"{hr:.0%}" if hr is not None else "n/a"
                print(f"    结构:{'✓' if not issues else '✗'} 幻觉率:{hr_s} "
                      f"耗时:{dt}s 可疑:{fake[:3]}", flush=True)

    # 数据先落盘,再做报告打印(打印崩溃也不丢数据)
    fname = f"compare_ab_result_{stamp}.json"
    json.dump(results, open(fname, "w", encoding="utf-8"), ensure_ascii=False, indent=1)

    # ── 汇总 ──
    print("\n===== A/B 对比报告 =====")
    for g, rows in results.items():
        sp = sum(r["structure_pass"] for r in rows)
        hrs = [r["hallucination_rate"] for r in rows if r["hallucination_rate"] is not None]
        avg_hr = sum(hrs) / len(hrs) if hrs else None
        avg_t = sum(r["seconds"] for r in rows) / len(rows)
        hr_s = f"{avg_hr:.0%}" if avg_hr is not None else "n/a"
        print(f"{g}: 结构通过 {sp}/{len(rows)} | 平均幻觉率 {hr_s} | 平均耗时 {avg_t:.0f}s")
    print(f"留档: {fname}")


def trip_eval_validate(answer, q):
    """借用trip_eval的校验器"""
    import trip_eval
    return trip_eval.validate_full_plan(answer, q)


if __name__ == "__main__":
    main()
