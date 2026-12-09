"""旅行Agent专属评测器: 直测trip_agent函数,含行程结构规则校验"""
import json, re, importlib
import trip_agent
importlib.reload(trip_agent)

CASES_FILE = "trip_eval_set.json"

def validate_full_plan(answer, case):
    """行程结构规则校验(纯程序判断)"""
    issues = []
    days = case.get("days", 2)
    found_days = re.findall(r"##\s*(?:Day\s*(\d+)|第([一二三四五六七\d]+)天)", answer)
    nums = [int(a or b) if a else {"一":1,"二":2,"三":3,"四":4,"五":5,"六":6,"七":7}.get(b,0)
        for a,b in found_days]
    nums = [n for n in nums if n >= 1]
    # 后面用 nums 替代 found_days 做数量/连续性判断:
    if len(nums) != days:
        issues.append(f"Day数量:{len(nums)},期望{days}")
    if nums and nums != list(range(1, days+1)):
        issues.append(f"Day序号异常:{nums}")
    spots_text = answer.lower()
    city_spots = {
    "南京": ["中山", "总统府", "夫子庙", "明故宫", "秦淮", "博物院", "纪念馆", "城墙", "鸡鸣寺"],
    "成都": ["宽窄巷子", "熊猫", "武侯祠", "文殊院", "春熙路", "锦里", "杜甫草堂", "玉林路", "太古里"],
    "北京": ["故宫", "长城", "天安门", "颐和园", "天坛", "雍和宫", "南锣鼓巷"],
    "杭州": ["西湖", "灵隐", "河坊街", "雷峰塔"], "西安": ["兵马俑", "回民街", "大雁塔", "城墙", "华清宫"],
}
    city = case.get("city", "")
    if city in city_spots and not any(s.lower() in spots_text for s in city_spots[city]):
        issues.append(f"{city}行程未见标志性景点")
    return issues

def run_eval():
    import time as _t
    stamp = str(int(_t.time()))          # 每次评测唯一前缀,防Redis历史污染
    cases = json.load(open(CASES_FILE, encoding="utf-8"))
    results, passed = [], 0
    for i, case in enumerate(cases):
        qtype = case.get("type", "full_plan")
        answer = trip_agent.run_trip_agent(case["question"], {}, f"evaltrip_{stamp}_{i}")
        ok, detail = True, []

        if qtype == "full_plan":
            issues = validate_full_plan(answer, case)
            ok = not issues
            detail = issues
        elif qtype == "poi":
            ok = bool(re.search(r"\d\.\d", answer)) or "评分" in answer
        elif qtype == "clarify":
            ok = ("目的地" in answer or "天数" in answer or "哪" in answer) and "Day 1" not in answer
        elif qtype == "weather":
            ok = "℃" in answer
        elif qtype == "chitchat":
            ok = "Day 1" not in answer
        elif qtype == "boundary":
            kw = case.get("expect_keywords_any", [])
            ok = (not kw) or any(k in answer for k in kw)

        passed += ok
        flaky = case.get("flaky", False)
        results.append({"question": case["question"], "type": qtype,
                        "pass": ok, "flaky": flaky, "detail": detail, "answer": answer[:80]})
        tag = " (flaky)" if flaky else ""
        print(f"[{i+1}/{len(cases)}] {'✓' if ok else '✗ ' + ';'.join(detail)}{tag} {case['question'][:24]}")

    print("\n===== 旅行Agent评测报告 =====")
    stable = [r for r in results if not r.get("flaky")]
    flaky_cases = [r for r in results if r.get("flaky")]
    print(f"通过率(稳定题): {sum(r['pass'] for r in stable)}/{len(stable)} = {sum(r['pass'] for r in stable)/len(stable)*100:.0f}%")
    if flaky_cases:
        print(f"通过率(波动题): {sum(r['pass'] for r in flaky_cases)}/{len(flaky_cases)}")
    by_type = {}
    for r in results:
        by_type.setdefault(r["type"], []).append(r["pass"])
    for t, v in sorted(by_type.items()):
        print(f"  {t}: {sum(v)}/{len(v)}")
    json.dump(results, open("trip_eval_result.json", "w", encoding="utf-8"),
              ensure_ascii=False, indent=2)

if __name__ == "__main__":
    run_eval()
