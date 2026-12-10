"""k次重复评测: 单次100%证明不了稳定,跑3次取通过率。
失败计入分母(FloatTrip式),flaky题单独统计。
运行: python trip_eval_k.py [--k 3] [--only-flaky]
结果存 trip_eval_k_result_{stamp}.json,历史留档不覆盖
"""
import json, re, subprocess, sys, time
import trip_agent
import trip_eval

def run_once(stamp, k_idx):
    """跑一遍20题,返回结果列表(复用trip_eval的校验逻辑)"""
    results = []
    for i, case in enumerate(CASES):
        qtype = case.get("type", "full_plan")
        sid = f"evaltrip_{stamp}_k{k_idx}_{i}"
        answer = trip_agent.run_trip_agent(case["question"], {}, sid)
        ok, detail = True, []
        if qtype == "full_plan":
            issues = trip_eval.validate_full_plan(answer, case)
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
        results.append({
            "question": case["question"], "type": qtype,
            "pass": ok, "flaky": case.get("flaky", False),
            "detail": detail, "answer": answer[:100],
        })
        tag = " (flaky)" if case.get("flaky") else ""
        print(f"  [k{k_idx+1} {i+1}/{len(CASES)}] "
              f"{'✓' if ok else '✗ ' + ';'.join(detail)}{tag} "
              f"{case['question'][:22]}", flush=True)
    return results

def main():
    k = 3
    if "--k" in sys.argv:
        k = int(sys.argv[sys.argv.index("--k") + 1])
    stamp = str(int(time.time()))
    global CASES
    CASES = json.load(open(trip_eval.CASES_FILE, encoding="utf-8"))

    all_runs = []
    for ki in range(k):
        print(f"\n───── 第 {ki+1}/{k} 轮 ─────")
        all_runs.append(run_once(stamp, ki))

    # ── 聚合: 每题k次通过次数 ──
    print("\n===== k=3 聚合报告 =====")
    n = len(CASES)
    per_q = []
    for i in range(n):
        p = sum(all_runs[ki][i]["pass"] for ki in range(k))
        per_q.append(p)
        if p < k:  # 只打印非全绿的题
            flag = " (flaky标注)" if CASES[i].get("flaky") else ""
            print(f"  {p}/{k}  {CASES[i]['question'][:30]}{flag}")
            if p == 0:
                print(f"       失败详情: {all_runs[0][i]['detail']}")

    total = sum(per_q)
    denom = n * k
    stable_p = sum(p for i, p in enumerate(per_q) if not CASES[i].get("flaky"))
    stable_d = sum(k for i in range(n) if not CASES[i].get("flaky"))
    flaky_p = sum(p for i, p in enumerate(per_q) if CASES[i].get("flaky"))
    flaky_d = denom - stable_d

    print(f"\n总通过率:  {total}/{denom} = {total/denom*100:.1f}%")
    print(f"稳定题:    {stable_p}/{stable_d} = {stable_p/stable_d*100:.1f}%")
    print(f"波动题:    {flaky_p}/{flaky_d}")

    # 全绿题(3轮全过) vs 从未全绿题
    always = sum(1 for p in per_q if p == k)
    never  = sum(1 for p in per_q if p == 0)
    print(f"3轮全绿: {always}/{n} 题 | 从未通过: {never} 题")

    out = {
        "k": k, "timestamp": stamp,
        "total": f"{total}/{denom}", "stable": f"{stable_p}/{stable_d}",
        "per_question": [
            {"question": CASES[i]["question"], "type": CASES[i].get("type"),
             "flaky": CASES[i].get("flaky", False),
             "pass_k": per_q[i], "of_k": k}
            for i in range(n)],
        "runs": all_runs,
    }
    fname = f"trip_eval_k_result_{stamp}.json"
    json.dump(out, open(fname, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print(f"\n留档: {fname}")

if __name__ == "__main__":
    main()
