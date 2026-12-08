# ~/my-agent/eval.py
import requests, json, time

EVAL_SET = "eval_set.json"      # 题库文件(你来写)
API = "http://localhost:8000/ask"

def run_eval():
    cases = json.load(open(EVAL_SET, encoding="utf-8"))
    results = []
    for i, case in enumerate(cases):
        session_id = f"eval_{int(time.time())}_{i}"     # 每题独立会话,互不污染
        r = requests.post(API, json={
            "session_id": session_id,
            "question": case["question"]
        }, timeout=120)
        answer = r.json().get("answer", "")
        expect_tool = case.get("expect_tool")

        # 评两个维度: 工具选对没 / 回答含关键词没
        tool_hit = _check_tool(session_id, expect_tool)
        kw_hit = all(kw in answer for kw in case.get("expect_keywords", []))

        results.append({
            "question": case["question"],
            "tool_ok": tool_hit,
            "keywords_ok": kw_hit,
            "answer_preview": answer[:50],
        })
        print(f"[{i+1}/{len(cases)}] 工具{'✓' if tool_hit else '✗'} 关键词{'✓' if kw_hit else '✗'} {case['question'][:20]}")

    # 汇总
    total = len(results)
    tool_rate = sum(r["tool_ok"] for r in results) / total * 100
    kw_rate = sum(r["keywords_ok"] for r in results) / total * 100
    print(f"\n===== 评测报告 =====")
    print(f"工具选对率: {tool_rate:.0f}%")
    print(f"关键词覆盖率: {kw_rate:.0f}%")
    json.dump(results, open("eval_result.json", "w", encoding="utf-8"),
              ensure_ascii=False, indent=2)

def _check_tool(session_id, expect_tool):
    """查该session历史,看模型是否调用了期望的工具"""
    if expect_tool is None:      # 期望不调工具
        hist = requests.get(f"{API.replace('/ask','')}/sessions/{session_id}").json()["history"]
        return not any("tool_calls" in m for m in hist if m.get("role") == "assistant")
    hist = requests.get(f"{API.replace('/ask','')}/sessions/{session_id}").json()["history"]
    return any(expect_tool in str(m.get("tool_calls", "")) for m in hist if m.get("role") == "assistant")

if __name__ == "__main__":
    run_eval()