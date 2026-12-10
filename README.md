# My-Agent: 从零手写的旅行规划 Agent

不依赖 Agent 框架，基于 OpenAI 原生 Function Calling 协议，从一句话生成**基于真实数据**的多日旅行行程。

```
用户: 12月25日去南京玩2天,喜欢历史
Agent: ## Day 1 (12月25日, 晴到多云, -1~10℃)
       - 上午: 总统府(评分4.9, 长江路292号, 大行宫站5号口步行450米, 约2.5小时) — 民国史核心现场
       - 下午: 南京明故宫遗址公园(评分4.6, ...)
```

## 功能

- **一句话生成多日行程**：真实天气(wttr.in) + 高德POI(评分/地址/开放时间) + LLM 按天排程
- **Planning Brief**：LLM 抽取意图(planning/query/chitchat)与字段(目的地/天数/偏好/预算)，中文数字转换（"玩两天"→2）；信息不全时反问澄清，不瞎编
- **连续对话**：跨轮 brief 记忆（"改成成都3天"直接改口），session 隔离
- **Redis 双层持久化**：`session:`历史 + `brief:`画像双 key，重启不失忆，7 天过期
- **会话历史压缩**：超 30 条触发 LLM 摘要；规划师 system 提示词保留不压缩，切点安全校验，孤儿 tool 清洗
- **多工具并行**：一轮多调用，结果按 tool_call_id 配对；断链自动清洗（根治过 400）
- **幻觉防御**：工具失败返回错误文本给模型自愈；境外/查不到如实说明，拒绝编造

## 评测（数据均落盘可复现）

| 实验 | 结果 | 存档 |
|---|---|---|
| 端到端题库 20 题 × k=3 | **通过率 59/60 = 98.3%**（唯一失败 = wttr.in 超时，外部依赖抖动计入分母） | `trip_eval_k_result_*.json` |
| 单元测试（LLM 用替身，不调真实 API） | **28/28**，0.4s | `test_unit.py` |
| A/B：高德 POI vs 纯 LLM 知识 | 结构 6/6 vs 6/6；**幻觉率 0% vs 1.4%**；A 组每景点带可核对评分/门牌/地铁口，B 组凭记忆无数据 | `compare_ab_result_*.json` |

成绩演进（详见 [EVAL_HISTORY.md](EVAL_HISTORY.md)）：旧题库基线 95% → 新题库 100%（单次）→ k=3 暴露波动后 98.3%。**单次 100% 藏住了天气 API 的可用性抖动，k 次评测让它现形**——这是从"跑分"到"评测"的区别。

## 架构设计（为什么这么做）

- **工具注册表**：func + schema 一体定义，`tools` 列表自动派生——加一个工具只写一处
- **意图路由**：只有 planning 意图且缺字段才反问；"成都冷不冷"是 query，不再被反问天数（修复过泛化）
- **错误回传哲学**：工具失败返回错误文本而非抛异常，实测模型会自愈改参数重试
- **压缩不压提示词**：位置 0 的 system 是行为约束不是对话内容，压进摘要会让"必须用 ## Day 格式"随摘要漂移；摘要作为第二条 system 紧随其后
- **模型与数据的分工**：LLM 负责理解和排程，高德负责"这个地方存不存在、什么条件"。A/B 实验证明 B 组（纯 LLM）结构上也能写行程，但每个点都不可核对——真实数据是这个 Agent 的价值锚点

## 已知局限（Known Limitations）

- **排程是 LLM 自由生成**，无确定性约束求解：不保证地理顺路、时长精确、开放时间冲突全避开（FloatTrip 类产品用 CP-SAT 解决此层；本项目当前定位是轻量对话式规划）
- weather 类评测只校验 ℃ 存在，不区分"答了天气"与"跑偏成行程"
- wttr.in / 高德个人 key 有速率限制，并发场景需加缓存
- 评测器 `validate_full_plan` 是规则校验（结构/锚点），不评内容质量

## 运行

```bash
docker run -d --name my-redis -p 6379:6379 redis:7-alpine
pip install fastapi uvicorn openai redis requests python-dotenv
# .env 放 DEEPSEEK_API_KEY 和 AMAP_KEY(高德Web服务key)
uvicorn server:app --host 0.0.0.0 --port 8000
```

命令行直接体验旅行 Agent：`python trip_agent.py`

## 测试

```bash
python -m pytest test_unit.py -v          # 单元测试28例,不调LLM,0.4s
python trip_eval_k.py --k 3               # 端到端评测,20题x3轮(调真实LLM+工具)
python compare_ab.py --k 2                # A/B对比实验(调真实LLM+高德)
```

| 服务 | 端点 |
|---|---|
| FastAPI (server.py) | POST /ask, POST /ask/stream(SSE), GET /sessions/{id} |
