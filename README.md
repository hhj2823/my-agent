# My-Agent: 从零手写的 Function Calling Agent 服务

不依赖 Agent 框架，基于 OpenAI 原生 Function Calling 协议实现的多工具 Agent 服务。

## 功能

- **三个工具**：真实天气(wttr.in) / 体重查询(模拟) / 菜谱RAG检索(C8知识库323道菜,混合检索+RRF)
- **多轮对话**：session 隔离，支持指代理解("那上海呢")
- **会话历史压缩**：超20条触发 LLM 摘要,含切点安全校验与孤儿 tool 清洗
- **流式输出**：SSE,打字机效果
- **幻觉工具容错**：不存在的工具调用返回错误文本给模型,模型自行纠正
- **Redis 持久化**：会话重启不失忆

## 架构设计

<这里放你最想强调的2-3个设计决策,比如>
- 工具注册表: func+schema一体定义,tools列表自动派生
- 双层存储: 内存工作副本(循环内高频append)+Redis落盘(请求边界一次)
- 错误回传哲学: 工具失败返回错误文本而非抛异常(实测模型会自愈重试)

## 运行

docker run -d --name my-redis -p 6379:6379 redis:7-alpine
pip install fastapi uvicorn openai redis requests python-dotenv
# .env 放 DEEPSEEK_API_KEY
uvicorn server:app --host 0.0.0.0 --port 8000

## 测试

curl -X POST http://localhost:8000/ask -H "Content-Type: application/json" \
  -d '{"session_id":"u1","question":"杭州天气怎么样"}'