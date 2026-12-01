# My-Agent: 手写的 Function Calling Agent 服务

## 核心设计
- **工具注册表**：func 与 schema 一体定义，tools 列表自动派生，加工具只需一处
- **幻觉容错**：模型调用不存在的工具时，错误信息作为对话内容回传，模型自行纠错/改道
- **多轮记忆**：SESSIONS 按 session_id 隔离会话历史，支持指代理解（"那上海呢"）
- **ReAct 循环**：Reasoning → Acting → Observation 循环，最大迭代数兜底

## 运行
pip install fastapi uvicorn openai python-dotenv
echo "DEEPSEEK_API_KEY=你的key" > .env
uvicorn server:app --host 0.0.0.0 --port 8000

## 测试
curl -X POST http://localhost:8000/ask -H "Content-Type: application/json" \
  -d '{"session_id":"u1","question":"杭州天气怎么样"}'
