from fastapi import FastAPI
from pydantic import BaseModel          # ← C5 学的 Pydantic,这里用来定义请求格式
from openai import OpenAI
import os
from dotenv import load_dotenv
import json
load_dotenv()

import requests
import json as _json

import redis
rdb = redis.Redis(host="localhost", port=6379, decode_responses=True)

#client 初始化
client = OpenAI(
    api_key=os.getenv("DEEPSEEK_API_KEY"),
    base_url="https://api.deepseek.com",
)

# ── 菜谱知识库:服务启动时加载一次(C8的全套零件) ──
import sys
sys.path.insert(0, "/home/lby/all-in-rag/code/C8")
import logging; logging.basicConfig(level=logging.ERROR)
from rag_modules import DataPreparationModule, IndexConstructionModule, RetrievalOptimizationModule

print("正在加载菜谱知识库(约30秒)...")
_d = DataPreparationModule("/home/lby/all-in-rag/data/C8/cook")
_d.load_documents()
_chunks = _d.chunk_documents()
_i = IndexConstructionModule("/home/lby/all-in-rag/models/bge-small-zh-v1.5")
_vectorstore = _i.load_index() or _i.build_vector_index(_chunks)
_recipes = RetrievalOptimizationModule(_vectorstore, _chunks)
print(f"✅ 菜谱知识库就绪: {len(_chunks)}块")


SESSIONS: dict[str, list] = {}

def load_session(session_id):
    """从Redis读会话历史,读不到返回空列表"""
    data = rdb.get(f"session:{session_id}")
    return _json.loads(data) if data else []

def save_session(session_id, messages):
    """把会话历史写回Redis"""
    rdb.set(f"session:{session_id}", _json.dumps(messages, ensure_ascii=False))

# 定义一个函数，用于发送消息并获取模型的响应
def send_messages(messages, tools=None):
    from types import SimpleNamespace
    response = client.chat.completions.create(
        model ="deepseek-chat",
        messages=messages,
        tools=tools,
        tool_choice="auto",  # 让模型自主决定是否调用工具
        stream=True,
    )
    content_parts = []                   # 收内容token
    tool_calls_acc = {}                  # 收工具调用(增量拼接)    
    
    
    for chunk in response:
        delta = chunk.choices[0].delta
        if delta.content:
            content_parts.append(delta.content)
        if delta.tool_calls:
            for tc in delta.tool_calls:
                idx = tc.index
                if idx not in tool_calls_acc:
                    tool_calls_acc[idx] = {"id": "", "name": "", "arguments": ""}
                if tc.id: tool_calls_acc[idx]["id"] += tc.id
                if tc.function and tc.function.name:
                    tool_calls_acc[idx]["name"] += tc.function.name
                if tc.function and tc.function.arguments:
                    tool_calls_acc[idx]["arguments"] += tc.function.arguments

    content = "".join(content_parts)
    if tool_calls_acc:
        # 拼装成和之前 message.tool_calls 相同的结构,复用现有分发逻辑
        # (用 types.SimpleNamespace 模拟原对象结构)
        calls = [SimpleNamespace(
            id=v["id"],
            function=SimpleNamespace(name=v["name"], arguments=v["arguments"])
        ) for v in tool_calls_acc.values()]
        return SimpleNamespace(content=content or None,tool_calls=calls)
    return SimpleNamespace(content=content or None, tool_calls=None)    

def get_weather(args):
    """真查天气:args是JSON字符串,解析出城市,调wttr.in"""
    import requests
    try:
        location = json.loads(args).get("location", "杭州")
        r = requests.get(f"https://wttr.in/{location}?format=j1", timeout=5)
        data = r.json()["current_condition"][0]
        desc = data["weatherDesc"][0]["value"]
        return f"{location}: 当前{data['temp_C']}℃, {desc}, 湿度{data['humidity']}%"
    except Exception as e:
        return f"错误: 天气服务不可用 ({e})"

def get_weight(args):
    return "50kg"

def search_recipes(args):
    """真检索:解析query,调C8混合检索,返回带来源的完整段落"""
    try:
        query = json.loads(args).get("query", "")
        docs = _recipes.hybrid_search(query, top_k=3)
        if not docs:
            return "未找到相关菜谱"
        parts = []
        for i, d in enumerate(docs, 1):
            m = d.metadata
            dish = m.get("dish_name", "未知菜谱")
            section = m.get("二级标题", "")          # 该块讲的是哪部分(原料/计算...)
            source = f"{dish}" + (f"-{section}" if section else "")
            parts.append(
                f"[菜谱{i} | {source} | 分类:{m.get('category','?')} | "
                f"难度:{m.get('difficulty','?')}]\n{d.page_content[:800]}"
            )
        return "\n\n".join(parts)
    except Exception as e:
        return f"错误: 菜谱检索不可用 ({e})"

# ── 注册表:名字 → 函数 ──
TOOL_REGISTRY = {
    "get_weather": {
        "func": get_weather,
        "schema": {
        "type": "function",
        "function": {
            "name": "get_weather",
            "description": "获取指定地点的天气信息",
            "parameters": {
                "type": "object",
                "properties": {
                    "location": {
                        "type": "string",
                        "description": "城市和省份，例如：杭州市, 浙江省",
                    }
                },
                "required": ["location"]  #需要地点  必填
            },
        },        
        },
    },
    "get_weight": {
        "func" :get_weight,
        "schema":{
        "type": "function",
        "function": {
            "name": "get_weight",
            "description": "获取指定人的体重信息",
            "parameters": {
                "type": "object",
                "properties": {
                    "people": {
                        "type": "string",
                        "description": "人名 , 例如：李华",
                    }
                },
                "required": ["people"]  #需要地点  必填
            },
        },        
    },
    },
    "search_recipes": {
        "func": search_recipes,
        "schema": {
            "type": "function",
            "function": {
                "name": "search_recipes",
                "description": "在323道菜谱的知识库中检索。适用:用户问菜谱、做法、推荐菜、食材搭配。不适用:天气、体重等非菜谱问题。",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "query": {"type": "string", "description": "检索关键词,如:简单家常菜 / 低脂减脂餐"}
                    },
                    "required": ["query"],
                },
            },
        },
    },
}

tools = [item["schema"] for item in TOOL_REGISTRY.values()]   

HISTORY_LIMIT = 20   # 超过20条消息触发压缩

def run_agent(question:str,session_id: str) -> str:
    messages = load_session(session_id)
    compress_history(messages)  # 压缩历史对话
    messages.append({"role": "user", "content": question})   
    for j in range(10):
        message = send_messages(messages, tools=tools)
        # 2. 执行工具，并将结果返回模型
        if message.tool_calls:
            # 将模型的回复（包含工具调用请求）添加到消息历史中
            messages.append({
                "role": "assistant",
                "content": message.content,
                "tool_calls": [
                    {"id": tc.id, "type": "function",
                     "function": {"name": tc.function.name,
                                  "arguments": tc.function.arguments}}
                    for tc in message.tool_calls
                ],
            })
            for tool_call in message.tool_calls:
                name = tool_call.function.name
                tool_func = TOOL_REGISTRY.get(name, {}).get("func")
                if tool_func is None:
                    tool_output = f"错误: 工具 {name} 不存在"
                else:
                    tool_output = tool_func(tool_call.function.arguments)

                # 将工具的执行结果作为一个新的消息添加到历史中
                messages.append({"role": "tool", 
                                "tool_call_id": tool_call.id, 
                                "content": tool_output})
            continue
        else:
            messages.append({"role": "assistant", "content": message.content})
            save_session(session_id, messages)
            return message.content
        save_session(session_id, messages)
    return "已达最大迭代次数,未能完成回答"

def compress_history(messages):
    if len(messages) <= HISTORY_LIMIT:
        return                                    # ← 提前返回,比包一整层缩进干净

    while messages and messages[0].get("role") in ("tool", "system") and \
          messages[0].get("role") == "tool":
        messages.pop(0)          # 开头是孤儿tool → 删
    # 更通用:任何位置tool消息检查前一条是否为带tool_calls的assistant
    cleaned = []
    for m in messages:
        if m.get("role") == "tool":
            prev = cleaned[-1] if cleaned else None
            if prev and prev.get("role") == "assistant" and prev.get("tool_calls"):
                cleaned.append(m)          # 配对完整,保留
            # 没配对 → 丢弃这条孤儿tool(它携带的信息已在后续回答中体现)
        else:
            # assistant若带tool_calls,下一条必须是tool——若上一条cleaned的assistant
            # 带tool_calls但这条不是tool,说明中间断了,把该assistant的tool_calls字段清空
            if cleaned and cleaned[-1].get("role") == "assistant" \
               and cleaned[-1].get("tool_calls") and m.get("role") != "tool":
                cleaned[-1] = {k: v for k, v in cleaned[-1].items() if k != "tool_calls"}
            cleaned.append(m)
    messages[:] = cleaned                  # 原地替换

    old = messages[:-6]                       # 最老的部分
    recent = messages[-6:]                        # 最近6条(原样保留)

    # ── 切点安全校验:recent[0] 不能是 tool 消息(否则它前面配对的tool_calls被切走) ──
    # 向前回退,直到切点落在 user 消息上(user 消息永远是安全的新对话起点)
    while recent and recent[0].get("role") != "user":
        recent.insert(0, old.pop())     # 把切点前移一条:从old尾取,插到recent头
    if not old:                          # 全部退完了还没找到user(极端情况),放弃压缩
        return

    old_text = "\n".join(
        f"[{m.get('role','?')}] {str(m.get('content',''))[:200]}"
        for m in old
    )
    resp = client.chat.completions.create(
        model="deepseek-chat",
        messages=[        
            {"role": "system", "content": "你是对话摘要器。把对话历史压缩成要点摘要,保留:用户聊过的话题、提出的需求、做过的事。200字以内,只输出摘要。"},
            {"role": "user", "content": old_text},
        ],
    )
    summary = resp.choices[0].message.content
    messages[:] = [                           # 原地替换(保留引用!)
        {"role": "system", "content": f"此前对话摘要: {summary}"},
        *recent                  # 最近6条原样保留
    ]

app = FastAPI()

from fastapi.responses import StreamingResponse

class AskRequest(BaseModel):            # 定义"点单格式":客人必须传什么
    question: str
    session_id: str = "default"
@app.post("/ask/stream")
def ask_stream(req: AskRequest):
    def generate():
        answer = run_agent(req.question, req.session_id)
        # 逐字推:这里先把最终答案切片推流;真逐token版等①跑通后再改
        for ch in answer:
            yield f"data: {json.dumps({'delta': ch}, ensure_ascii=False)}\n\n"
        yield "data: [DONE]\n\n"
    return StreamingResponse(generate(), media_type="text/event-stream")

@app.post("/ask")                       # 装饰器!和 C7 的 @tool 一个思想:
def ask(req: AskRequest):               # 挂上这行,这个函数就从"普通函数"变成
    # 这里放你 test.py 的 Agent 核心逻辑  # "收到POST /ask 请求时执行的函数"
    answer = run_agent(req.question,req.session_id)
    return {"answer": answer}           # FastAPI 自动把字典变成 JSON 回给客人

@app.get("/sessions/{session_id}")
def get_session(session_id: str):
    return {"history": SESSIONS.get(session_id)}