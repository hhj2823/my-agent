from fastapi import FastAPI
from pydantic import BaseModel          # ← C5 学的 Pydantic,这里用来定义请求格式
from openai import OpenAI
import os
from dotenv import load_dotenv
import json
load_dotenv()

client = OpenAI(
    api_key=os.getenv("DEEPSEEK_API_KEY"),
    base_url="https://api.deepseek.com",
)

SESSIONS: dict[str, list] = {}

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
}

tools = [item["schema"] for item in TOOL_REGISTRY.values()]   

def run_agent(question:str,session_id: str) -> str:
    messages = SESSIONS.setdefault(session_id, [])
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
            return message.content
    return "已达最大迭代次数,未能完成回答"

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
    return {"history": SESSIONS.get(session_id, [])}