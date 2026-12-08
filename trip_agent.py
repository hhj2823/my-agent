"""旅行Agent v0.1: 一句话生成多日行程
流程: 解析需求 → 查目的地天气 → LLM生成景点池 → 按天排程 → 输出
"""
from openai import OpenAI
import os, json
from dotenv import load_dotenv
load_dotenv()

client = OpenAI(
    api_key=os.getenv("DEEPSEEK_API_KEY"),
    base_url="https://api.deepseek.com",
)

import requests

def send_messages(messages, tools=None):
    response = client.chat.completions.create(
        model="deepseek-chat", messages=messages, tools=tools, tool_choice="auto",
    )
    return response.choices[0].message      # 非流式:直接返回完整message,无需拼接

def get_weather(args):
    """复用server.py的真工具: args = '{"city": "南京", "days": 2}'"""
    try:
        p = json.loads(args)
        city = p.get("city", "")
        r = requests.get(f"https://wttr.in/{city}?format=j1", timeout=5)
        days = r.json()["weather"]
        # 取未来days天的预报(wttr.in自带3天预报,正好)
        out = []
        for d in days[: p.get("days", 2)]:
            out.append(f"{d['date']}: {d['mintempC']}~{d['maxtempC']}℃, {d['hourly'][4]['weatherDesc'][0]['value']}")
        return "; ".join(out)
    except Exception as e:
        return f"错误: 天气服务不可用 ({e})"

def generate_itinerary(args):
    """让DeepSeek列出目的地景点池(用通用知识) args = '{"city": "南京", "days": 2, "preference": "历史"}'"""
    try:
        p = json.loads(args)
        resp = client.chat.completions.create(
            model="deepseek-chat",
            messages=[
                {"role": "system", "content": "你是旅行景点专家。列出该城市最值得去的景点,每个附一行说明和建议游玩时长。只输出列表。"},
                {"role": "user", "content": f"{p.get('city')},玩{p.get('days',2)}天,偏好:{p.get('preference','不限')}"}
            ],
        )
        return resp.choices[0].message.content
    except Exception as e:
        return f"错误: 景点生成失败 ({e})"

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
    "generate_itinerary": {
        "func": generate_itinerary,
        "schema": {
            "type": "function",
            "function": {
                "name": "generate_itinerary",
                "description": "生成旅行行程",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "city": {
                            "type": "string",
                            "description": "目的地城市",
                        },
                        "days": {
                            "type": "integer",
                            "description": "游玩天数",
                        },
                        "preference": {
                            "type": "string",
                            "description": "旅行偏好",
                        }
                    },
                    "required": ["city", "days"]  # 需要城市和天数  必填
                },
            },
        },
    },
}
tools = [item["schema"] for item in TOOL_REGISTRY.values()]
def run_trip_agent(question: str) -> str:
    """和你的run_agent同构: 循环[调LLM→执行工具→回传]"""
    ...  # 你从server.py的run_agent搬,工具分发逻辑原样复用
    messages = [{"role": "user", "content": question}]
    for j in range(10):
        message = send_messages(messages, tools=tools)
        if message.tool_calls:
            # 工具调用请求入档(标准dict格式,和server.py一致)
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
            # 逐个执行工具
            for tool_call in message.tool_calls:
                name = tool_call.function.name
                tool_func = TOOL_REGISTRY.get(name, {}).get("func")
                if tool_func is None:
                    tool_output = f"错误: 工具 {name} 不存在"
                else:
                    tool_output = tool_func(tool_call.function.arguments)
                messages.append({"role": "tool",
                                 "tool_call_id": tool_call.id,
                                 "content": tool_output})
            continue
        else:
            return message.content
    return "已达最大迭代次数,未能完成回答"

if __name__ == "__main__":
    q = input("你的旅行计划: ")   # 例: 12月25日去南京玩2天,喜欢历史
    print(run_trip_agent(q))