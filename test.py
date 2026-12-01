from openai import OpenAI
import os
from dotenv import load_dotenv
load_dotenv()

# 初始化 OpenAI 客户端
client = OpenAI(
    api_key=os.getenv("DEEPSEEK_API_KEY"),
    base_url="https://api.deepseek.com",
)


# 定义一个函数，用于发送消息并获取模型的响应
def send_messages(messages, tools=None):
    response = client.chat.completions.create(
        model ="deepseek-chat",
        messages=messages,
        tools=tools,
        tool_choice="auto",  # 让模型自主决定是否调用工具
    )
    return response.choices[0].message

def get_weather(args):
    return "24℃,晴朗"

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

# 1. 用户提问，模型决策调用工具
for i in range(10):
    content = input("请输入想问的问题；")
    messages = [{"role": "user", "content": content}]
    for j in range(10):
        message = send_messages(messages, tools=tools)
        # 2. 执行工具，并将结果返回模型
        if message.tool_calls:
            # 将模型的回复（包含工具调用请求）添加到消息历史中
            messages.append(message)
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
            # 如果模型没有调用工具，直接打印其回答
            print(f"Model> {message.content}")
            break
