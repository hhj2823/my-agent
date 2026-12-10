"""旅行Agent 生成多日行程
流程: 解析需求 → 查目的地天气 → LLM生成景点池 → 按天排程 → 输出
"""
from openai import OpenAI
import os, json
from dotenv import load_dotenv
load_dotenv()
os.environ.pop('http_proxy', None)
os.environ.pop('https_proxy', None)
# 定义Brief结构(哪些字段必须有才算"信息齐")
REQUIRED_FIELDS = ["destination", "days"]        # 必填:目的地+天数
OPTIONAL_FIELDS = ["preference", "budget"]       # 选填:偏好/预算 

HISTORY_LIMIT = 30

import redis
rdb = redis.Redis(host="localhost", port=6379, decode_responses=True)
AMAP_KEY = os.getenv("AMAP_KEY")
client = OpenAI(
    api_key=os.getenv("DEEPSEEK_API_KEY"),
    base_url="https://api.deepseek.com",
)

import requests

def load_session(session_id):
    """从Redis读会话历史,读不到返回空列表"""
    data = rdb.get(f"session:{session_id}")
    return json.loads(data) if data else []

def save_session(session_id, messages):
    """把会话历史写回Redis"""
    rdb.set(f"session:{session_id}", json.dumps(messages, ensure_ascii=False))
    rdb.expire(f"session:{session_id}", 7 * 86400)      # 7天自动过期

def load_brief(session_id):
    data = rdb.get(f"brief:{session_id}")
    return json.loads(data) if data else {}

def save_brief(session_id, brief):
    rdb.set(f"brief:{session_id}", json.dumps(brief, ensure_ascii=False))
    rdb.expire(f"brief:{session_id}", 7 * 86400)        # 同步过期

def send_messages(messages, tools=None):
    response = client.chat.completions.create(
        model="deepseek-chat", messages=messages, tools=tools, tool_choice="auto",
    )
    return response.choices[0].message      # 非流式:直接返回完整message,无需拼接

def search_pois(args):
    """查真实景点: args = '{"city": "南京", "keyword": "历史 景点"}'"""
    try:
        p = json.loads(args)
        print(f"🔍 [search_pois] 被调用: {p}")
        city = p.get("city", "")
        keyword = p.get("keyword", "景点")
        url = ("https://restapi.amap.com/v3/place/text"
               f"?keywords={keyword}&city={city}"
               f"&types=风景名胜&offset=5&key={AMAP_KEY}")
        r = requests.get(url, timeout=5).json()
        if r.get("status") != "1" or not r.get("pois"):
            return f"错误: 未查到{city}的相关景点"
        # 清洗: 只留模型排程需要的字段
        out = []
        for poi in r["pois"][:5]:
            rating = poi.get("biz_ext", {}).get("rating", "暂无")
            out.append(f"{poi['name']} | 评分:{rating} | {poi.get('address','')}"
                       f" | 开放:{poi.get('opentime2','')}")
        return "\n".join(out)
    except Exception as e:
        return f"错误: POI服务不可用 ({e})"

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
                {"role": "system", "content": 
                '''你是旅行景点专家。列出该城市最值得去的景点,严格按以下JSON格式输出,不要输出其他内容:
                {"spots": [{"name": "景点名", "desc": "一句话说明", "hours": "建议时长", "tags": ["历史"/"自然"/"美食"...]}]}
                '''},  
                
                # {"role": "system", "content": "你是旅行景点专家。列出该城市最值得去的景点,每个附一行说明和建议游玩时长。只输出列表。"},
                {"role": "user", "content": f"{p.get('city')},玩{p.get('days',2)}天,偏好:{p.get('preference','不限')}"}
            ],
        )
        content = resp.choices[0].message.content
        content = content.strip().removeprefix("```json").removesuffix("```").strip()
        data = json.loads(content)
        return json.dumps(data, ensure_ascii=False)
    except Exception as e:
        return f"错误: 景点生成失败 ({e})"

# 用LLM从用户话里抽取字段(一次小调用)
def extract_brief(question, existing_brief=None) -> dict:
    """从用户的话里抽取旅行信息,合并到已有brief上,返回当前brief"""
    existing = existing_brief or {}
    resp = client.chat.completions.create(
        model="deepseek-chat",
        messages=[
            {"role": "system", "content": 
            '''你是信息抽取器。先判断用户意图:用户是否在请求"规划行程"或"查询旅行信息"?
            意图判断规则:
            - planning: 用户表达了旅行意愿(如"想去玩""帮我规划""去XX玩")——即使没说具体目的地也算
            - query: 只查询旅行相关信息(天气/某类景点),不要求生成完整行程
            - chitchat: 与旅行无关的闲聊
            严格按以下JSON格式输出,不要输出其他内容:
            {"intent": "planning"或"query"或"chitchat",
            "destination": "目的地城市或null",
            "days": 天数或null,
            "preference": "偏好或null",
            "budget": 预算或null}
            规则:days填阿拉伯数字;中文数字要转换,如'两天'→2、'三天'→3、'一周'→7。
            只抽取用户明确提到的信息;没提到的字段填null;days填数字。'''
            },  
            
            # {"role": "system", "content": "你是旅行景点专家。列出该城市最值得去的景点,每个附一行说明和建议游玩时长。只输出列表。"},
            {"role": "user", "content":question},
        ],
    )   
    content = resp.choices[0].message.content
    content = content.strip().removeprefix("```json").removesuffix("```").strip()
    extracted = json.loads(content)

    merged = dict(existing)
    for k, v in extracted.items():
        if v is not None:
            merged[k] = v
    return merged 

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
    "search_pois": {
        "func": search_pois,
        "schema": {
        "type": "function",
        "function": {
            "name": "search_pois",
            "description": "搜索指定地点的景点",
            "parameters": {
                "type": "object",
                "properties": {
                    "city": {
                        "type": "string",
                        "description": "城市",
                    },
                    "keyword": {
                        "type": "string",
                        "description": "搜索关键词",
                    }
                },
                "required": ["city"]  #需要城市  必填
            },
        },        
        },
    },
}
tools = [item["schema"] for item in TOOL_REGISTRY.values()]
def run_trip_agent(question: str, brief: dict,session_id: str) -> str:
    MAX_ITERATIONS = 10
    # ── Planning Brief: 先抽取信息,缺关键项则反问 ──
    brief = extract_brief(question,brief)
    intent = brief.get("intent", "planning")     # 抽不出来默认按planning(保守)
    save_brief(session_id, brief)
    missing = [f for f in REQUIRED_FIELDS if not brief.get(f)]
    if intent == "planning" and missing:         # ← 只有规划意图才反问
        need = "、".join({"destination": "目的地", "days": "天数"}[f] for f in missing)
        return f"好的!为了帮你做规划,请告诉我:{need}..."

    if intent == "chitchat":                     # 非旅行话题,直接闲聊回应(走原循环,不硬拦)
        pass  # 让它自然走循环,模型自己看着办
    # ── 信息齐,把brief拼进需求,进入规划 ──
        # ── 信息齐或非规划类,进入对应流程 ──
    if intent == "planning":
            enriched = (f"目的地:{brief.get('destination','未定')},玩{brief.get('days','?')}天"
                + (f",偏好:{brief['preference']}" if brief.get("preference") else ""))
    
    messages = load_session(session_id)

    compress_history(messages)  # 压缩历史对话
    clean_orphan_tools(messages) 
    if not messages or messages[0].get("role") != "system":
        messages.insert(0,
            {"role": "system", "content": """你是旅行规划师。最终回答必须严格按以下markdown结构输出,基于工具提供的真实数据,不要编造景点:
            生成行程前,必须先调用 search_pois 工具查询目的地的真实景点(获取评分/地址/开放时间),禁止仅凭记忆列出景点。
            ## Day 的数量必须严格等于用户要求的天数,不要把抵达日、返程日算作单独的游玩日。
            ## Day 1 (日期, 天气)
            - 上午: 景点名(时长) — 推荐理由
            - 下午: 景点名(时长) — 推荐理由
            ## Day 2 (同上格式)
            ## ⚠️ 提示
            (天气/预约/交通注意事项)
            注意:必须使用"## Day 1"、"## Day 2"这样的markdown二级标题作为每天的开头,严格遵循此格式。
            """},)
    messages.append(
    {"role": "user", "content": question})
    for j in range(MAX_ITERATIONS):
        import json as _dj
        open("/tmp/dbg_msgs.json", "w", encoding="utf-8").write(
            _dj.dumps(messages, ensure_ascii=False, indent=1, default=str))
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
                    try:
                        tool_output = tool_func(tool_call.function.arguments)
                    except Exception as e:
                        tool_output = f"错误: 工具执行异常 ({e})"
                messages.append({"role": "tool",
                                 "tool_call_id": tool_call.id,
                                 "content": tool_output})
            continue
        else:
            #return message.content
            messages.append({"role": "assistant", "content": message.content})
            save_session(session_id, messages)
            return message.content
    return "已达最大迭代次数,未能完成回答"

def clean_orphan_tools(messages):
    """删除孤儿tool消息/摘除断链assistant的tool_calls —— 每次请求都执行"""
    while messages and messages[0].get("role") == "tool":
        messages.pop(0)
    cleaned = []
    pending_tc = 0          # 当前assistant组还欠几条tool结果
    for m in messages:
        if m.get("role") == "tool":
            if pending_tc > 0:              # 本组还有欠账 → 保留
                pending_tc -= 1
                cleaned.append(m)
            # 没欠账的tool = 真孤儿 → 丢弃
        else:
            # 欠账已还清的新消息 → 把上一assistant的tc字段摘掉(已全部响应)
            if cleaned and cleaned[-1].get("role") == "assistant" \
               and cleaned[-1].get("tool_calls") and pending_tc == 0:
                cleaned[-1] = {k: v for k, v in cleaned[-1].items() if k != "tool_calls"}
            n_tc = len(m.get("tool_calls") or [])
            cleaned.append(m)
            pending_tc = n_tc               # 新assistant开始记账
    messages[:] = cleaned

def compress_history(messages):
    if len(messages) <= HISTORY_LIMIT:
        return                                    # ← 提前返回,比包一整层缩进干净

    while messages and messages[0].get("role") in ("tool", "system") and \
          messages[0].get("role") == "tool":
        messages.pop(0)          # 开头是孤儿tool → 删
    # 更通用:任何位置tool消息检查前一条是否为带tool_calls的assistant
    cleaned = []
    pending_tc = 0          # 当前assistant组还欠几条tool结果
    for m in messages:
        if m.get("role") == "tool":
            if pending_tc > 0:              # 本组还有欠账 → 保留
                pending_tc -= 1
                cleaned.append(m)
            # 没欠账的tool = 真孤儿 → 丢弃
        else:
            # 还清了欠账的新消息 → 把上一assistant的tc字段摘掉(已全部响应)
            if cleaned and cleaned[-1].get("role") == "assistant" \
               and cleaned[-1].get("tool_calls") and pending_tc == 0:
                cleaned[-1] = {k: v for k, v in cleaned[-1].items() if k != "tool_calls"}
            n_tc = len(m.get("tool_calls") or [])
            cleaned.append(m)
            pending_tc = n_tc               # 新assistant开始记账
    messages[:] = cleaned

    # ── 切点v3: 切点永远是最后一个user消息 ──
    last_user = max((i for i, m in enumerate(messages) if m["role"] == "user"),
                    default=None)
    if last_user is None or last_user < 6:   # 没有user,或保留区不足6条 → 放弃压缩
        return
    old = messages[:last_user]               # 切点=最后一个user之前
    recent = messages[last_user:]            # user及其后全部保留
    # 位置0的system(旅行规划师提示词)不参与摘要,原样保留——
    # 它是行为约束不是对话内容,压进摘要会让格式要求随摘要漂移
    sys_prompt = old[0] if old and old[0].get("role") == "system" else None
    if sys_prompt is not None:
        old = old[1:]
    # 最后一个user之前的区域,天然以user开头、配对完整(因为是从user开始的完整轮次)
    old_text = "\n".join(
        f"[{m.get('role','?')}] {str(m.get('content',''))[:200]}"
        for m in old
    )
    try:
        resp = client.chat.completions.create(
            model="deepseek-chat",
            messages=[
                {"role": "system", "content": "你是对话摘要器。把对话历史压缩成要点摘要,保留:用户聊过的话题、提出的需求、做过的事。200字以内,只输出摘要。"},
                {"role": "user", "content": old_text},
            ],
        )
        summary = resp.choices[0].message.content
    except Exception as e:
        print(f"⚠️ 历史压缩失败,本次跳过({e})")     # 提示但不断链
        return                                      # 保留完整历史,下轮再试压缩
    compressed = [                          # 摘要作为第二条system,跟在提示词后
        {"role": "system", "content": f"此前对话摘要: {summary}"},
    ]
    if sys_prompt is not None:
        compressed.insert(0, sys_prompt)
    messages[:] = compressed + [*recent]    # 原地替换(保留引用!)


if __name__ == "__main__":
    brief = load_brief("cli_user")                       # ← brief提到循环外,跨轮保留
    print("旅行Agent v0.2 (输入'退出'结束)")
    while True:
        q = input("\n你的旅行计划: ").strip()
        if not q or q in ("退出", "quit"):
            break
        print(run_trip_agent(q, brief,"cli_user"))    # ← brief传进去