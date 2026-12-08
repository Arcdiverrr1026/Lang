import math

from dotenv import load_dotenv
from langchain_core.messages import (
    BaseMessage,
    HumanMessage,
    SystemMessage,
    message_chunk_to_message,
    trim_messages,
)
from langchain_openai import ChatOpenAI

load_dotenv()

model = ChatOpenAI(
    model="deepseek-v4-flash",
    stream_usage=True,  # 请求流结束时的 token 用量（需要接口支持）
)

# ---------- 预算配置 ----------
# DeepSeek V4 的上下文窗口是 1M，远大于日常对话需要。
# 下面两个数字是为了控制成本、延迟和长对话质量而自设的上限，不是模型的硬限制。
SUMMARY_TRIGGER = 6000  # 历史超过这个 token 数，先做摘要压缩
HISTORY_BUDGET = 8000  # 兜底裁剪的硬上限，要比 SUMMARY_TRIGGER 大
KEEP_RECENT = 4  # 摘要时原样保留最近几条消息

SUMMARY_PREFIX = "[此前对话的摘要]"
SUMMARY_PROMPT = (
    "请把下面的对话压缩成简短摘要，保留用户的关键信息（姓名、偏好等）、"
    "已做的决定和未解决的问题，不要编造内容。"
)


# ---------- token 计数器（按 DeepSeek 官方换算比例） ----------
CN_TOKEN_PER_CHAR = 0.6  # 官方：1 个中文字符 ≈ 0.6 token
EN_TOKEN_PER_CHAR = 0.3  # 官方：1 个英文字符 ≈ 0.3 token
PER_MESSAGE_OVERHEAD = 4  # 每条消息的角色/格式开销，经验值


def estimate_tokens(messages: list[BaseMessage]) -> int:
    """按 DeepSeek 官方给的换算比例估算 token 数。
    码点 >= U+2E80 的字符（汉字、中文标点等）按中文算，其余按英文算。
    这是估算值，真实用量以接口返回的 usage 为准。
    """
    total = 0.0
    for m in messages:
        for ch in str(m.content):
            total += CN_TOKEN_PER_CHAR if ch >= "\u2e80" else EN_TOKEN_PER_CHAR
        total += PER_MESSAGE_OVERHEAD
    return math.ceil(total)  # 向上取整


# ---------- 第一层：摘要压缩（尽量保住信息） ----------
def format_messages(messages: list[BaseMessage]) -> str:
    return "\n".join(f"{m.type}: {m.content}" for m in messages)


def summarize_history(
    messages: list[BaseMessage],
    llm,
    trigger_tokens: int = SUMMARY_TRIGGER,
    keep_recent: int = KEEP_RECENT,
    token_counter=estimate_tokens,
) -> list[BaseMessage]:
    """超过 token 阈值时，把旧消息压成一条摘要，最近几条原样保留。"""
    # 没超阈值，原样返回
    if token_counter(messages) <= trigger_tokens:
        return messages

    system_msgs = [m for m in messages if isinstance(m, SystemMessage)]
    convo = [m for m in messages if not isinstance(m, SystemMessage)]

    # 切分点向前调整，保证"最近消息"从 HumanMessage 开始，不拆散问答配对
    cut = len(convo) - keep_recent
    while cut > 0 and not isinstance(convo[cut], HumanMessage):
        cut -= 1
    if cut <= 0:
        return messages  # 没有可摘要的旧消息

    old, recent = convo[:cut], convo[cut:]

    summary = llm.invoke(
        [
            SystemMessage(content=SUMMARY_PROMPT),
            HumanMessage(content=format_messages(old)),
        ]
    ).content

    # 用 HumanMessage 承载摘要。下次再触发时，这条摘要也会被当作旧消息一起压缩（滚动摘要）  # noqa: E501
    summary_msg = HumanMessage(content=f"{SUMMARY_PREFIX}\n{summary}")
    return system_msgs + [summary_msg] + recent


# ---------- 第二层：按 token 裁剪（兜底，保证不超上限） ----------
def trim_by_tokens(
    messages: list[BaseMessage],
    max_tokens: int = HISTORY_BUDGET,
    token_counter=estimate_tokens,
) -> list[BaseMessage]:
    trimmed = trim_messages(
        messages,
        max_tokens=max_tokens,
        strategy="last",  # 保留最新的消息
        token_counter=token_counter,
        include_system=True,  # 保留开头的 system 消息
        allow_partial=False,  # 不把一条消息截成半条
        start_on="human",  # 保留部分从 human 开始，不拆散问答配对
    )

    # 防护：如果最新一条消息本身就超出预算，会被整条丢掉
    # 检查三点：1) 原 messages 非空  2) 裁剪结果非空  3) 最新消息仍然保留
    if messages and (not trimmed or trimmed[-1] is not messages[-1]):
        raise ValueError(
            f"最新消息本身已超出预算（{max_tokens} tokens），请缩短输入或先拆分长文本。"
        )
    return trimmed


# ---------- 对话入口：先摘要，再裁剪，最后流式回答 ----------
def chat(history: list[BaseMessage], user_input: str, llm: ChatOpenAI) -> str:
    # 先在副本中处理，调用失败或中断时不留下未完成的一轮。
    pending = history + [HumanMessage(content=user_input)]
    summarized = summarize_history(pending, llm)

    # 裁剪只用于本次请求；成功后写回的历史保留摘要结果。
    context = trim_by_tokens(summarized)
    estimated = estimate_tokens(context)
    full = None

    for chunk in llm.stream(context):
        print(chunk.text, end="", flush=True)
        full = chunk if full is None else full + chunk
    print()

    if full is None:
        raise RuntimeError("模型没有返回任何消息块，请重试。")

    # 分片合并成完整 AIMessage 后，只写入历史一次。
    response = message_chunk_to_message(full)
    history[:] = summarized + [response]

    # 流式接口不一定返回 usage，缺失时明确标注。
    usage = getattr(response, "usage_metadata", None) or {}
    actual = usage.get("input_tokens", "接口未返回")
    print(f"[token] 估算输入≈{estimated}，实际输入={actual}")
    return response.text


def main():
    history: list[BaseMessage] = [
        SystemMessage(content="你是我的助理，请用中文回答，并结合此前的对话。")
    ]
    print("开始连续流式对话，输入 exit、quit 或 退出 结束。")
    print(
        f"历史超过约 {SUMMARY_TRIGGER} tokens 时自动摘要；"
        f"本次请求按约 {HISTORY_BUDGET} tokens 裁剪。"
    )

    while True:
        try:
            user_input = input("你：").strip()
            if user_input.lower() in {"exit", "quit", "退出"}:
                print("对话已结束。")
                break
            if not user_input:
                continue

            print("AI：", end="", flush=True)
            chat(history, user_input, model)
        except (KeyboardInterrupt, EOFError):
            print("\n对话已结束。")
            break
        except Exception as exc:
            print(f"\n本轮失败：{exc}\n本轮未写入历史，可以重新输入。")

    return history


if __name__ == "__main__":
    # 退出后可在 Notebook 中查看 history；重新运行本单元会开始新对话。
    history = main()
