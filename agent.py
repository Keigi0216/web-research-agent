from bs4 import BeautifulSoup
import requests
from langgraph.checkpoint.memory import InMemorySaver
from typing import Literal
from langchain_core.messages import ToolMessage
from langchain_core.messages import SystemMessage
from langchain_core.messages import HumanMessage
from IPython.display import Image, display
from langgraph.graph import StateGraph, START, END
import operator
from typing_extensions import TypedDict, Annotated
from langchain_core.messages import AnyMessage
from langchain_core.tools import tool
from langchain.chat_models import init_chat_model
from dotenv import load_dotenv
load_dotenv()


model = init_chat_model("llama-3.3-70b-versatile", model_provider="groq")

# Define tools

# ② ツール：URLからテキストを取得する


@tool
def fetch_url(url: str) -> str:
    """
    指定されたURLのWebページを取得して、テキスト内容を返す。
    URLの内容を読みたいときに使う。

    Args:
        url: 取得したいWebページのURL
    """
    try:
        response = requests.get(url, timeout=10)
        soup = BeautifulSoup(response.text, "html.parser")

        # 不要なタグを除去
        for tag in soup(["script", "style", "nav", "footer"]):
            tag.decompose()

        # テキストだけ抽出して整形
        text = soup.get_text(separator="\n")
        lines = [line.strip() for line in text.splitlines() if line.strip()]
        return "\n".join(lines[:200])  # 長すぎる場合は先頭200行まで

    except Exception as e:
        return f"エラーが発生しました: {str(e)}"


# Augment the LLM with tools
tools = [fetch_url]
tools_by_name = {tool.name: tool for tool in tools}
model_with_tools = model.bind_tools(tools)


class MessagesState(TypedDict):
    messages: Annotated[list[AnyMessage], operator.add]


def llm_call(state: dict):
    return {
        "messages": [
            model_with_tools.invoke(
                [
                    SystemMessage(
                        content="""あなたはWebリサーチの専門家です。
                    ユーザーからURLを受け取ったら、fetch_urlツールでページを取得し、
                    以下の形式で日本語で要約してください：
                    
                    ## 概要
                    （2〜3文で内容を説明）
                    
                    ## ポイント
                    （箇条書きで3〜5個）
                    
                    必ず日本語で答えてください。"""
                    )
                ]
                + state["messages"]
            )
        ],
        "llm_calls": state.get('llm_calls', 0) + 1
    }


def tool_node(state: dict):
    """Performs the tool call"""

    result = []
    for tool_call in state["messages"][-1].tool_calls:
        tool = tools_by_name[tool_call["name"]]
        observation = tool.invoke(tool_call["args"])
        result.append(ToolMessage(content=str(observation),
                      tool_call_id=tool_call["id"]))
    return {"messages": result}


def should_continue(state: MessagesState) -> Literal["tool_node", END]:
    """Decide if we should continue the loop or stop based upon whether the LLM made a tool call"""

    messages = state["messages"]
    last_message = messages[-1]

    # If the LLM makes a tool call, then perform an action
    if last_message.tool_calls:
        return "tool_node"

    # Otherwise, we stop (reply to the user)
    return END


# Build workflow
agent_builder = StateGraph(MessagesState)

# Add nodes
agent_builder.add_node("llm_call", llm_call)
agent_builder.add_node("tool_node", tool_node)

# Add edges to connect nodes
agent_builder.add_edge(START, "llm_call")
agent_builder.add_conditional_edges(
    "llm_call",
    should_continue,
    ["tool_node", END]
)
agent_builder.add_edge("tool_node", "llm_call")

# Compile the agent
checkpointer = InMemorySaver()
agent = agent_builder.compile(checkpointer=checkpointer)


# Show the agent
display(Image(agent.get_graph(xray=True).draw_mermaid_png()))

# Invokea
config = {"configurable": {"thread_id": "1"}}  # ← 追加
url = input("要約したいURLを入力してください:")

for chunk in agent.stream(
    {"messages": [HumanMessage(content=f"このURLを要約してください:{url}")]},
    config,
    stream_mode="messages",
    version="v2",
):
    if chunk["type"] == "messages":
        message_chunk, metadata = chunk["data"]
        if message_chunk.content:
            print(message_chunk.content, end="", flush=True)
print("\n")
