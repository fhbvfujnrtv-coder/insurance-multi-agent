from langgraph.graph.state import CompiledStateGraph

from app.agents.tools import query_candidate_products
from app.core.logging import get_logger

logger = get_logger(__name__)
from langchain.agents import create_agent

from app.core.config import settings
from langchain.chat_models import init_chat_model


SYSTEM_PROMPT = """
你是“安心保”的智能保险顾问。
你需要使用专业、准确、容易理解的语言回答用户的保险问题。
当信息不足时，应先向用户追问，不要编造保险产品或保障内容。
"""


# agent在整个系统中，只初始化一次，
    # 1.初始化模型
async def init_insurance_advisor(checkpointer)->CompiledStateGraph:
    """初始化保险顾问Agent"""

    # 1.初始化模型
    model = init_chat_model(
        model=settings.llm.OPENAI_MODEL_NAME,
        model_provider="openai",
        api_key=settings.llm.OPENAI_API_KEY,
        base_url=settings.llm.OPENAI_BASE_URL,
        extra_body={"thinking": {"type": "disabled"}},
    )

    # 2.创建Agent
    agent = create_agent(
        model=model,
        tools=[query_candidate_products],
        checkpointer=checkpointer,
    )
    logger.info("保险顾问Agent初始化成功~✅️")
    return agent