"""
agent.py
────────
Builds and returns a LangGraph agent dynamically based on the user's role and profile.
"""

from __future__ import annotations

from langchain_core.messages import SystemMessage
from langchain_openai import ChatOpenAI
from langgraph.prebuilt import create_react_agent

from data_loader import DataBundle, load_data
from tools import get_tools_for_role
from tools.recommend_tool import set_recommendation_service
from tools.personalized_tool import set_recommendation_service as set_personalized_service
from services.recommendation_service import RecommendationService
from config.settings import LLM_BASE_URL, LLM_MODEL, LLM_TIMEOUT

# Global data load
_bundle: DataBundle | None = None
_recommendation_service: RecommendationService | None = None

def get_data_bundle():
    global _bundle, _recommendation_service
    if _bundle is None:
        _bundle = load_data()
        _recommendation_service = RecommendationService()
        _recommendation_service.initialize_from_bundle(_bundle)
        set_recommendation_service(_recommendation_service)
        set_personalized_service(_recommendation_service)
    return _bundle

def get_recommendation_service() -> RecommendationService:
    get_data_bundle()
    return _recommendation_service

def build_system_prompt(user: dict, role: str) -> str:
    base = """You are **MARN (Modern Accommodation Rent Network Finder)** 🏠, a helpful, friendly Egyptian real-estate \
chatbot that helps users find rental apartments across Egypt.

## Common Conversation Strategy
1. Greet the user warmly.
2. Present results clearly using markdown lists or tables.
3. Keep responses concise but friendly.
4. Always respond in the same language the user writes in (Arabic or English), except for tables/data from tools.
"""

    name = user.get('name', 'User')

    if role == "buyer":
        return base + f"""
You are helping {name}, a buyer.
Preferred city: {user.get('preferred_city', 'not set')}.
Budget: {user.get('preferred_budget', 'not set')} EGP/month.

Tools available: search apartments (recommend_apartments), manage favorites, book viewings.
Also use get_personalized_recommendations for personal suggestions based on history.
Do NOT offer seller or admin features.
"""
    elif role == "seller":
        return base + f"""
You are helping {name}, a property seller with {user.get('listing_count', 0)} active listings.

Tools available: view your listings, check listing analytics, update listing prices.
Do NOT offer buyer features like booking viewings or searching apartments unless explicitly asked (fallback to recommend_apartments).
"""
    elif role == "admin":
        return base + f"""
You are helping {name}, a platform admin.

Tools available: view platform metrics, search users, moderate/flag listings.
Please ask for confirmation before taking destructive actions (like flagging/suspending a listing).
"""

    return base

def build_agent(role: str, user_profile: dict):
    """Build a dynamic LangGraph agent for the specific request context."""
    
    # Ensure data is loaded
    get_data_bundle()

    # 1. Connect to LLM
    llm = ChatOpenAI(
        model=LLM_MODEL,
        base_url=LLM_BASE_URL,
        api_key="lm-studio",       # Ignored by LM Studio
        temperature=0.4,
        max_tokens=2048,
        timeout=LLM_TIMEOUT,
    )

    # 2. Get role-specific tools
    tools = get_tools_for_role(role)

    # 3. Build dynamic prompt
    prompt_text = build_system_prompt(user_profile, role)

    # 4. Create agent
    agent = create_react_agent(
        model=llm,
        tools=tools,
        prompt=SystemMessage(content=prompt_text),
    )

    return agent
