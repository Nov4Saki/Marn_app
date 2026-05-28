from langchain_core.tools import tool
from langchain_core.runnables.config import RunnableConfig
from sqlalchemy.orm import Session
import pandas as pd

from db.models import UserInteraction

_service = None

def set_recommendation_service(service):
    global _service
    _service = service

@tool
def get_personalized_recommendations(
    top_k: int = 8,
    history_depth: int = 50,
    config: RunnableConfig = None
) -> str:
    """Get personalized apartment recommendations based on the user's browsing
    history, saved favorites, and booked viewings.
    
    Use this when the user asks for personal suggestions, says "what do you 
    recommend for me?", "show me apartments I might like", or wants to see
    apartments similar to ones they've interacted with.
    
    Args:
        top_k: Number of recommendations (default 8, max 15).
        history_depth: How many recent interactions to consider (default 50).
                       Lower = fresher preferences, higher = more stable patterns.
    
    Returns:
        Markdown table of personalized recommendations with relevance scores.
    """
    if _service is None:
        return "⚠️ Recommendation service is not initialized."
        
    user_id = config.get("configurable", {}).get("user_id")
    db = config.get("configurable", {}).get("db")
    
    if not user_id or not db:
        return "⚠️ User context or database connection missing."
        
    interactions_db = db.query(UserInteraction).filter(
        UserInteraction.user_id == user_id
    ).order_by(UserInteraction.created_at.desc()).limit(history_depth).all()
    
    interactions = [
        {
            "unified_id": i.unified_id,
            "interaction_type": i.interaction_type
        } for i in reversed(interactions_db)
    ]
    
    if len(interactions) < 3:
        return (
            "Not enough interaction history to provide personalized behavior-based recommendations. "
            "Please use the `recommend_apartments` tool to search by specific criteria instead."
        )
        
    results = _service.recommend_for_user(interactions, top_k=top_k)
    
    if not results:
        return "❌ Could not generate personalized recommendations at this time."
        
    # Format results
    df_res = pd.DataFrame(results)
    
    display_cols = [
        "unified_id", "type", "price", "area", "bedrooms",
        "bathrooms", "city", "region", "furnished"
    ]
    
    df_disp = df_res[display_cols].copy()
    
    df_disp = df_disp.rename(
        columns={
            "unified_id": "ID",
            "type": "Type",
            "price": "Price (EGP)",
            "area": "Area (m²)",
            "bedrooms": "Beds",
            "bathrooms": "Baths",
            "city": "City",
            "region": "Region",
            "furnished": "Furnished",
        }
    )
    
    for col in ["Price (EGP)", "Area (m²)", "Beds", "Baths"]:
        df_disp[col] = df_disp[col].apply(
            lambda v: f"{v:,.0f}" if pd.notna(v) else "—"
        )
        
    md_table = df_disp.to_markdown(index=False)
    
    header = f"**Here are {len(results)} personalized recommendations based on your history:**\n\n"
    return header + md_table
