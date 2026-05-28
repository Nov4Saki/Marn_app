from langchain_core.tools import tool
from langchain_core.runnables.config import RunnableConfig

from db.models import User

@tool
def update_my_preferences(city: str, budget: int, config: RunnableConfig) -> str:
    """Update user preferences for city and budget."""
    user_id = config.get("configurable", {}).get("user_id")
    db = config.get("configurable", {}).get("db")
    
    user = db.query(User).filter(User.id == user_id).first()
    if not user:
        return "Error: User not found."
        
    user.preferred_city = city
    try:
        user.preferred_budget = int(budget)
    except ValueError:
        return "Error: Budget must be a number."
        
    db.commit()
    return f"Successfully updated preferences: City='{city}', Budget={budget} EGP."
