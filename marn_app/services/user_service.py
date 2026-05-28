from sqlalchemy.orm import Session
import uuid

from db.models import User, Listing

def get_user_profile(db: Session, user_id: uuid.UUID) -> dict:
    """Get the user profile, preferences, and extra computed context."""
    user = db.query(User).filter(User.id == user_id).first()
    if not user:
        return {}
        
    profile = {
        "id": str(user.id),
        "name": user.name,
        "email": user.email,
        "role": user.role,
        "preferred_city": user.preferred_city,
        "preferred_budget": user.preferred_budget,
        "language": user.language
    }
    
    if user.role == "seller":
        listing_count = db.query(Listing).filter(Listing.owner_id == user.id).count()
        profile["listing_count"] = listing_count
        
    return profile
