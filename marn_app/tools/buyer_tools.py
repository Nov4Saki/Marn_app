from langchain_core.tools import tool
from langchain_core.runnables.config import RunnableConfig
from sqlalchemy import select
from datetime import date
import uuid

from db.models import Favorite, Listing, Booking, UserInteraction

@tool
def get_my_favorites(config: RunnableConfig) -> str:
    """Get the current user's saved favorite apartments."""
    user_id = config.get("configurable", {}).get("user_id")
    db = config.get("configurable", {}).get("db")
    
    if not user_id or not db:
        return "Error: Missing user context or database connection."
        
    favorites = db.execute(
        select(Favorite).where(Favorite.user_id == user_id)
    ).scalars().all()
    
    if not favorites:
        return "You have no favorite apartments saved."
        
    result = "Your Favorite Apartments:\n"
    for fav in favorites:
        listing = db.query(Listing).filter(Listing.id == fav.listing_id).first()
        if listing:
            result += f"- [{listing.id}] {listing.title} ({listing.price} EGP)\n"
    return result

@tool
def add_to_favorites(listing_id: str, config: RunnableConfig) -> str:
    """Add an apartment listing to the user's favorites."""
    user_id = config.get("configurable", {}).get("user_id")
    db = config.get("configurable", {}).get("db")
    
    try:
        listing_uuid = uuid.UUID(listing_id)
    except ValueError:
        return "Error: Invalid listing ID format."
        
    # Check if already favorited
    existing = db.query(Favorite).filter(
        Favorite.user_id == user_id,
        Favorite.listing_id == listing_uuid
    ).first()
    
    if existing:
        return "This listing is already in your favorites."
        
    # Check if listing exists
    listing = db.query(Listing).filter(Listing.id == listing_uuid).first()
    if not listing:
        return "Error: Listing not found."
        
    new_fav = Favorite(user_id=user_id, listing_id=listing_uuid)
    db.add(new_fav)
    
    # Auto-record 'save' interaction
    db.add(UserInteraction(
        user_id=user_id, unified_id=str(listing_uuid),
        listing_id=listing_uuid, interaction_type="save"
    ))
    
    db.commit()
    return f"Successfully added '{listing.title}' to your favorites."

@tool
def remove_from_favorites(listing_id: str, config: RunnableConfig) -> str:
    """Remove an apartment listing from the user's favorites."""
    user_id = config.get("configurable", {}).get("user_id")
    db = config.get("configurable", {}).get("db")
    
    try:
        listing_uuid = uuid.UUID(listing_id)
    except ValueError:
        return "Error: Invalid listing ID format."
        
    fav = db.query(Favorite).filter(
        Favorite.user_id == user_id,
        Favorite.listing_id == listing_uuid
    ).first()
    
    if not fav:
        return "This listing is not in your favorites."
        
    db.delete(fav)
    db.commit()
    return "Successfully removed from favorites."

@tool
def book_viewing(listing_id: str, preferred_date: str, config: RunnableConfig) -> str:
    """Book a viewing for an apartment on a preferred date (YYYY-MM-DD)."""
    user_id = config.get("configurable", {}).get("user_id")
    db = config.get("configurable", {}).get("db")
    
    try:
        listing_uuid = uuid.UUID(listing_id)
        parsed_date = date.fromisoformat(preferred_date)
    except ValueError:
        return "Error: Invalid listing ID format or date format (use YYYY-MM-DD)."
        
    # Check if listing exists
    listing = db.query(Listing).filter(Listing.id == listing_uuid).first()
    if not listing:
        return "Error: Listing not found."
        
    new_booking = Booking(
        buyer_id=user_id,
        listing_id=listing_uuid,
        preferred_date=parsed_date
    )
    db.add(new_booking)
    
    # Auto-record 'contact' interaction
    db.add(UserInteraction(
        user_id=user_id, unified_id=str(listing_uuid),
        listing_id=listing_uuid, interaction_type="contact"
    ))
    
    db.commit()
    return f"Viewing booked for '{listing.title}' on {preferred_date}. Status: Pending."

@tool
def get_my_bookings(config: RunnableConfig) -> str:
    """Get the current user's booked viewings."""
    user_id = config.get("configurable", {}).get("user_id")
    db = config.get("configurable", {}).get("db")
    
    bookings = db.execute(
        select(Booking).where(Booking.buyer_id == user_id)
    ).scalars().all()
    
    if not bookings:
        return "You have no booked viewings."
        
    result = "Your Bookings:\n"
    for b in bookings:
        listing = db.query(Listing).filter(Listing.id == b.listing_id).first()
        if listing:
            result += f"- {b.preferred_date} | {listing.title} | Status: {b.status}\n"
    return result
