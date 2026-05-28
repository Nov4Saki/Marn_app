from fastapi import APIRouter, Depends, HTTPException, status
from pydantic import BaseModel
from sqlalchemy.orm import Session
from typing import Optional, List, Dict, Any
import uuid

from db.engine import get_db
from db.models import User, ChatSession, ChatMessage
from services.chat_service import get_or_create_session, load_history, save_exchange
from services.user_service import get_user_profile
from agent import build_agent

router = APIRouter()

class ChatRequest(BaseModel):
    userId: str
    session_id: Optional[str] = None
    message: str

class ChatResponse(BaseModel):
    session_id: str
    reply: str
    metadata: Dict[str, Any]

class SessionPreview(BaseModel):
    session_id: str
    created_at: str
    last_message_at: str

class ListSessionsRequest(BaseModel):
    userId: str

class GetMessagesRequest(BaseModel):
    userId: str
    session_id: str

def _get_user_or_404(db: Session, user_id_str: str) -> User:
    """Look up a user by UUID string, raise 404 if not found."""
    try:
        user_uuid = uuid.UUID(user_id_str)
    except ValueError:
        raise HTTPException(status_code=400, detail="Invalid userId format (must be UUID)")
    user = db.query(User).filter(User.id == user_uuid).first()
    if not user:
        raise HTTPException(status_code=404, detail="User not found")
    return user

@router.post("/chat", response_model=ChatResponse)
async def chat_endpoint(
    request: ChatRequest,
    db: Session = Depends(get_db)
):
    current_user = _get_user_or_404(db, request.userId)

    # 1. Get or create session
    session = get_or_create_session(db, current_user.id, request.session_id)
    
    # 2. Load history
    history = load_history(db, session.id)
    
    # 3. Load user profile
    user_profile = get_user_profile(db, current_user.id)
    
    # 4. Build Agent
    agent = build_agent(current_user.role, user_profile)
    
    # 5. Invoke Agent
    config = {
        "configurable": {
            "user_id": current_user.id,
            "role": current_user.role,
            "db": db
        }
    }
    
    # Note: Using agent.invoke instead of stream for simplicity in API response
    # It assumes the input is structured as the agent expects
    try:
        response = agent.invoke(
            {"messages": history + [("user", request.message)]},
            config=config
        )
        ai_reply = response["messages"][-1].content
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Agent error: {str(e)}")
        
    # 6. Save exchange
    save_exchange(db, session.id, request.message, ai_reply)
    
    # 7. Format metadata (dummy for now, could extract from tool calls if needed)
    metadata = {
        "user_role": current_user.role,
        "tools_used": [] # Can be populated if agent exposes it
    }
    
    return ChatResponse(
        session_id=str(session.id),
        reply=ai_reply,
        metadata=metadata
    )

@router.post("/sessions", response_model=Dict[str, List[SessionPreview]])
async def list_sessions(
    req: ListSessionsRequest,
    db: Session = Depends(get_db)
):
    current_user = _get_user_or_404(db, req.userId)

    sessions = db.query(ChatSession).filter(
        ChatSession.user_id == current_user.id
    ).order_by(ChatSession.last_message_at.desc()).all()
    
    return {
        "sessions": [
            SessionPreview(
                session_id=str(s.id),
                created_at=s.created_at.isoformat(),
                last_message_at=s.last_message_at.isoformat()
            ) for s in sessions
        ]
    }

@router.post("/sessions/messages")
async def get_messages(
    req: GetMessagesRequest,
    db: Session = Depends(get_db)
):
    current_user = _get_user_or_404(db, req.userId)

    try:
        session_uuid = uuid.UUID(req.session_id)
    except ValueError:
        raise HTTPException(status_code=400, detail="Invalid session ID format")
        
    # Check session ownership
    session = db.query(ChatSession).filter(
        ChatSession.id == session_uuid,
        ChatSession.user_id == current_user.id
    ).first()
    
    if not session:
        raise HTTPException(status_code=404, detail="Session not found")
        
    messages = db.query(ChatMessage).filter(
        ChatMessage.session_id == session_uuid
    ).order_by(ChatMessage.created_at.asc()).all()
    
    return {
        "messages": [
            {
                "role": m.role,
                "content": m.content,
                "created_at": m.created_at.isoformat()
            } for m in messages
        ]
    }
