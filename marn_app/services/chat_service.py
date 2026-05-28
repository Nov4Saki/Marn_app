from sqlalchemy.orm import Session
from langchain_core.messages import HumanMessage, AIMessage, SystemMessage
import uuid
from datetime import datetime

from db.models import ChatSession, ChatMessage

def get_or_create_session(db: Session, user_id: uuid.UUID, session_id: str = None) -> ChatSession:
    """Retrieve an existing session or create a new one."""
    if session_id:
        try:
            session_uuid = uuid.UUID(session_id)
            chat_session = db.query(ChatSession).filter(
                ChatSession.id == session_uuid, 
                ChatSession.user_id == user_id
            ).first()
            if chat_session:
                return chat_session
        except ValueError:
            pass # invalid UUID format
            
    # Create new session
    new_session = ChatSession(user_id=user_id)
    db.add(new_session)
    db.commit()
    db.refresh(new_session)
    return new_session

def load_history(db: Session, session_id: uuid.UUID, limit: int = 40) -> list:
    """Load chat history for a session and format as LangChain messages."""
    messages = db.query(ChatMessage).filter(
        ChatMessage.session_id == session_id
    ).order_by(ChatMessage.created_at.desc()).limit(limit).all()
    
    # Reverse to get chronological order
    messages.reverse()
    
    history = []
    for msg in messages:
        if msg.role == 'human':
            history.append(HumanMessage(content=msg.content))
        elif msg.role == 'ai':
            history.append(AIMessage(content=msg.content))
        elif msg.role == 'system':
            history.append(SystemMessage(content=msg.content))
            
    return history

def save_exchange(db: Session, session_id: uuid.UUID, human_msg: str, ai_msg: str):
    """Save a human and AI message exchange to the database."""
    human_db_msg = ChatMessage(
        session_id=session_id,
        role='human',
        content=human_msg
    )
    ai_db_msg = ChatMessage(
        session_id=session_id,
        role='ai',
        content=ai_msg
    )
    
    # Update session last_message_at
    chat_session = db.query(ChatSession).filter(ChatSession.id == session_id).first()
    if chat_session:
        chat_session.last_message_at = datetime.utcnow()
        
    db.add(human_db_msg)
    db.add(ai_db_msg)
    db.commit()
