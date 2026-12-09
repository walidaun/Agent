from datetime import datetime
from sqlalchemy import Column, String, Integer, ForeignKey, DateTime
from app.db.session import Base


class GeneratedPlot(Base):
    __tablename__ = "generated_plots"

    plot_id = Column(String, primary_key=True)
    conversation_id = Column(Integer, ForeignKey("conversations.conversation_id"), nullable=True)
    user_id = Column(Integer, ForeignKey("users.user_id"), nullable=True)
    created_at = Column(DateTime, default=datetime.utcnow)
