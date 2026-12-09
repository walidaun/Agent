from datetime import datetime
from sqlalchemy import Column, String, Integer, ForeignKey, DateTime
from app.db.session import Base


class UploadedFile(Base):
    __tablename__ = "uploaded_files"

    file_id = Column(String, primary_key=True)
    user_id = Column(Integer, ForeignKey("users.user_id"), nullable=True)
    original_filename = Column(String, nullable=True)
    path = Column(String, nullable=False)
    created_at = Column(DateTime, default=datetime.utcnow)
