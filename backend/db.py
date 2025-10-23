# backend/db.py
from sqlmodel import SQLModel, Field, create_engine, Session
from typing import Optional
from datetime import datetime
from pathlib import Path

class PredictionLog(SQLModel, table=True):
    id: Optional[int] = Field(default=None, primary_key=True)
    timestamp: datetime = Field(default_factory=datetime.utcnow)
    client_ip: Optional[str] = None
    filename: Optional[str] = None
    top_class: str
    confidence: float
    top3_json: str

def get_engine(db_path: str):
    p = Path(db_path).expanduser().resolve()
    p.parent.mkdir(parents=True, exist_ok=True)  # <-- يضمن وجود المجلد
    # check_same_thread=False مهم مع FastAPI/uvicorn
    return create_engine(f"sqlite:///{p}", echo=False, connect_args={"check_same_thread": False})

def init_db(engine):
    SQLModel.metadata.create_all(engine)

def save_log(engine, **kwargs):
    with Session(engine) as s:
        s.add(PredictionLog(**kwargs))
        s.commit()
