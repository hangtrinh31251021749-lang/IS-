"""SQLite database connection. Synthetic demo records only."""
import os
from sqlalchemy import create_engine, event
from sqlalchemy.orm import DeclarativeBase, sessionmaker

if os.environ.get('MCI_DEPLOYMENT_MODE') in ('cloud','isolated'):
    from deploy_config import configuration
    configuration()

DATABASE_URL = os.environ.get("MCI_DB_URL")
if not DATABASE_URL:
    raise RuntimeError("MCI_DB_URL is required; no default local database")
if not DATABASE_URL.startswith("sqlite:"):
    raise RuntimeError("Stage 05 starter supports SQLite only")
if os.environ.get('MCI_DEPLOYMENT_MODE') in ('cloud','isolated'):
    import sqlite3
    target = configuration()
    engine = create_engine(DATABASE_URL, creator=lambda: sqlite3.connect(target.as_uri()+'?mode=rw',uri=True,check_same_thread=False,timeout=15))
else:
    engine = create_engine(DATABASE_URL, connect_args={"check_same_thread": False})

@event.listens_for(engine, "connect")
def sqlite_foreign_keys(dbapi_connection, _):
    cursor = dbapi_connection.cursor()
    cursor.execute("PRAGMA foreign_keys=ON")
    cursor.close()

SessionLocal = sessionmaker(bind=engine, autoflush=False, expire_on_commit=False)

class Base(DeclarativeBase):
    pass

def get_db():
    with SessionLocal() as session:
        yield session
