"""Database setup and models for MySQL integration."""

from __future__ import annotations

from datetime import datetime
from sqlalchemy import create_engine, Column, Integer, String, Float, DateTime, Boolean
from sqlalchemy.ext.declarative import declarative_base
from sqlalchemy.orm import sessionmaker
import os
from dotenv import load_dotenv

load_dotenv()

# Database Configuration
DB_USER = os.getenv('DB_USER', 'root')
DB_PASSWORD = os.getenv('DB_PASSWORD', 'password')
DB_HOST = os.getenv('DB_HOST', 'localhost')
DB_PORT = os.getenv('DB_PORT', '3306')
DB_NAME = os.getenv('DB_NAME', 'lab_monitoring')

# Connection string
DATABASE_URL = f"mysql+pymysql://{DB_USER}:{DB_PASSWORD}@{DB_HOST}:{DB_PORT}/{DB_NAME}"

# Create engine and session
engine = create_engine(DATABASE_URL, echo=False)
SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)

# Base for models
Base = declarative_base()


class Equipment(Base):
    """Equipment/Asset model."""
    __tablename__ = "equipment"
    
    id = Column(Integer, primary_key=True, index=True)
    asset_id = Column(String(50), unique=True, index=True)
    name = Column(String(255))
    description = Column(String(500))
    location = Column(String(255))
    status = Column(String(20), default="active")  # active, inactive, maintenance
    created_at = Column(DateTime, default=datetime.utcnow)
    updated_at = Column(DateTime, default=datetime.utcnow, onupdate=datetime.utcnow)


class SensorReading(Base):
    """Sensor/Metric readings from equipment."""
    __tablename__ = "sensor_readings"
    
    id = Column(Integer, primary_key=True, index=True)
    asset_id = Column(String(50), index=True)
    timestamp = Column(DateTime, index=True)
    metric_1 = Column(Float)  # Equipment Health
    metric_2 = Column(Float)  # Resource Utilization
    metric_3 = Column(Float)  # System Stability
    created_at = Column(DateTime, default=datetime.utcnow)


class Prediction(Base):
    """ML model predictions."""
    __tablename__ = "predictions"
    
    id = Column(Integer, primary_key=True, index=True)
    asset_id = Column(String(50), index=True)
    timestamp = Column(DateTime, index=True)
    sensor_reading_id = Column(Integer)
    model_type = Column(String(50))  # xgboost, bilstm, etc
    failure_risk = Column(Float)  # 0-1 probability
    will_fail_24h = Column(Boolean)  # True if risk > threshold
    confidence = Column(Float)  # Model confidence
    created_at = Column(DateTime, default=datetime.utcnow)


class MaintenanceRecord(Base):
    """Maintenance history."""
    __tablename__ = "maintenance_records"
    
    id = Column(Integer, primary_key=True, index=True)
    asset_id = Column(String(50), index=True)
    maintenance_date = Column(DateTime, index=True)
    maintenance_type = Column(String(100))  # preventive, corrective, emergency
    description = Column(String(1000))
    status = Column(String(50))  # scheduled, in_progress, completed
    created_at = Column(DateTime, default=datetime.utcnow)
    updated_at = Column(DateTime, default=datetime.utcnow, onupdate=datetime.utcnow)


def create_tables():
    """Create all tables in the database."""
    Base.metadata.create_all(bind=engine)
    print("✓ Database tables created successfully")


def get_db():
    """Get database session."""
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()


if __name__ == '__main__':
    # Test connection and create tables
    try:
        create_tables()
        print("✓ Connected to MySQL database successfully")
    except Exception as e:
        print(f"✗ Error connecting to database: {e}")
        print("\nMake sure MySQL is running and configured in .env file:")
        print("  DB_USER=root")
        print("  DB_PASSWORD=your_password")
        print("  DB_HOST=localhost")
        print("  DB_PORT=3306")
        print("  DB_NAME=lab_monitoring")
