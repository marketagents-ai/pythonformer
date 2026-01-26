"""Base entity classes for Pythonformer models.

This module provides the foundation for all Pythonformer entities:
- Entity: Pydantic base class with UUID, timestamps, and serialization
- DBEntity: SQLModel base class for database-backed entities (optional)

The design follows the pattern established in minference.lite.models.Entity
but is tailored for Pythonformer's specific needs.
"""
from __future__ import annotations

from datetime import datetime
from typing import Any, ClassVar, Dict, Optional, Type, TypeVar, TYPE_CHECKING
from uuid import UUID, uuid4

from pydantic import BaseModel, Field, ConfigDict

# SQLModel is optional - only needed for database operations
try:
    from sqlmodel import SQLModel, Field as SQLField
    SQLMODEL_AVAILABLE = True
except ImportError:
    class SQLModel(BaseModel):
        """Fallback for SQLModel."""
        def __init_subclass__(cls, **kwargs):
            # Consume 'table' keyword if present
            kwargs.pop('table', None)
            super().__init_subclass__(**kwargs)
            
    SQLField = Field  # type: ignore
    SQLMODEL_AVAILABLE = False

# Type variable for Entity subclasses
T = TypeVar("T", bound="Entity")
TDB = TypeVar("TDB", bound="DBEntity")


class Entity(BaseModel):
    """Base class for all Pythonformer entities.
    
    Provides:
    - Automatic UUID generation
    - Created timestamp
    - JSON serialization with proper type encoding
    """
    
    model_config = ConfigDict(
        arbitrary_types_allowed=True,
        validate_assignment=True,
        json_encoders={
            UUID: str,
            datetime: lambda v: v.isoformat(),
        },
    )
    
    id: UUID = Field(
        default_factory=uuid4,
        description="Unique identifier for this entity instance"
    )
    
    created_at: datetime = Field(
        default_factory=datetime.utcnow,
        description="Timestamp when this entity was created"
    )

    def to_dict(self) -> Dict[str, Any]:
        """Convert entity to dictionary with JSON-safe values."""
        return self.model_dump(mode="json")


class DBEntity(SQLModel):
    """Base SQLModel class for database-backed entities.
    
    Provides:
    - Primary key UUID field
    - Created/updated timestamps with auto-update
    - Table mapping for SQLAlchemy
    """
    
    model_config = ConfigDict(
        arbitrary_types_allowed=True,
    )
    
    id: Optional[UUID] = SQLField(
        default_factory=uuid4,
        primary_key=True if SQLMODEL_AVAILABLE else False,
        description="Primary key UUID"
    )
    
    created_at: datetime = SQLField(
        default_factory=datetime.utcnow,
        description="Timestamp when record was created"
    )
    
    updated_at: Optional[datetime] = SQLField(
        default=None,
        description="Timestamp when record was last updated"
    )


__all__ = ["Entity", "DBEntity", "SQLMODEL_AVAILABLE"]
