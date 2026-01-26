"""Base abstractions for reward functions using Pydantic models.

Defines the interface for trajectory evaluation.
"""
from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any, Dict, List, Optional, TYPE_CHECKING

from pydantic import BaseModel, ConfigDict

if TYPE_CHECKING:
    from pythonformer.core.models.trajectory import TrajectoryMetrics


class RewardFunction(BaseModel, ABC):
    """Abstract base class for reward functions.
    
    Allows for configurable reward logic that can be serialized and 
    passed between services.
    """
    model_config = ConfigDict(arbitrary_types_allowed=True)

    @abstractmethod
    def compute(self, metrics: "TrajectoryMetrics") -> Dict[str, Any]:
        """
        Compute reward based on trajectory metrics.
        
        Args:
            metrics: Trajectory metrics (from core.models)
            
        Returns:
            Dict with:
                - total_reward: float
                - final_step_reward: float
                - metadata: dict
        """
        ...
    
    @property
    def name(self) -> str:
        """Name of the reward function."""
        return self.__class__.__name__
