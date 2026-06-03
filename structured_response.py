from enum import Enum
from typing import List

from pydantic import BaseModel, Field


class UrgencyLevel(str, Enum):
    LOW = "low"
    MEDIUM = "medium"
    EMERGENCY = "emergency"


class AescuResponse(BaseModel):
    analysis: str = Field(
        description="Clinical empathetic analysis of symptoms."
    )
    urgency: UrgencyLevel
    next_steps: List[str] = Field(
        description="Actionable next steps for the patient."
    )
    citations: List[str] = Field(
        description="Sources used from medical journals."
    )


class EmergencyTriggeredException(Exception):
    """Raised when emergency keywords or EMERGENCY urgency is detected."""
    pass