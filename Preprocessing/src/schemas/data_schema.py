from pydantic import BaseModel, Field, field_validator
from typing import Optional
from datetime import datetime

class BuildingDataSchemaV1(BaseModel):
    # 1. Timestamp is strictly required
    datetime: datetime
    
    # 2. Strict Constraints are just a passive reporter
    # The '...' means the field cannot be missing or NaN.
    # ge = Greater than or Equal to. le = Less than or Equal to.
    zone_temp: Optional[float] = Field(None, ge=10.0, le=40.0)
    outside_air_temp: Optional[float] = Field(None, ge=-40.0, le=60.0)
    supply_air_temp: Optional[float] = Field(None, ge=-10.0, le=50.0)
    mixed_air_temp: Optional[float] = Field(None, ge=-10.0, le=50.0)
    
    # Other
    outside_humidity: Optional[float] = Field(None, ge=0.0, le=100.0)
    outdoor_enthalpy: Optional[float] = Field(default=None, description="SI Units")
    is_cooling: bool = Field(description="Actively Cooling?")


    @field_validator('datetime')
    @classmethod
    def must_be_on_the_hour(cls, v: datetime) -> datetime:
        """Enforces the 1-hour grid for V2."""
        if v.minute != 0 or v.second != 0 or v.microsecond != 0:
            raise ValueError(f"V2 Timestamp {v} is not at the start of the hour!")
        return v

# A New Version (e.g., added specific equipment or tighter tolerances)
class BuildingDataSchemaV2(BaseModel):
    # 1. Timestamp is strictly required
    datetime: datetime
    
    # 2. Strict Constraints are just a passive reporter
    # The '...' means the field cannot be missing or NaN.
    # ge = Greater than or Equal to. le = Less than or Equal to.
    zone_temp: Optional[float] = Field(None, ge=10.0, le=40.0)
    outside_air_temp: Optional[float] = Field(None, ge=-40.0, le=60.0)
    supply_air_temp: Optional[float] = Field(None, ge=-10.0, le=50.0)
    mixed_air_temp: Optional[float] = Field(None, ge=-10.0, le=50.0)
    
    # 3. Other
    outside_humidity: Optional[float] = Field(None, ge=0.0, le=100.0)
    outdoor_enthalpy: Optional[float] = Field(default=None, description="SI Units")
    is_cooling: bool = Field(description="Actively Cooling?")

    # 4. Strictly enforce the new binary flags
    stage_1_active: bool
    stage_2_active: bool

    @field_validator('datetime')
    @classmethod
    def must_be_on_the_hour(cls, v: datetime) -> datetime:
        """Enforces the 1-hour grid for V2."""
        if v.minute != 0 or v.second != 0 or v.microsecond != 0:
            raise ValueError(f"V2 Timestamp {v} is not at the start of the hour!")
        return v

# The "Registry" (The Library)
SCHEMA_REGISTRY = {
    "v1": BuildingDataSchemaV1,
    "v2": BuildingDataSchemaV2
}

