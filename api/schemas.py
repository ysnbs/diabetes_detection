from uuid import UUID

from pydantic import BaseModel, Field


class Patient(BaseModel):
    Pregnancies: int = Field(ge=0, le=20, examples=[2])
    Glucose: float = Field(ge=0, le=300, examples=[138])
    BloodPressure: float = Field(ge=0, le=200, examples=[62])
    SkinThickness: float = Field(ge=0, le=100, examples=[35])
    Insulin: float = Field(ge=0, le=900, examples=[0])
    BMI: float = Field(ge=0, le=80, examples=[33.6])
    DiabetesPedigreeFunction: float = Field(ge=0, le=3, examples=[0.127])
    Age: int = Field(ge=1, le=120, examples=[47])


class Prediction(BaseModel):
    request_id: str
    prediction: int
    probability: float


class Feedback(BaseModel):
    request_id: UUID
    true_label: int = Field(ge=0, le=1)


class FeedbackAck(BaseModel):
    status: str


class Health(BaseModel):
    status: str
    features: list[str]
