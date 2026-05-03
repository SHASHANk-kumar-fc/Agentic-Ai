from typing import Literal

from pydantic import BaseModel, field_validator


class Query(BaseModel):
    issue: str
    subject: str = ""
    company: str

    @field_validator("company")
    @classmethod
    def normalize_company(cls, value: str) -> str:
        return value.strip().lower()

    @field_validator("issue")
    @classmethod
    def validate_issue(cls, value: str) -> str:
        normalized = value.strip()
        if not normalized:
            raise ValueError("issue cannot be empty")
        return normalized


class AgentResponse(BaseModel):
    status: Literal["Replied", "Escalated"]
    product_area: str
    response: str
    justification: str
    request_type: Literal[
        "product_issue",
        "feature_request",
        "bug",
        "invalid",
        "social",
    ]

    @field_validator("product_area")
    @classmethod
    def normalize_product_area(cls, value: str) -> str:
        return value.strip().lower()
