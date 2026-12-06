import re
from datetime import datetime
from typing import Any, List, Optional
from pydantic import BaseModel, Field, field_validator

EMAIL_REGEX = re.compile(r"^[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}$")


class RegisterRequest(BaseModel):
    email: str = Field(..., min_length=5, max_length=255)
    full_name: str = Field(..., min_length=2, max_length=120)
    password: str = Field(..., min_length=8, max_length=128)

    @field_validator("email")
    @classmethod
    def validate_email(cls, v: str) -> str:
        cleaned = v.strip().lower()
        if not EMAIL_REGEX.match(cleaned):
            raise ValueError("Please enter a valid email address.")
        return cleaned

    @field_validator("full_name")
    @classmethod
    def validate_name(cls, v: str) -> str:
        cleaned = v.strip()
        if len(cleaned) < 2:
            raise ValueError("Full name must be at least 2 characters.")
        return cleaned


class LoginRequest(BaseModel):
    email: str = Field(..., min_length=3, max_length=255)
    password: str = Field(..., min_length=1, max_length=128)

    @field_validator("email")
    @classmethod
    def normalize_email(cls, v: str) -> str:
        return v.strip().lower()


class UserOut(BaseModel):
    id: int
    email: str
    full_name: str
    created_at: datetime

    model_config = {"from_attributes": True}


class AuthResponse(BaseModel):
    access_token: str
    token_type: str = "bearer"
    user: UserOut


class DocumentOut(BaseModel):
    id: int
    original_filename: str
    vehicle_model: str
    file_size: int
    page_count: int
    chunk_count: int
    status: str
    error_message: Optional[str] = None
    embedding_provider: str
    is_sample: int
    created_at: datetime
    updated_at: datetime

    model_config = {"from_attributes": True}


class DocumentUpdateRequest(BaseModel):
    vehicle_model: str = Field(..., min_length=2, max_length=80)


class SourceReference(BaseModel):
    document_id: int
    document_name: str
    vehicle_model: str
    page_number: int
    section_title: str
    chunk_type: str
    score: float
    excerpt: str


class ChatQueryRequest(BaseModel):
    message: str = Field(..., min_length=1, max_length=4000)
    conversation_id: Optional[int] = None
    model_filter: Optional[List[str]] = None


class MessageOut(BaseModel):
    id: int
    role: str
    content: str
    sources: List[SourceReference] = []
    model_used: Optional[str] = None
    created_at: datetime


class ConversationOut(BaseModel):
    id: int
    title: str
    created_at: datetime
    updated_at: datetime
    message_count: int = 0


class ConversationDetailOut(BaseModel):
    id: int
    title: str
    created_at: datetime
    updated_at: datetime
    messages: List[MessageOut] = []


class ChatQueryResponse(BaseModel):
    conversation_id: int
    conversation_title: str
    user_message: MessageOut
    assistant_message: MessageOut


class GeminiSettingsRequest(BaseModel):
    api_key: str = Field(..., min_length=10, max_length=300)
    chat_model: Optional[str] = None


class SettingsStatusOut(BaseModel):
    gemini_configured: bool
    gemini_source: str
    chat_model: str
    embed_model: str
    total_documents: int
    indexed_documents: int
    total_chunks: int
    available_models: List[str]
    extra: dict[str, Any] = {}
