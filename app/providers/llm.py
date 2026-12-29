from langchain_groq import ChatGroq

from app.config import Settings


def get_llm(settings: Settings) -> ChatGroq:
    """The chat model used everywhere in DocuMind."""
    return ChatGroq(
        model=settings.llm_model,
        temperature=settings.temperature,
        api_key=settings.groq_api_key,
        max_retries=2,  # retry short network hiccups automatically
    )
