from langchain_huggingface import HuggingFaceEmbeddings

from app.config import Settings


def get_embeddings(settings: Settings) -> HuggingFaceEmbeddings:
    """The embedding model used everywhere in DocuMind (text → vector)."""
    model_kwargs = {}
    if settings.hf_token is not None:
        token = settings.hf_token.get_secret_value().strip()
        if token:
            model_kwargs["token"] = token
    return HuggingFaceEmbeddings(
        model_name=settings.embedding_model,
        model_kwargs=model_kwargs,
    )
