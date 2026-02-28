import logging
from functools import lru_cache

from langdetect import LangDetectException, detect

from app.config import get_settings

logger = logging.getLogger(__name__)

SUPPORTED_LANGUAGES = {"en", "ja"}


class LanguageDetector:
    def detect(self, text: str) -> str:
        if not text or len(text.strip()) < 10:
            logger.warning(
                "Text too short for reliable language detection (%d chars). Defaulting to 'en'.",
                len(text),
            )
            return "en"

        try:
            detected = detect(text)
            if detected not in SUPPORTED_LANGUAGES:
                logger.warning(
                    "Detected language '%s' not in supported set %s. Defaulting to 'en'.",
                    detected,
                    SUPPORTED_LANGUAGES,
                )
                return "en"
            return detected
        except LangDetectException as exc:
            logger.warning("Language detection failed: %s. Defaulting to 'en'.", exc)
            return "en"


class MockTranslator:
    """Offline stub used in CI and when the Google API is unavailable."""

    def translate(self, text: str, target_language: str, source_language: str | None = None) -> str:
        logger.debug("MockTranslator: no real translation performed.")
        return f"[MOCK:{target_language.upper()}] {text}"


class GoogleTranslator:
    def __init__(self) -> None:
        try:
            from googletrans import Translator  # type: ignore[import]

            self._translator = Translator()
        except ImportError as exc:
            raise ImportError(
                "googletrans is required for the 'google' translation backend. "
                "Install it with: pip install googletrans==4.0.0-rc1"
            ) from exc

    def translate(self, text: str, target_language: str, source_language: str | None = None) -> str:
        try:
            result = self._translator.translate(
                text,
                dest=target_language,
                src=source_language or "auto",
            )
            return result.text
        except Exception as exc:
            logger.error("Google Translate call failed: %s. Returning original text.", exc)
            return text


@lru_cache(maxsize=1)
def get_language_detector() -> LanguageDetector:
    """Return the singleton LanguageDetector."""
    return LanguageDetector()


def get_translator() -> MockTranslator | GoogleTranslator:
    settings = get_settings()
    backend = settings.translation_backend.lower()

    if backend == "google":
        logger.info("Using GoogleTranslator backend.")
        return GoogleTranslator()

    if backend != "mock":
        logger.warning("Unknown TRANSLATION_BACKEND='%s'. Falling back to 'mock'.", backend)

    logger.info("Using MockTranslator backend.")
    return MockTranslator()
