"""
tests/test_language.py
───────────────────────
Pure unit tests for app/services/language.py.

Tests import service classes directly — no HTTP, no FAISS, no model loading.
Runs in milliseconds; safe to run in CI with no network access.

Success criteria validated:
  [SC-1]  LanguageDetector correctly identifies English text.
  [SC-2]  LanguageDetector correctly identifies Japanese text.
  [SC-3]  Very short text (< 10 chars) defaults to "en" — avoids false positives.
  [SC-4]  Empty text defaults to "en" without raising exceptions.
  [SC-5]  Unsupported languages (e.g. French) are normalised to "en".
  [SC-6]  MockTranslator returns the expected [MOCK:{LANG}] prefix format.
  [SC-7]  MockTranslator uppercases the language code in the tag.
  [SC-8]  MockTranslator preserves the original text after the tag.
  [SC-9]  get_translator() returns MockTranslator when TRANSLATION_BACKEND=mock.
  [SC-10] get_translator() returns MockTranslator for unknown backend values.
"""

import pytest

from app.services.language import (
    LanguageDetector,
    MockTranslator,
    get_language_detector,
    get_translator,
)

# ── LanguageDetector ──────────────────────────────────────────────────────────


class TestLanguageDetector:
    @pytest.fixture
    def detector(self) -> LanguageDetector:
        return LanguageDetector()

    # SC-1
    def test_detects_english(self, detector):
        """Clearly English clinical text must be detected as 'en'."""
        text = (
            "Type 2 diabetes mellitus management guidelines recommend a target HbA1c "
            "of less than 7% for most adults. First-line pharmacotherapy is metformin."
        )
        assert detector.detect(text) == "en"

    # SC-2
    def test_detects_japanese(self, detector):
        """Clearly Japanese clinical text must be detected as 'ja'."""
        text = (
            "高血圧の管理ガイドラインでは、心血管リスクを有する成人において、"
            "血圧の目標値を130/80 mmHg未満と定めています。"
            "第一選択薬にはACE阻害薬やカルシウム拮抗薬が含まれます。"
        )
        assert detector.detect(text) == "ja"

    # SC-3
    def test_very_short_text_defaults_to_english(self, detector):
        """Text with fewer than 10 characters defaults to 'en' (unreliable detection)."""
        assert detector.detect("Hi") == "en"
        assert detector.detect("abc") == "en"

    # SC-3 (boundary)
    def test_exactly_9_char_text_defaults_to_english(self, detector):
        """9 characters (< 10 threshold) must default to 'en'."""
        assert detector.detect("123456789") == "en"

    # SC-4
    def test_empty_text_defaults_to_english(self, detector):
        """Empty string must return 'en' without raising any exception."""
        result = detector.detect("")
        assert result == "en"

    # SC-5
    def test_unsupported_language_normalised_to_english(self, detector):
        """
        Text in a language outside {en, ja} (e.g. French, German) must be
        normalised to 'en' to avoid downstream errors.

        French clinical text used here as a representative unsupported language.
        """
        french_text = (
            "Les directives de gestion du diabète de type 2 recommandent un objectif "
            "d'HbA1c inférieur à 7% pour la plupart des adultes. La metformine est "
            "le traitement de première ligne sauf contre-indication."
        )
        result = detector.detect(french_text)
        assert result == "en", f"Expected 'en' for unsupported language French, got '{result}'"

    def test_get_language_detector_factory(self):
        """get_language_detector() must return a usable LanguageDetector instance."""
        d = get_language_detector()
        assert isinstance(d, LanguageDetector)
        # Smoke-test: detect something.
        result = d.detect("Hello world, this is a test of the language detection system.")
        assert result in ("en", "ja")


# ── MockTranslator ────────────────────────────────────────────────────────────


class TestMockTranslator:
    @pytest.fixture
    def translator(self) -> MockTranslator:
        return MockTranslator()

    # SC-6
    def test_output_has_mock_prefix(self, translator):
        """MockTranslator output must start with [MOCK:{LANG}] tag."""
        result = translator.translate("Hello world", target_language="ja")
        assert result.startswith("[MOCK:"), f"Missing MOCK prefix: {result!r}"

    # SC-7
    def test_language_code_is_uppercased(self, translator):
        """The language code in the tag must be uppercased."""
        result = translator.translate("test", target_language="ja")
        assert "[MOCK:JA]" in result, f"Expected [MOCK:JA] in {result!r}"

    def test_en_target_uppercased(self, translator):
        result = translator.translate("test", target_language="en")
        assert "[MOCK:EN]" in result

    # SC-8
    def test_original_text_preserved_after_tag(self, translator):
        """The original text must appear after the [MOCK:...] tag."""
        original = "Type 2 diabetes management"
        result = translator.translate(original, target_language="ja")
        assert original in result, f"Original text not found in mock translation output: {result!r}"

    def test_format_is_tag_then_space_then_text(self, translator):
        """Exact format: [MOCK:JA] {original text}."""
        original = "some clinical text here"
        result = translator.translate(original, target_language="ja")
        expected = f"[MOCK:JA] {original}"
        assert result == expected, f"Expected {expected!r}, got {result!r}"

    def test_source_language_is_optional_and_ignored(self, translator):
        """source_language parameter is accepted and does not affect mock output."""
        result_with = translator.translate("test", target_language="ja", source_language="en")
        result_without = translator.translate("test", target_language="ja")
        assert result_with == result_without


# ── get_translator() ──────────────────────────────────────────────────────────


class TestGetTranslator:
    # SC-9
    def test_returns_mock_translator_by_default(self, monkeypatch):
        """With TRANSLATION_BACKEND=mock (the test default),
        get_translator() returns MockTranslator."""
        # Ensure the env var is set to mock (already the default in conftest).
        monkeypatch.setenv("TRANSLATION_BACKEND", "mock")

        # Clear the lru_cache so the new env var is picked up.
        from app.config import get_settings

        get_settings.cache_clear()

        translator = get_translator()
        assert isinstance(translator, MockTranslator)

    # SC-10
    def test_returns_mock_for_unknown_backend(self, monkeypatch):
        """An unrecognised TRANSLATION_BACKEND value must fall back to MockTranslator."""
        monkeypatch.setenv("TRANSLATION_BACKEND", "totally-unknown-backend")

        from app.config import get_settings

        get_settings.cache_clear()

        translator = get_translator()
        assert isinstance(translator, MockTranslator)

    def test_mock_translator_is_functional(self, monkeypatch):
        """The returned MockTranslator must produce correctly formatted output."""
        monkeypatch.setenv("TRANSLATION_BACKEND", "mock")

        from app.config import get_settings

        get_settings.cache_clear()

        translator = get_translator()
        result = translator.translate("blood pressure", target_language="ja")
        assert "[MOCK:JA]" in result
        assert "blood pressure" in result
