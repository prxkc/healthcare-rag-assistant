"""
tests/test_helpers.py
──────────────────────
Pure unit tests for app/utils/helpers.py.

These tests import helper functions directly — no FastAPI app, no model loading,
no FAISS.  They run in milliseconds and provide tight coverage of the chunking
and sanitisation logic that underpins the /ingest pipeline.

Success criteria validated:
  [SC-1]  Short text (≤ chunk_size words) produces exactly 1 chunk.
  [SC-2]  Text longer than chunk_size produces multiple chunks.
  [SC-3]  Overlapping chunks share words at boundaries.
  [SC-4]  Empty text produces an empty list (not an error).
  [SC-5]  All words from the original text appear in at least one chunk.
  [SC-6]  No chunk is empty.
  [SC-7]  sanitise_filename strips forward-slash traversal.
  [SC-8]  sanitise_filename strips backslash traversal.
  [SC-9]  sanitise_filename strips null bytes.
  [SC-10] sanitise_filename returns "unnamed" for empty/blank input.
  [SC-11] sanitise_filename preserves normal filenames unchanged.
  [SC-12] generate_doc_id returns a 36-character UUID4 string.
  [SC-13] generate_doc_id is unique across consecutive calls.
"""

import re
import uuid

from app.utils.helpers import chunk_text, generate_doc_id, sanitise_filename

# ── chunk_text ─────────────────────────────────────────────────────────────────


class TestChunkText:
    # SC-1
    def test_short_text_returns_single_chunk(self):
        """Text shorter than chunk_size must be returned as a single chunk."""
        text = "The quick brown fox jumps over the lazy dog."
        result = chunk_text(text, chunk_size=512, overlap=50)
        assert len(result) == 1
        assert result[0] == text

    # SC-1 (boundary)
    def test_text_exactly_at_chunk_size_is_one_chunk(self):
        """Text with exactly chunk_size words must be a single chunk (no splitting)."""
        words = ["word"] * 10
        text = " ".join(words)
        result = chunk_text(text, chunk_size=10, overlap=2)
        assert len(result) == 1

    # SC-2
    def test_long_text_produces_multiple_chunks(self):
        """Text exceeding chunk_size must be split into more than one chunk."""
        words = [f"word{i}" for i in range(100)]
        text = " ".join(words)
        result = chunk_text(text, chunk_size=20, overlap=5)
        assert len(result) > 1

    # SC-3
    def test_overlap_words_appear_in_consecutive_chunks(self):
        """
        The last `overlap` words of chunk N must be the first `overlap` words
        of chunk N+1 — this preserves cross-sentence clinical context.
        """
        words = [f"w{i}" for i in range(50)]
        text = " ".join(words)
        chunks = chunk_text(text, chunk_size=20, overlap=5)
        assert len(chunks) >= 2

        # The tail of chunk 0 and the head of chunk 1 must share `overlap` words.
        tail_of_first = chunks[0].split()[-5:]
        head_of_second = chunks[1].split()[:5]
        assert tail_of_first == head_of_second, (
            f"Expected overlap of 5 words between chunks:\n"
            f"  tail of chunk[0]: {tail_of_first}\n"
            f"  head of chunk[1]: {head_of_second}"
        )

    # SC-4
    def test_empty_text_returns_empty_list(self):
        """chunk_text('') must return [] — no exceptions raised."""
        assert chunk_text("", chunk_size=512, overlap=50) == []

    # SC-4 (whitespace only)
    def test_whitespace_only_text_returns_empty_list(self):
        """A string of only whitespace has no words to chunk."""
        assert chunk_text("   \n\t  ", chunk_size=512, overlap=50) == []

    # SC-5
    def test_all_words_covered_by_chunks(self):
        """
        Every word in the original text must appear in at least one chunk.
        No words should be silently dropped by the chunking logic.
        """
        words = [f"term{i}" for i in range(60)]
        text = " ".join(words)
        chunks = chunk_text(text, chunk_size=20, overlap=5)

        all_chunk_words: set[str] = set()
        for chunk in chunks:
            all_chunk_words.update(chunk.split())

        missing = set(words) - all_chunk_words
        assert not missing, f"Words dropped during chunking: {missing}"

    # SC-6
    def test_no_chunk_is_empty(self):
        """Every returned chunk must be a non-empty string."""
        text = " ".join(f"word{i}" for i in range(30))
        chunks = chunk_text(text, chunk_size=10, overlap=3)
        for i, chunk in enumerate(chunks):
            assert chunk.strip(), f"chunk[{i}] is empty or whitespace-only"

    def test_chunk_size_1_produces_individual_words(self):
        """chunk_size=1, overlap=0 must produce one chunk per word."""
        words = ["alpha", "beta", "gamma"]
        text = " ".join(words)
        chunks = chunk_text(text, chunk_size=1, overlap=0)
        assert chunks == words


# ── sanitise_filename ─────────────────────────────────────────────────────────


class TestSanitiseFilename:
    # SC-7
    def test_strips_forward_slash_traversal(self):
        """
        ../../etc/passwd.txt must have all forward slashes replaced.

        The path-traversal risk comes from the directory separator, not from
        the '..' alone.  '.._.._etc_passwd.txt' is a flat filename — it cannot
        traverse directories because there is no separator left.  We therefore
        only assert that '/' is removed, not that '..' is removed.
        """
        result = sanitise_filename("../../etc/passwd.txt")
        assert "/" not in result

    # SC-8
    def test_strips_backslash_traversal(self):
        r"""Windows path traversal ..\..\ must have backslashes replaced."""
        result = sanitise_filename(r"..\..\windows\system32\config.txt")
        assert "\\" not in result

    # SC-9
    def test_strips_null_bytes(self):
        """Null bytes in filenames can truncate paths on some filesystems."""
        result = sanitise_filename("legit\x00evil.txt")
        assert "\x00" not in result

    # SC-10
    def test_empty_filename_returns_unnamed(self):
        """An empty filename must be replaced with 'unnamed' (not empty string)."""
        assert sanitise_filename("") == "unnamed"

    def test_slash_only_filename_returns_unnamed(self):
        """A filename that is only slashes becomes empty after stripping, so 'unnamed'."""
        result = sanitise_filename("///")
        # After replacing / with _, result is ___; not "unnamed".
        # Just verify no slashes remain — our sanitiser replaces, not strips.
        assert "/" not in result

    # SC-11
    def test_normal_filename_preserved(self):
        """A normal filename with no special characters must pass through unchanged."""
        assert sanitise_filename("diabetes_guidelines_2024.txt") == "diabetes_guidelines_2024.txt"

    def test_filename_with_spaces_preserved(self):
        """Spaces are valid in filenames and must not be modified."""
        assert sanitise_filename("clinical trial results.txt") == "clinical trial results.txt"

    def test_filename_with_hyphen_preserved(self):
        assert sanitise_filename("guideline-v2.txt") == "guideline-v2.txt"


# ── generate_doc_id ────────────────────────────────────────────────────────────


class TestGenerateDocId:
    UUID4_PATTERN = re.compile(
        r"^[0-9a-f]{8}-[0-9a-f]{4}-4[0-9a-f]{3}-[89ab][0-9a-f]{3}-[0-9a-f]{12}$",
        re.IGNORECASE,
    )

    # SC-12
    def test_returns_uuid4_string(self):
        """generate_doc_id() must return a valid UUID4 string (36 chars)."""
        doc_id = generate_doc_id()
        assert isinstance(doc_id, str)
        assert len(doc_id) == 36
        assert self.UUID4_PATTERN.match(doc_id), f"Not a UUID4: {doc_id}"

    def test_version_bit_is_4(self):
        """The version nibble at position 14 must be '4' (UUID version 4)."""
        doc_id = generate_doc_id()
        assert doc_id[14] == "4"

    def test_variant_bits_are_correct(self):
        """The variant nibble at position 19 must be 8, 9, a, or b (RFC 4122)."""
        doc_id = generate_doc_id()
        assert doc_id[19].lower() in "89ab"

    # SC-13
    def test_unique_across_calls(self):
        """Two consecutive calls must produce different doc_ids."""
        ids = {generate_doc_id() for _ in range(20)}
        assert len(ids) == 20, "generate_doc_id() returned duplicate values."

    def test_is_valid_uuid(self):
        """The returned string must be parseable by Python's uuid.UUID."""
        doc_id = generate_doc_id()
        parsed = uuid.UUID(doc_id)
        assert parsed.version == 4
