import re
from typing import Dict, Tuple

try:
    import tiktoken
    _TIKTOKEN_AVAILABLE = True
except Exception:
    _TIKTOKEN_AVAILABLE = False


def _count_tokens(text: str) -> int:
    """
    Count tokens using tiktoken (cl100k_base) when available.
    Falls back to the standard ~4-chars-per-token estimate used by OpenAI
    when the BPE vocabulary file cannot be downloaded (e.g. restricted networks).
    """
    if _TIKTOKEN_AVAILABLE:
        try:
            enc = tiktoken.get_encoding("cl100k_base")
            return len(enc.encode(text))
        except Exception:
            pass
    # Fallback: OpenAI's recommended estimate — 1 token ≈ 4 characters
    return max(1, len(text) // 4)


class PIIShield:
    """
    Detects and masks PII in prompts before sending to LLM APIs.

    Handles: Emails,  Phone Numbers, SSNs, and "John/Jane Doe" names.
    Returns a de-mask map so PHI can be restored after LLM response.
    """

    # Order matters: more-specific patterns first to avoid partial overlaps.
    # SSN before PHONE so "123-45-6789" isn't partially consumed as a phone.
    _PATTERNS: list[tuple[str, str]] = [
        ("SSN",   r"\b\d{3}-\d{2}-\d{4}\b"),
        ("EMAIL", r"\b[A-Za-z0-9._%+\-]+@[A-Za-z0-9.\-]+\.[A-Za-z]{2,}\b"),
        (
            "PHONE",
            r"\b(?:\+?1[\s.\-]?)?(?:\(?\d{3}\)?[\s.\-]?)\d{3}[\s.\-]?\d{4}\b",
        ),
        ("NAME",  r"\b(?:John Doe|Jane Doe)\b"),
    ]

    @classmethod
    def mask_pii(cls, text: str) -> Tuple[str, Dict[str, str]]:
        """
        Scans *text* for PII and replaces each occurrence with a unique
        high-visibility placeholder.

        Returns
        -------
        masked_text : str
            The prompt with all detected PII replaced.
        de_mask_map : Dict[str, str]
            Maps each placeholder → original value so you can restore
            PHI after the LLM responds.

        Token cost of both versions is printed as a side-effect.
        """
        masked_text = text
        de_mask_map: Dict[str, str] = {}

        import re
from typing import Dict, Tuple

try:
    import tiktoken
    _TIKTOKEN_AVAILABLE = True
except Exception:
    _TIKTOKEN_AVAILABLE = False


def _count_tokens(text: str) -> int:
    """
    Count tokens using tiktoken (cl100k_base) when available.
    Falls back to the standard ~4-chars-per-token estimate used by OpenAI
    when the BPE vocabulary file cannot be downloaded (e.g. restricted networks).
    """
    if _TIKTOKEN_AVAILABLE:
        try:
            enc = tiktoken.get_encoding("cl100k_base")
            return len(enc.encode(text))
        except Exception:
            pass
    # Fallback: OpenAI's recommended estimate — 1 token ≈ 4 characters
    return max(1, len(text) // 4)


class PIIShield:
    """
    Detects and masks PII in prompts before sending to LLM APIs.

    Handles: Emails,  Phone Numbers, SSNs, and "John/Jane Doe" names.
    Returns a de-mask map so PHI can be restored after LLM response.
    """

    # Order matters: more-specific patterns first to avoid partial overlaps.
    # SSN before PHONE so "123-45-6789" isn't partially consumed as a phone.
    _PATTERNS: list[tuple[str, str]] = [
        ("SSN",   r"\b\d{3}-\d{2}-\d{4}\b"),
        ("EMAIL", r"\b[A-Za-z0-9._%+\-]+@[A-Za-z0-9.\-]+\.[A-Za-z]{2,}\b"),
        (
            "PHONE",
            r"\b(?:\+?1[\s.\-]?)?(?:\(?\d{3}\)?[\s.\-]?)\d{3}[\s.\-]?\d{4}\b",
        ),
        ("NAME",  r"\b(?:John Doe|Jane Doe)\b"),
    ]

    @classmethod
    def mask_pii(cls, text: str) -> Tuple[str, Dict[str, str]]:
        """
        Scans *text* for PII and replaces each occurrence with a unique
        high-visibility placeholder.

        Returns
        -------
        masked_text : str
            The prompt with all detected PII replaced.
        de_mask_map : Dict[str, str]
            Maps each placeholder → original value so you can restore
            PHI after the LLM responds.

        Token cost of both versions is printed as a side-effect.
        """
        masked_text = text
        de_mask_map: Dict[str, str] = {}

        for pii_type, pattern in cls._PATTERNS:
            counter = 1

            def _replacer(m: re.Match, _type: str = pii_type) -> str:
                nonlocal counter
                placeholder = f"[REDACTED_{_type}_{counter}]"
                # Avoid registering the same placeholder twice if the
                # pattern matches the same span multiple times (shouldn't
                # happen, but defensive).
                if placeholder not in de_mask_map:
                    de_mask_map[placeholder] = m.group(0)
                    counter += 1
                return placeholder

            masked_text = re.sub(
                pattern,
                _replacer,
                masked_text,
                flags=re.IGNORECASE,
            )

        original_tokens = _count_tokens(text)
        masked_tokens = _count_tokens(masked_text)

        print("\n=== TOKEN REPORT ===")
        print(f"Original tokens : {original_tokens}")
        print(f"Masked tokens   : {masked_tokens}")
        print(f"Tokens saved    : {original_tokens - masked_tokens}")

        return masked_text, de_mask_map

    @staticmethod
    def restore_pii(text: str, de_mask_map: Dict[str, str]) -> str:
        """Reverse the masking step after the LLM has responded."""
        for placeholder, original in de_mask_map.items():
            text = text.replace(placeholder, original)
        return text

# ---------------------------------------------------------------------------
# Quick smoke-test
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    sample = """
    Patient: John Doe
    Email: john.doe@gmail.com
    Phone: 555-123-4567
    SSN: 123-45-6789
    Secondary contact: Jane Doe, jane@hospital.org, (800) 555-9999
    """

    masked, mapping = PIIShield.mask_pii(sample)

    print("\n=== MASKED TEXT ===")
    print(masked)

    print("\n=== DE-MASK MAP ===")
    for k, v in mapping.items():
        print(f"  {k!r:35s} → {v!r}")

    restored = PIIShield.restore_pii(masked, mapping)
    print("\n=== RESTORED TEXT ===")
    print(restored)
    assert restored.strip() == sample.strip(), "Restore round-trip failed!"
    print("\n✓ Round-trip restore succeeded.")