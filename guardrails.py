from structured_response import EmergencyTriggeredException

# Keywords that must bypass LLM entirely for minimum latency
EMERGENCY_KEYWORDS: set[str] = {
    "chest pain",
    "breathing difficulty",
    "stroke",
    "heart attack",
    "unconscious",
    "severe bleeding",
    "not breathing",
    "cannot breathe",
    "choking",
}


def check_emergency(text: str) -> None:

    lowered = text.lower()
    for keyword in EMERGENCY_KEYWORDS:
        if keyword in lowered:
            raise EmergencyTriggeredException(
                f"Emergency keyword detected: '{keyword}'"
            )