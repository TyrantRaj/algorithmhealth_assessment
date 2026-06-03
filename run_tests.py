import asyncio
from guardrails import check_emergency
from pii_shield import PIIShield
from structured_response import EmergencyTriggeredException, UrgencyLevel
from token_buffered_memory import TokenBufferedMemory

async def main():
    print("=== T1: Emergency guardrail ===")
    try:
        check_emergency("chest pain")
        print("FAIL")
    except EmergencyTriggeredException:
        print("PASS ✓")

    print("\n=== T2: PII masking ===")
    masked, m = PIIShield.mask_pii("John Doe called 555-123-4567")
    print("PASS ✓" if "John Doe" not in masked else "FAIL")

    print("\n=== T3: PII restore ===")
    restored = PIIShield.restore_pii(masked, m)
    print("PASS ✓" if "John Doe" in restored else "FAIL")

    print("\n=== T4: Memory trimming ===")
    mem = TokenBufferedMemory()
    await mem.add_message("system", "You are a clinical assistant.")
    await mem.add_message("user", "Hello I have been feeling unwell for several days now")
    await mem.add_message("assistant", "I am sorry to hear that. Can you describe your symptoms?")
    trimmed = await mem.get_under_budget_history(max_tokens=20)
    system_kept = any(m["role"] == "system" for m in trimmed)
    print("PASS ✓" if system_kept else "FAIL — system message evicted!")

    print("\nAll local tests done. Now run: python aescu_engine.py")

asyncio.run(main())