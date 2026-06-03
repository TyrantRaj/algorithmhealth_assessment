import asyncio
import json
import os
from typing import Any, Dict, List

from dotenv import load_dotenv
from groq import AsyncGroq, APIConnectionError, RateLimitError

from guardrails import check_emergency
from pii_shield import PIIShield
from structured_response import (
    AescuResponse,
    EmergencyTriggeredException,
    UrgencyLevel,
)

load_dotenv()

# ---------------------------------------------------------------------------
# Prompt templates
# ---------------------------------------------------------------------------

_STRUCTURED_SYSTEM_PROMPT = """You are a clinical AI assistant.
Return ONLY valid JSON — no markdown fences, no commentary — that matches
this exact schema:

{
  "analysis":   "<string: clinical empathetic analysis of the symptoms>",
  "urgency":    "<one of: 'low' | 'medium' | 'emergency'>",
  "next_steps": ["<actionable step>", ...],
  "citations":  ["<medical journal source>", ...]
}

Set urgency to 'emergency' if the situation is life-threatening."""

_RAG_SYSTEM_PROMPT = "You are a clinical AI assistant. Be concise and evidence-based."


class AescuEngine:
    """
    Orchestrates the Aescu-Chat RAG pipeline.

    Usage
    -----
    engine = AescuEngine()
    response = await engine.query_rag(user_query, patient_id)
    structured = await engine.generate_structured_response(user_query)
    """

    def __init__(self) -> None:
        api_key = os.getenv("GROQ_API_KEY")
        if not api_key:
            raise ValueError(
                "GROQ_API_KEY not found. Add it to your .env file."
            )
        self.client = AsyncGroq(api_key=api_key)

    # ------------------------------------------------------------------
    # Task 1: Async RAG pipeline
    # ------------------------------------------------------------------

    async def query_rag(self, user_query: str, patient_id: str) -> str:
        
        check_emergency(user_query)

        # Concurrent I/O — both fetches happen in parallel.
        patient_records, journal_context = await asyncio.gather(
            self._get_patient_records(patient_id),
            self._vector_search(user_query),
        )

        return await self._call_llm_with_retry(
            user_query, patient_records, journal_context
        )

    async def _get_patient_records(self, patient_id: str) -> Dict[str, Any]:
        await asyncio.sleep(0.5)  
        return {
            "patient_id": patient_id,
            "age": 58,
            "gender": "Male",
            "medical_history": ["Hypertension", "Type 2 Diabetes"],
            "current_medications": ["Metformin", "Amlodipine"],
        }

    async def _vector_search(self, query: str) -> List[str]:
        await asyncio.sleep(0.5)  
        return [
            f"Relevant journal result for: {query}",
            "Hypertension significantly increases cardiovascular risk.",
            "Diabetes is a major contributor to heart disease.",
        ]

    async def _call_llm(
        self,
        user_query: str,
        patient_records: Dict[str, Any],
        journal_context: List[str],
    ) -> str:
        context_block = "\n".join(journal_context)
        prompt = (
            f"Patient Records:\n{json.dumps(patient_records, indent=2)}\n\n"
            f"Medical Journal Context:\n{context_block}\n\n"
            f"Patient Question:\n{user_query}\n\n"
            "Generate a concise, evidence-based clinical response."
        )

        response = await self.client.chat.completions.create(
            model="llama-3.3-70b-versatile",
            messages=[
                {"role": "system", "content": _RAG_SYSTEM_PROMPT},
                {"role": "user", "content": prompt},
            ],
            temperature=0,
        )
        return response.choices[0].message.content

    async def _call_llm_with_retry(
        self,
        user_query: str,
        patient_records: Dict[str, Any],
        journal_context: List[str],
        max_retries: int = 5,
    ) -> str:
        for attempt in range(max_retries):
            try:
                return await self._call_llm(
                    user_query, patient_records, journal_context
                )
            except (RateLimitError, APIConnectionError, TimeoutError) as exc:
                if attempt == max_retries - 1:
                    raise  
                wait = 2 ** attempt
                print(f"[Retry {attempt + 1}/{max_retries}] {exc} — retrying in {wait}s…")
                await asyncio.sleep(wait)

        raise RuntimeError("_call_llm_with_retry exhausted without returning.")

    # ------------------------------------------------------------------
    # Task 3: Structured response + emergency guardrail
    # ------------------------------------------------------------------

    async def generate_structured_response(self, prompt: str) -> AescuResponse:
        check_emergency(prompt)

        try:
            raw = await self.client.chat.completions.create(
                model="llama-3.3-70b-versatile",
                messages=[
                    {"role": "system", "content": _STRUCTURED_SYSTEM_PROMPT},
                    {"role": "user", "content": prompt},
                ],
                temperature=0,
            )

            raw_text: str = raw.choices[0].message.content.strip()

            # Strip accidental markdown fences the model might add.
            if raw_text.startswith("```"):
                raw_text = raw_text.split("\n", 1)[-1]
            if raw_text.endswith("```"):
                raw_text = raw_text.rsplit("```", 1)[0]

            parsed_json = json.loads(raw_text)
            structured = AescuResponse.model_validate(parsed_json)

        except json.JSONDecodeError as exc:
            print(f"[Warning] LLM returned invalid JSON: {exc}")
            structured = AescuResponse(
                analysis="Unable to parse LLM response.",
                urgency=UrgencyLevel.LOW,
                next_steps=["Consult a healthcare professional."],
                citations=[],
            )
        except Exception as exc:
            print(f"[Warning] Structured response error: {exc}")
            structured = AescuResponse(
                analysis="Unable to generate analysis.",
                urgency=UrgencyLevel.LOW,
                next_steps=["Consult a healthcare professional."],
                citations=[],
            )

        if structured.urgency == UrgencyLevel.EMERGENCY:
            raise EmergencyTriggeredException(
                "LLM classified the situation as EMERGENCY."
            )

        return structured


# ---------------------------------------------------------------------------
# CLI entry-point
# ---------------------------------------------------------------------------

async def main() -> None:
    engine = AescuEngine()

    user_query = input("Enter your medical question: ").strip()
    patient_id = input("Enter patient ID: ").strip()

    try:
        
        masked_query, de_mask_map = PIIShield.mask_pii(user_query)

        print("\n=== MASKED QUERY ===")
        print(masked_query)

        print("\n=== DE-MASK MAP ===")
        for k, v in de_mask_map.items():
            print(f"  {k!r} → {v!r}")

        # RAG response (uses masked query).
        rag_response = await engine.query_rag(masked_query, patient_id)
        print("\n=== RAG RESPONSE ===")
        print(rag_response)

        # Structured response (uses masked query).
        structured = await engine.generate_structured_response(masked_query)
        print("\n=== STRUCTURED RESPONSE ===")
        print(structured.model_dump_json(indent=2))

    except EmergencyTriggeredException:
        print("\n🚨 EMERGENCY: Please hang up and call 108 immediately.")


if __name__ == "__main__":
    asyncio.run(main())