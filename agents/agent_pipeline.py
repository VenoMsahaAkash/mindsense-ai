
"""
Multi-Agent Mental Health Pipeline
TinyLlama + LoRA + Gemini Fallback
"""

import re
import torch
import asyncio
import google.generativeai as genai

from datetime import datetime
from typing import AsyncGenerator

from transformers import (
    AutoTokenizer,
    AutoModelForCausalLM
)

from peft import PeftModel


# ============================================================
# CONFIG
# ============================================================

BASE_MODEL = "TinyLlama/TinyLlama-1.1B-Chat-v1.0"

ADAPTER_PATH = "model/phi2_therapy_final"

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


# ============================================================
# GEMINI CONFIG
# ============================================================

GEMINI_API_KEY = "AIzaSyDhiRGrv3rNStSdaMw0PPqlJ1DJ9i3bGrU"

genai.configure(api_key=GEMINI_API_KEY)

gemini_model = genai.GenerativeModel(
    "gemini-1.5-flash"
)


# ============================================================
# LOAD MODEL
# ============================================================

print("[INFO] Loading TinyLlama tokenizer...")

gen_tokenizer = AutoTokenizer.from_pretrained(
    BASE_MODEL
)

gen_tokenizer.pad_token = gen_tokenizer.eos_token


print("[INFO] Loading TinyLlama base model...")

gen_model = AutoModelForCausalLM.from_pretrained(
    BASE_MODEL,

    torch_dtype=(
        torch.float16
        if torch.cuda.is_available()
        else torch.float32
    )
)


print("[INFO] Loading LoRA adapter...")

gen_model = PeftModel.from_pretrained(
    gen_model,
    ADAPTER_PATH
)

gen_model = gen_model.to(DEVICE)

gen_model.eval()

print(f"[INFO] Therapy model loaded on {DEVICE}")


# ============================================================
# RESPONSE VALIDATOR
# ============================================================

def is_bad_response(response: str):

    if not response:
        return True

    response = response.strip().lower()

    # Too short
    if len(response.split()) < 8:
        return True

    # Excessive repetition
    words = response.split()

    repeated = len(words) - len(set(words))

    if repeated > len(words) * 0.4:
        return True

    # Broken looping patterns
    bad_patterns = [
        "understand understand",
        "distress distress",
        "aaaa",
        "????"
    ]

    for pattern in bad_patterns:
        if pattern in response:
            return True

    return False


# ============================================================
# GEMINI FALLBACK
# ============================================================

def generate_gemini_response(prompt: str):

    try:

        response = gemini_model.generate_content(
            prompt
        )

        return response.text.strip()

    except Exception as e:

        print("[GEMINI ERROR]", e)

        return (
            "I'm here to support you. "
            "Could you tell me a bit more "
            "about what you're experiencing?"
        )


# ============================================================
# TEXT GENERATION
# ============================================================

def generate_text(
    prompt: str,
    max_new_tokens: int = 120,
    temperature: float = 0.7
):

    try:

        inputs = gen_tokenizer(
            prompt,
            return_tensors="pt",
            truncation=True,
            max_length=512
        ).to(DEVICE)

        with torch.no_grad():

            outputs = gen_model.generate(
                **inputs,

                max_new_tokens=max_new_tokens,

                temperature=temperature,

                do_sample=True,

                top_p=0.9,

                top_k=40,

                repetition_penalty=1.2,

                no_repeat_ngram_size=4,

                pad_token_id=gen_tokenizer.eos_token_id,

                eos_token_id=gen_tokenizer.eos_token_id,
            )

        response = gen_tokenizer.decode(
            outputs[0],
            skip_special_tokens=True
        )

        response = response.strip()

        # ====================================================
        # FALLBACK TO GEMINI IF RESPONSE IS BAD
        # ====================================================

        if is_bad_response(response):

            print("[INFO] Using Gemini fallback...")

            return generate_gemini_response(
                prompt
            )

        return response

    except Exception as e:

        print("[LOCAL MODEL ERROR]", e)

        print("[INFO] Switching to Gemini...")

        return generate_gemini_response(
            prompt
        )


# ============================================================
# STREAMING
# ============================================================

async def stream_text(
    prompt: str,
    max_new_tokens: int = 120
) -> AsyncGenerator[str, None]:

    loop = asyncio.get_event_loop()

    response = await loop.run_in_executor(
        None,
        generate_text,
        prompt,
        max_new_tokens
    )

    words = response.split(" ")

    for i, word in enumerate(words):

        yield word + (
            "" if i == len(words) - 1 else " "
        )

        await asyncio.sleep(0.03)


# ============================================================
# CLASSIFIER AGENT
# ============================================================

class ClassifierAgent:

    name = "ClassifierAgent"

    def run(self, prediction: dict):

        return {
            "agent": self.name,
            "label": prediction["label"],
            "confidence": prediction["confidence"],
            "all_scores": prediction["all_scores"],
            "timestamp": datetime.now().isoformat(),
        }


# ============================================================
# ANALYZER AGENT
# ============================================================

class AnalyzerAgent:

    name = "AnalyzerAgent"

    async def run(
        self,
        text: str,
        label: str,
        confidence: float
    ):

        return {
            "agent": self.name,
            "data": {
                "primary_emotion": label,
                "severity": (
                    "high"
                    if confidence > 80
                    else "moderate"
                ),
                "brief_analysis": (
                    f"The user may be experiencing "
                    f"{label.lower()} related distress."
                )
            }
        }


# ============================================================
# RISK AGENT
# ============================================================

class RiskAgent:

    name = "RiskAgent"

    async def run(
        self,
        text: str,
        label: str
    ):

        level = "low"

        if label == "Suicidal":
            level = "critical"

        elif label in ["Depression", "Bipolar"]:
            level = "high"

        return {
            "agent": self.name,
            "data": {
                "risk_level": level
            }
        }


# ============================================================
# THERAPIST AGENT
# ============================================================

class TherapistAgent:

    name = "TherapistAgent"

    async def stream(
        self,
        text: str,
        label: str,
        analysis: dict,
        history: list
    ):

        prompt = f"""
You are a compassionate therapist.

User emotional state:
{label}

User message:
{text}

Provide a calm, empathetic response.
"""

        async for token in stream_text(prompt):
            yield token


# ============================================================
# SUMMARY AGENT
# ============================================================

class SummaryAgent:

    name = "SummaryAgent"

    async def run(
        self,
        text: str,
        label: str,
        therapy_response: str
    ):

        return (
            f"Session summary: "
            f"{label} related concerns discussed."
        )


# ============================================================
# ORCHESTRATOR
# ============================================================

class AgentOrchestrator:

    def __init__(self):

        self.classifier = ClassifierAgent()

        self.analyzer = AnalyzerAgent()

        self.risk = RiskAgent()

        self.therapist = TherapistAgent()

        self.summarizer = SummaryAgent()

    async def run_analysis(
        self,
        text: str,
        prediction: dict,
        history: list
    ):

        classification = self.classifier.run(
            prediction
        )

        analysis = await self.analyzer.run(
            text,
            classification["label"],
            classification["confidence"]
        )

        risk = await self.risk.run(
            text,
            classification["label"]
        )

        return {
            "classification": classification,
            "analysis": analysis["data"],
            "risk": risk["data"],
        }

    async def stream_therapy(
        self,
        text: str,
        label: str,
        analysis: dict,
        history: list
    ):

        async for token in self.therapist.stream(
            text,
            label,
            analysis,
            history
        ):
            yield token

    async def summarize_session(
        self,
        text: str,
        label: str,
        therapy_response: str
    ):

        return await self.summarizer.run(
            text,
            label,
            therapy_response
        )
