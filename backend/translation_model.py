
import json
import os
import time
from pathlib import Path

from dotenv import load_dotenv
from google import genai
from google.genai import types


# Load API key from the project's root .env file
PROJECT_ROOT = Path(__file__).resolve().parent.parent
load_dotenv(PROJECT_ROOT / ".env")

API_KEY = os.getenv("GEMINI_API_KEY")

# Gemini model
MODEL_NAME = "gemini-3.8-flash"

client = genai.Client(api_key=API_KEY) if API_KEY else None


class TranslationModel:

    def translate(self, text: str):

        if not text or not text.strip():
            raise ValueError("Please enter text to translate.")

        if client is None:
            raise RuntimeError(
                "Gemini API key is missing. Check your .env file."
            )

        prompt = f"""
You are a professional Hinglish translation assistant.

Translate the following Romanised Hinglish text into TWO versions.

1. English translation:
   - Natural, fluent English.
   - Preserve the original meaning and context.


2. Romanised Hindi translation:
   - Translate into natural, conversational Hindi written ONLY
     using English letters (Latin script).
   - Prefer Hindi vocabulary instead of unnecessarily retaining
     English words.
   - Translate words like:
       boring -> bakwaas / bekaar / ubaau
       beautiful -> sundar / khoobsurat
       good -> accha
       bad -> bura / bekaar
       amazing -> zabardast
       difficult -> mushkil
   - Choose the Hindi equivalent that best fits the context.
   - Do not perform word-by-word translation.
   - Preserve the original emotion, tone and meaning.
   - Use everyday conversational Hindi, not overly formal Hindi.
   - Never use Devanagari script.
   - Avoid unnecessary English words unless they are commonly
     used as natural Hinglish expressions.

Return ONLY valid JSON in this exact format:
{{
    "english_translation": "English translation here",
    "romanised_hindi_translation": "Romanised Hindi here"
}}

Input text:
{text}
"""

        # Retry temporary Gemini server errors
        response = None
        wait_times = [2, 4, 8]

        for attempt in range(4):

            try:
                response = client.models.generate_content(
                    model=MODEL_NAME,
                    contents=prompt,
                    config=types.GenerateContentConfig(
                        temperature=0.2,
                        response_mime_type="application/json"
                    )
                )

                break

            except Exception as error:

                error_message = str(error).upper()

                temporary_error = any(
                    code in error_message
                    for code in [
                        "503",
                        "UNAVAILABLE",
                        "429",
                        "RESOURCE_EXHAUSTED",
                        "500",
                        "INTERNAL",
                        "502",
                        "504",
                        "DEADLINE_EXCEEDED"
                    ]
                )

                if temporary_error and attempt < 3:
                    wait = wait_times[attempt]

                    print(
                        f"Gemini temporarily unavailable. "
                        f"Retrying in {wait} seconds..."
                    )

                    time.sleep(wait)
                    continue

                raise RuntimeError(
                    f"Translation failed: {error}"
                ) from error

        if response is None:
            raise RuntimeError(
                "Gemini did not return a response."
            )

        try:
            result = json.loads(response.text)

            english = result.get(
                "english_translation", ""
            ).strip()

            romanised_hindi = result.get(
                "romanised_hindi_translation", ""
            ).strip()

            if not english or not romanised_hindi:
                raise ValueError(
                    "Gemini returned incomplete translations."
                )

            # Prevent accidental Devanagari output
            if any(
                "\u0900" <= char <= "\u097F"
                for char in romanised_hindi
            ):
                raise ValueError(
                    "Romanised Hindi output contained Devanagari."
                )

            return {
                "english_translation": english,
                "romanised_hindi_translation": romanised_hindi
            }

        except json.JSONDecodeError as error:
            raise RuntimeError(
                "Could not read Gemini's translation response."
            ) from error


translation_model = TranslationModel()
