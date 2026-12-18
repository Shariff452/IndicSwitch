from backend.translation_model import translation_model
from fastapi import HTTPException
from pydantic import BaseModel
from backend.language_model import language_model
from backend.sentiment_model import sentiment_model
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware


app = FastAPI(
    title="IndicSwitch API",
    description="Hinglish Language Identification and Sentiment Analysis",
    version="1.0.0"
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

@app.get("/")
def home():
    return {
        "message": "Welcome to IndicSwitch!",
        "status": "Backend is running"
    }

@app.get("/health")
def health():
    return {
        "status": "healthy",
        "project": "IndicSwitch"
    }
class LanguageRequest(BaseModel):
    text: str
class TranslationRequest(BaseModel):
    text: str

@app.post("/analyze/language")
def analyze_language(request: LanguageRequest):

    predictions = language_model.predict(request.text)

    return {
        "input": request.text,
        "tokens": predictions
    }
@app.post("/analyze/sentiment")
def analyze_sentiment(request: LanguageRequest):
    prediction = sentiment_model.predict(request.text)

    return {
        "input": request.text,
        "sentiment": prediction["sentiment"],
        "confidence": prediction["confidence"],
        "cleaned_text": prediction["cleaned_text"]
    }

@app.post("/analyze")
def analyze_text(request: LanguageRequest):

    # Run language identification
    language_predictions = language_model.predict(request.text)

    # Run sentiment analysis
    sentiment_predictions = sentiment_model.predict(request.text)

    # Return both results together
    return {
        "input": request.text,
        "language_identification": language_predictions,
        "sentiment_analysis": sentiment_predictions
    }

@app.post("/analyze/translation")
def analyze_translation(request: TranslationRequest):

    try:
        result = translation_model.translate(request.text)

        return {
            "input": request.text,
            "translation": result
        }

    except ValueError as error:
        raise HTTPException(
            status_code=400,
            detail=str(error)
        )

    except RuntimeError as error:
        raise HTTPException(
            status_code=502,
            detail=str(error)
        )
