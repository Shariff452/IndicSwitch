
const API_URL = "http://127.0.0.1:8000";

// Input elements
const inputText = document.getElementById("inputText");
const charCount = document.getElementById("charCount");
const analyzeBtn = document.getElementById("analyzeBtn");
const clearBtn = document.getElementById("clearBtn");
const errorMessage = document.getElementById("errorMessage");

// Analysis elements
const resultsSection = document.getElementById("results");
const tokenResults = document.getElementById("tokenResults");
const sentimentResult = document.getElementById("sentimentResult");
const sentimentConfidence = document.getElementById("sentimentConfidence");

// Translation elements
const englishTranslation = document.getElementById("englishTranslation");
const romanisedHindiTranslation = document.getElementById("romanisedHindiTranslation");
const translationStatus = document.getElementById("translationStatus");

// Character counter
inputText.addEventListener("input", () => {
    const count = inputText.value.length;
    charCount.textContent = `${count} characters`;
    errorMessage.textContent = "";
});

// Clear button
clearBtn.addEventListener("click", () => {
    inputText.value = "";
    charCount.textContent = "0 characters";
    errorMessage.textContent = "";

    resultsSection.hidden = true;

    tokenResults.innerHTML = "";
    sentimentResult.textContent = "—";
    sentimentConfidence.textContent = "";

    englishTranslation.textContent =
        "Your English translation will appear here after analysis.";

    romanisedHindiTranslation.textContent =
        "Your Romanised Hindi translation will appear here after analysis.";

    translationStatus.textContent = "";

    inputText.focus();
});

// Analyze button
analyzeBtn.addEventListener("click", analyzeText);

// Main analysis function
async function analyzeText() {
    const text = inputText.value.trim();

    if (!text) {
        errorMessage.textContent =
            "Please enter some Hinglish text first.";
        return;
    }

    errorMessage.textContent = "";
    translationStatus.textContent = "";

    analyzeBtn.disabled = true;
    analyzeBtn.textContent = "Analyzing...";

    englishTranslation.textContent = "Translating...";
    romanisedHindiTranslation.textContent = "Translating...";

    try {
        // 1. Language identification and sentiment analysis
        const analysisResponse = await fetch(`${API_URL}/analyze`, {
            method: "POST",
            headers: {
                "Content-Type": "application/json"
            },
            body: JSON.stringify({ text: text })
        });

        if (!analysisResponse.ok) {
            throw new Error(
                `Analysis failed with status ${analysisResponse.status}`
            );
        }

        const analysisData = await analysisResponse.json();

        displayLanguageResults(
            analysisData.language_identification
        );

        displaySentimentResults(
            analysisData.sentiment_analysis
        );

        resultsSection.hidden = false;

        // 2. Gemini translation
        try {
            const translationResponse = await fetch(
                `${API_URL}/analyze/translation`,
                {
                    method: "POST",
                    headers: {
                        "Content-Type": "application/json"
                    },
                    body: JSON.stringify({ text: text })
                }
            );

            if (!translationResponse.ok) {
                let detail = "Translation service unavailable.";

                try {
                    const errorData = await translationResponse.json();
                    detail = errorData.detail || detail;
                } catch (_) {
                    // Keep default error message.
                }

                throw new Error(detail);
            }

            const translationData = await translationResponse.json();

            displayTranslationResults(
                translationData.translation
            );

        } catch (translationError) {
            console.error("Translation error:", translationError);

            englishTranslation.textContent =
                "English translation could not be generated.";

            romanisedHindiTranslation.textContent =
                "Romanised Hindi translation could not be generated.";

            translationStatus.textContent =
                "Translation failed. Please check your Gemini API configuration.";
        }

        // Scroll to results
        resultsSection.scrollIntoView({
            behavior: "smooth",
            block: "start"
        });

    } catch (error) {
        console.error("Analysis error:", error);

        errorMessage.textContent =
            "Unable to connect to IndicSwitch. Please check whether the backend is running.";

        englishTranslation.textContent =
            "Your English translation will appear here after analysis.";

        romanisedHindiTranslation.textContent =
            "Your Romanised Hindi translation will appear here after analysis.";

    } finally {
        analyzeBtn.disabled = false;
        analyzeBtn.textContent = "✦ Analyze text";
    }
}

// Display language identification
function displayLanguageResults(tokens) {
    tokenResults.innerHTML = "";

    if (!Array.isArray(tokens) || tokens.length === 0) {
        tokenResults.textContent =
            "No token predictions returned.";
        return;
    }

    tokens.forEach((item) => {
        const chip = document.createElement("div");

        const language = String(item.language || "").toUpperCase();
        const token = item.token || item.word || "";

        chip.className =
            `token-chip ${language === "EN" ? "en" : ""}`;

        const word = document.createElement("span");
        word.textContent = token;

        const label = document.createElement("small");
        label.textContent = language;

        chip.appendChild(word);
        chip.appendChild(label);

        tokenResults.appendChild(chip);
    });
}

// Display sentiment results
function displaySentimentResults(data) {
    const sentiment = data.sentiment || "Unknown";
    const confidence = Number(data.confidence || 0);

    sentimentResult.textContent = sentiment;

    sentimentResult.className = "sentiment-result";

    if (sentiment.toLowerCase() === "negative") {
        sentimentResult.classList.add("negative");
    } else if (sentiment.toLowerCase() === "neutral") {
        sentimentResult.classList.add("neutral");
    }

    sentimentConfidence.textContent =
        `Model confidence: ${(confidence * 100).toFixed(2)}%`;
}

// Display Gemini translations
function displayTranslationResults(data) {
    if (!data) {
        throw new Error("No translation data received.");
    }

    englishTranslation.textContent =
        data.english_translation || "English translation unavailable.";

    romanisedHindiTranslation.textContent =
        data.romanised_hindi_translation ||
        "Romanised Hindi translation unavailable.";

    translationStatus.textContent =
        "✦ Translations generated successfully.";
}

// Copy translation
function copyTranslation(elementId) {
    const element = document.getElementById(elementId);

    if (!element) return;

    const text = element.textContent.trim();

    navigator.clipboard.writeText(text)
        .then(() => {
            translationStatus.textContent =
                "✓ Translation copied to clipboard!";
        })
        .catch((error) => {
            console.error("Copy error:", error);
            translationStatus.textContent =
                "Unable to copy. Please select and copy the text manually.";
        });
}
