
import os
import json
import numpy as np
import tensorflow as tf

from pathlib import Path
from io import BytesIO
from contextlib import asynccontextmanager

from PIL import Image
from dotenv import load_dotenv
from groq import Groq

from fastapi import FastAPI, UploadFile, File, HTTPException


# PATHS AND CONFIGURATION


BASE_DIR = Path(__file__).resolve().parent.parent

MODEL_PATH = BASE_DIR / "models" / "food101_model_patched.keras"
CLASS_PATH = BASE_DIR / "models" / "class_names.json"

load_dotenv(BASE_DIR / ".env")


# LOAD MODEL AND CLASSES

model = None
classes = None


@asynccontextmanager
async def lifespan(app: FastAPI):
    global model, classes

    print("Loading food classification model...")

    model = tf.keras.models.load_model(
        MODEL_PATH,
        compile=False
    )

    with open(CLASS_PATH, "r", encoding="utf-8") as file:
        classes = json.load(file)

    print("Model loaded successfully!")

    yield

    print("Shutting down API...")


app = FastAPI(
    title="Image2Recipe AI API",
    description="Food image classification and recipe generation API",
    version="1.0",
    lifespan=lifespan
)


# FOOD PREDICTION

def predict_food(image):

    image = image.convert("RGB").resize((224, 224))

    image_array = np.array(image, dtype=np.float32)

    image_array = np.expand_dims(image_array, axis=0)

    predictions = model.predict(image_array, verbose=0)[0]

    top_indices = np.argsort(predictions)[-3:][::-1]

    results = [
        {
            "food": classes[int(i)],
            "confidence": float(predictions[i])
        }
        for i in top_indices
    ]

    return results


# RECIPE GENERATION

def generate_recipe(food):

    api_key = os.getenv("GROQ_API_KEY")

    if not api_key:
        raise HTTPException(
            status_code=500,
            detail="Groq API key is missing."
        )

    client = Groq(api_key=api_key)

    response = client.chat.completions.create(
        model="openai/gpt-oss-20b",
        messages=[
            {
                "role": "system",
                "content": (
                    "You are a cooking assistant. "
                    "Generate clear, practical recipes."
                )
            },
            {
                "role": "user",
                "content": f"""
Generate a recipe for {food}.

Use exactly these sections:

## Ingredients
List every ingredient with its quantity and unit.

## Step-by-Step Instructions
Give numbered, clear cooking instructions.

## Cooking Time
Give the approximate preparation and cooking time.

Keep the recipe beginner-friendly.
Mention any reasonable assumption if the identification is ambiguous.
"""
            }
        ],
        max_completion_tokens=1500
    )

    return response.choices[0].message.content

# HEALTH CHECK

@app.get("/")
def home():
    return {
        "message": "Welcome to Image2Recipe AI API"
    }


@app.get("/health")
def health():
    return {
        "status": "healthy",
        "model_loaded": model is not None
    }


# GENERATE RECIPE ENDPOINT

@app.post("/generate")
async def generate(
    file: UploadFile = File(...)
):

    if file.content_type not in [
        "image/jpeg",
        "image/png"
    ]:
        raise HTTPException(
            status_code=400,
            detail="Please upload a JPG or PNG image."
        )

    try:
        image_data = await file.read()

        if len(image_data) > 10 * 1024 * 1024:
            raise HTTPException(
                status_code=400,
                detail="Image size must be below 10 MB."
        )

        image = Image.open(BytesIO(image_data)).convert("RGB")

    except Exception:
        raise HTTPException(
            status_code=400,
            detail="Invalid image file."
        )

    predictions = predict_food(image)

    predicted_food = predictions[0]["food"]

    recipe = generate_recipe(predicted_food)

    return {
        "predictions": predictions,
        "predicted_food": predicted_food,
        "recipe": recipe
    }
