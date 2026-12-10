import os
import tempfile
from pathlib import Path

from fastapi import FastAPI, UploadFile, File, Form, HTTPException
from fastapi.staticfiles import StaticFiles
from PIL import Image, UnidentifiedImageError

from .verde_engine import (
    get_clip_margin,
    CLIP_MARGIN_THRESHOLD,
    verde_prepare,
    verde_respond,
)

app = FastAPI(title="VERDE API")

NAMES_AR = {
    "Alternaria Leaf Spot": "تبقع أوراق الألترناريا",
    "Bacterial Blight": "اللفحة البكتيرية",
    "Fusarium Wilt": "ذبول الفيوزاريوم",
    "Verticillium Wilt": "ذبول الفرتيسيليوم",
    "Healthy Leaf": "ورقة سليمة",
}

@app.get("/api/health")
def health():
    return {"status": "VERDE API is running"}

@app.post("/api/predict")
async def predict(
    image: UploadFile = File(...),
    lang: str = Form("ar")
):
    lang = "ar" if lang == "ar" else "en"
    allowed_types = {"image/jpeg", "image/png", "image/webp"}

    if image.content_type not in allowed_types:
        raise HTTPException(
            status_code=400,
            detail="Upload JPG, PNG, or WEBP."
        )

    temp_path = None
    try:
        suffix = Path(image.filename or "leaf.jpg").suffix or ".jpg"
        content = await image.read()
        if not content:
            raise HTTPException(
                status_code=400,
                detail="Uploaded image is empty."
            )

        with tempfile.NamedTemporaryFile(
            delete=False, suffix=suffix
        ) as temp:
            temp.write(content)
            temp_path = temp.name

        try:
            picture = Image.open(temp_path).convert("RGB")
        except (UnidentifiedImageError, OSError):
            raise HTTPException(
                status_code=400,
                detail="Invalid image file."
            )

        if get_clip_margin(picture) < CLIP_MARGIN_THRESHOLD:
            return {
                "layout": "not_cotton",
                "lang": lang,
                "disease_en": "Not a cotton leaf",
                "disease_ar": "الصورة ليست ورقة قطن",
                "message": (
                    "الصورة لا تبدو صورة ورقة قطن واضحة. صوّر الورقة عن قرب في ضوء النهار."
                    if lang == "ar"
                    else "This does not look like a clear cotton leaf photo. Take a close daylight photo."
                )
            }

        result = verde_prepare(temp_path)
        output = verde_respond(
            result, lang, result.get("Weather")
        )
        rag = output["rag"]
        disease = result["Predicted_Class"]

        return {
            "layout": output["layout"],
            "lang": lang,
            "disease_en": disease,
            "disease_ar": NAMES_AR.get(disease, disease),
            "confidence": result["Vision_Confidence"],
            "status": result.get("Status"),
            "risk": output["risk"],
            "weather": result.get("Weather"),
            "sections": rag["sections"],
            "sources": rag["sources"],
            "mode": rag["mode"],
        }

    except HTTPException:
        raise
    except Exception as error:
        raise HTTPException(
            status_code=500,
            detail=str(error)
        )
    finally:
        if temp_path and os.path.exists(temp_path):
            os.remove(temp_path)

# Serve the website at / and keep API routes under /api.
FRONTEND_DIR = Path(__file__).resolve().parent.parent / "frontend"
if FRONTEND_DIR.exists():
    app.mount(
        "/",
        StaticFiles(directory=str(FRONTEND_DIR), html=True),
        name="frontend"
    )
