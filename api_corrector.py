import requests
import base64

EDEN_API_KEY = "eyJhbGciOiJIUzI1NiIsInR5cCI6IkpXVCJ9.eyJ1c2VyX2lkIjoiYmI0Y2YwMmEtYWI0Ny00Zjg2LTlkNmItZDMwNGIxMWUyZDExIiwidHlwZSI6ImFwaV90b2tlbiIsIm5hbWUiOiJhdHRhIiwiaXNfY3VzdG9tIjp0cnVlfQ.rTNgT-WJs0qkR3vb45Rt1QLhxo1Bv13kY4_tEElpfNY"   # keep your key

def get_api_label(image_path):
    """Send image to EdenAI Vision API and get correct object label with fallback providers."""
    with open(image_path, "rb") as f:
        img64 = base64.b64encode(f.read()).decode("utf-8")

    url = "https://api.edenai.run/v2/image/object_detection"

    payload = {
        "providers": "microsoft,amazon_rekognition_object,google,amazon",
        "file": img64,
    }

    headers = {
        "Authorization": f"Bearer {EDEN_API_KEY}"
    }

    try:
        response = requests.post(url, json=payload, headers=headers).json()

        # ----------- BEST PROVIDER ORDER -----------
        provider_order = [
            "microsoft",
            "amazon_rekognition_object",
            "google",
            "amazon"
        ]

        for provider in provider_order:
            if provider in response and "items" in response[provider]:
                items = response[provider]["items"]
                if items and len(items) > 0:
                    obj = items[0]
                    return obj["label"], float(obj["confidence"])

        # If no provider returns objects
        return "Unknown", 0.0

    except Exception as e:
        print("API error:", e)
        return "API Error", 0.0
