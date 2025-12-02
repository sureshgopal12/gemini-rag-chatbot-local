import os
from dotenv import load_dotenv
from google import genai

load_dotenv()
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")

client = genai.Client(api_key=GEMINI_API_KEY)

print("Fetching available models...")

# Simpler loop that won't crash
try:
    for m in client.models.list():
        # We only care about models that contain "flash"
        if "flash" in m.name:
            print(f"✅ Found: {m.name}")
except Exception as e:
    print(f"Error: {e}")