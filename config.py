import os
from dotenv import load_dotenv

load_dotenv()

GROQ_API_KEY = os.getenv("GROQ_API_KEY")
GROQ_BASE_URL = "https://api.groq.com/openai/v1"
GROQ_MODEL = "llama-3.3-70b-versatile"
KNOWN_USERS="Aayush, Ashish"

if not GROQ_API_KEY:
    raise ValueError("GROQ_API_KEY not set")
