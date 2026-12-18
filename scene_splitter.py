import os
from dotenv import load_dotenv
from google import genai
from google.genai import types
from pydantic import BaseModel

load_dotenv()
client = genai.Client(api_key=os.environ["GEMINI_API_KEY"])
MODEL = "gemini-3.5-flash-lite"


# The blueprint: what every scene must contain
class Scene(BaseModel):
    scene_number: int
    setting: str
    characters: list[str]
    mood: str
    narration: str


story = """
A lonely lighthouse keeper finds a glowing bottle washed ashore.
Inside is a map to a hidden island. He rows out through a storm,
reaches the island at dawn, and discovers a garden of silver trees.
"""

try:
    resp = client.models.generate_content(
        model=MODEL,
        contents=f"Split this story into 3-5 cinemṇatic scenes:\n{story}",
        config=types.GenerateContentConfig(
            response_mime_type="application/json",
            response_schema=list[Scene],
        ),
    )
    scenes = resp.parsed  # a list of Scene objects, not plain text
    for s in scenes:
        print(f"Scene {s.scene_number}: {s.setting} ({s.mood})")
        print("  Characters:", ", ".join(s.characters))
        print("  Narration:", s.narration)
except Exception as e:
    print("Request failed:", e)