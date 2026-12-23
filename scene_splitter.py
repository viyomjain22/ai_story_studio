import os
import json  # NEW: for saving the plan to a file
from dotenv import load_dotenv
from google import genai
from google.genai import types
from pydantic import BaseModel, Field  # NEW: Field lets us describe each field

load_dotenv()
client = genai.Client(api_key=os.environ["GEMINI_API_KEY"])
MODEL = "gemini-3.5-flash-lite"


class Character(BaseModel):
    name: str
    appearance: str = Field(description="Fixed look: age, build, hair, clothes, distinctive features")
    short_look: str = Field(description="Max 10 words, e.g. 'old man, white beard, grey flat cap'")


class Scene(BaseModel):
    scene_number: int
    setting: str
    characters: list[str]
    mood: str
    narration: str
    visual_prompt: str = Field(description="Max 35 words, in order: the character's short_look copied exactly, the main action, the key object (say 'a single ...' if there is only one), the setting and time of day, the shot type. No style words.")
    motion_prompt: str = Field(description="What moves in this 5-second clip: camera movement and subject action")


class StoryPlan(BaseModel):
    characters: list[Character]
    scenes: list[Scene]


story = """
A lonely lighthouse keeper finds a glowing bottle washed ashore.
Inside is a map to a hidden island. He rows out through a storm,
reaches the island at dawn, and discovers a garden of silver trees.
"""

# CHANGED: a detailed prompt instead of one short line
prompt = f"""For each scene, write a visual_prompt of at most 45 words, in this order:
1) the character's short_look (copied exactly), 2) the main action,
3) the key object (use "a single ..." only for one lone object; for groups name the whole thing),
4) the setting and time of day, 5) lighting and weather in strong visual words
(e.g. "violent storm at night, heavy rain, lightning" or "warm golden dawn light, glowing"),
6) the shot type and where the character faces (e.g. "three-quarter view, face visible").

Story:
{story}"""

try:
    resp = client.models.generate_content(
        model=MODEL,
        contents=prompt,  # CHANGED: uses the prompt above (also fixes the typo)
        config=types.GenerateContentConfig(
            response_mime_type="application/json",
            response_schema=StoryPlan,  # CHANGED: StoryPlan instead of list[Scene]
        ),
    )
    plan = resp.parsed  # CHANGED: one StoryPlan object, not a list

    # NEW: print the characters
    print("Characters:")
    for c in plan.characters:
        print(f"  {c.name}: {c.appearance}")

    # CHANGED: loop over plan.scenes instead of scenes
    for s in plan.scenes:
        print(f"\nScene {s.scene_number}: {s.setting} ({s.mood})")
        print("  Characters:", ", ".join(s.characters))
        print("  Narration:", s.narration)
        print("  Visual prompt:", s.visual_prompt)

    # NEW: save everything to a file for the next pipeline steps
    with open("story_plan.json", "w", encoding="utf-8") as f:
        json.dump(plan.model_dump(), f, indent=2, ensure_ascii=False)
    print("\nSaved story_plan.json")

except Exception as e:
    print("Request failed:", e)