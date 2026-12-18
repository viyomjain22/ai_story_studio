import os
from google import genai
from dotenv import load_dotenv
load_dotenv()
client=genai.Client(api_key=os.environ["GEMINI_API_KEY"])
resp=client.models.generate_content(model="gemini-3.5-flash-lite",contents="Summarize the story of Cinderella in 3 sentences.",
)
print(resp.text)