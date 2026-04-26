from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
import os
from openai import OpenAI
from dotenv import load_dotenv
from fastapi.middleware.cors import CORSMiddleware

load_dotenv()  # optional: loads XAI_API_KEY from .env

app = FastAPI(title="Simple Grok Proxy API")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # or restrict to your domain: ["https://yourdomain.com"]
    allow_methods=["POST", "OPTIONS"],
    allow_headers=["Content-Type"],
)

# Pydantic model for request body
class PromptRequest(BaseModel):
    prompt: str
    model: str = "grok-4"
    temperature: float = 0.7
    max_tokens: int = 1024

# Initialize xAI client (OpenAI compatible)
client = OpenAI(
    api_key=os.getenv("XAI_API_KEY"),
    base_url="https://api.x.ai/v1"
)

@app.post("/ask")
async def ask_grok(request: PromptRequest):
    print("Request received:")
    print(request)
    if not os.getenv("XAI_API_KEY"):
        raise HTTPException(status_code=500, detail="XAI_API_KEY environment variable is not set")

    try:
        response = client.chat.completions.create(
            model=request.model,
            messages=[
                {"role": "user", "content": request.prompt}
            ],
            temperature=request.temperature,
            max_tokens=request.max_tokens,
        )

        answer = response.choices[0].message.content

        return {
            "prompt": request.prompt,
            "answer": answer,
            "model": request.model,
            "usage": response.usage.model_dump() if response.usage else None
        }

    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error calling Grok API: {str(e)}")


# Optional: health check endpoint
@app.get("/")
async def root():
    return {"message": "Grok FastAPI proxy is running. POST to /ask with a prompt."}