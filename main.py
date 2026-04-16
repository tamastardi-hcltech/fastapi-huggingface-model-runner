from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException, Query
from transformers import pipeline

text_generation_pipeline = None


@asynccontextmanager
async def lifespan(app: FastAPI):
    global text_generation_pipeline
    text_generation_pipeline = pipeline(
        task="text-generation",
        model="Qwen/Qwen3.5-0.8B",
    )
    yield


app = FastAPI(lifespan=lifespan)


@app.get("/generate")
async def generate(text: str = Query(..., min_length=1)):
    if text_generation_pipeline is None:
        raise HTTPException(status_code=503, detail="Pipeline is not initialized.")

    output = text_generation_pipeline(text)
    return {"input": text, "output": output}
