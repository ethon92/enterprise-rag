from fastapi import FastAPI

app = FastAPI(
    title="Enterprise RAG",
    description="企業知識管理智慧助理",
    version="0.1.0"
)


@app.get("/")
def root():
    return {
        "message": "Enterprise RAG API",
        "status": "running"
    }


@app.get("/health")
def health():
    return {"status": "healthy"}