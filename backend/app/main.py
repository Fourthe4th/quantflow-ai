from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from app.api.routes import router
from app.database.db import init_db
from app.monitoring.logger import get_logger

logger = get_logger(__name__)

app = FastAPI(
    title="QuantFlow AI",
    description="BTC trading research, backtesting, ML signal, and paper-trading platform.",
    version="1.0.0",
)

# Wide-open local dev CORS.
# This is intentional for local VS Code/Docker debugging.
app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://localhost:5173",
        "http://127.0.0.1:5173",
        "http://localhost:3000",
        "http://127.0.0.1:3000",
    ],
    allow_origin_regex=r"http://(localhost|127\.0\.0\.1):\d+",
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.on_event("startup")
def startup():
    try:
        init_db()
        logger.info("Database initialized")
    except Exception as exc:
        logger.error(f"Database init failed: {exc}")


app.include_router(router)
