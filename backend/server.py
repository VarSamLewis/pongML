from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
import psycopg2
from psycopg2.extras import register_uuid
from pydantic import BaseModel
from typing import List
import os
import logging
import uuid

DB_HOST = os.getenv("DB_HOST", "localhost")
DB_PORT = os.getenv("DB_PORT", "5432")
DB_NAME = os.getenv("DB_NAME", "pongML_db")
DB_USER = os.getenv("DB_USER", "postgres")
DB_PASSWORD = os.getenv("DB_PASSWORD", "postgres")

logging.basicConfig(
    level=logging.DEBUG, format="%(asctime)s - %(levelname)s - %(message)s"
)
logger = logging.getLogger(__name__)

app = FastAPI()

app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:3000"],
    allow_methods=["POST"],
    allow_headers=["*"],
)


class FrameData(BaseModel):
    game_id: uuid.UUID
    winner: str
    ball_x: float
    ball_y: float
    agent_y1: float
    agent_y2: float
    opp_y1: float
    opp_y2: float


class GameDataSubmission(BaseModel):
    frames: List[FrameData]
    date: str


@app.post("/api/game-data")
async def recieve_game_data(data: GameDataSubmission):
    conn = psycopg2.connect(
        dbname=DB_NAME, user=DB_USER, password=DB_PASSWORD, host=DB_HOST, port=DB_PORT
    )
    # Register UUID adapter for psycopg2
    register_uuid()
    cursor = conn.cursor()

    last_frame = None
    for frame in data.frames:
        last_frame = frame
        try:
            cursor.execute(
                """
                INSERT INTO game_data (date, game_id, winner, ball_x, ball_y, agent_y1, agent_y2, opp_y1, opp_y2)
                VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s)
            """,
                (
                    data.date,
                    frame.game_id,
                    frame.winner,
                    frame.ball_x,
                    frame.ball_y,
                    frame.agent_y1,
                    frame.agent_y2,
                    frame.opp_y1,
                    frame.opp_y2,
                ),
            )
        except Exception as e:
            logger.error(f"Frame not written: {e}")

    if last_frame:
        logger.info(f"{last_frame.game_id} Frames inserted into DB")
    conn.commit()
    cursor.close()
    conn.close()

    return {"success": True, "message": f"Inserted {len(data.frames)} frames"}
