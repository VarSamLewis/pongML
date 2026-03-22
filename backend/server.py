from fastapi import FastAPI, Depends, HTTPException, status
from fastapi.middleware.cors import CORSMiddleware
from fastapi.security import OAuth2PasswordBearer, OAuth2PasswordRequestForm
from pydantic import BaseModel
from typing import Optional
import os
import logging
import uuid
import psycopg2
from psycopg2.extras import register_uuid
import hashlib
import secrets
import time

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
    allow_methods=["POST", "GET", "OPTIONS"],
    allow_headers=["*"],
)

SECRET_KEY = os.getenv("SECRET_KEY", secrets.token_hex(32))
TOKEN_EXPIRE_SECONDS = 60 * 60 * 24 * 7  # 7 days

oauth2_scheme = OAuth2PasswordBearer(tokenUrl="/api/auth/login")


class User(BaseModel):
    id: str
    username: str
    email: str
    created_at: str


class UserCreate(BaseModel):
    username: str
    email: str
    password: str


class Token(BaseModel):
    access_token: str
    token_type: str
    user: User


def hash_password(password: str) -> str:
    return hashlib.sha256((password + SECRET_KEY).encode()).hexdigest()


def verify_password(password: str, hashed: str) -> bool:
    return hash_password(password) == hashed


def create_token(user_id: str, username: str) -> str:
    payload = f"{user_id}:{username}:{int(time.time())}:{SECRET_KEY}"
    return hashlib.sha256(payload.encode()).hexdigest()


def init_db():
    conn = psycopg2.connect(
        dbname=DB_NAME, user=DB_USER, password=DB_PASSWORD, host=DB_HOST, port=DB_PORT
    )
    cursor = conn.cursor()
    cursor.execute("""
        CREATE TABLE IF NOT EXISTS users (
            id UUID PRIMARY KEY,
            username VARCHAR(50) UNIQUE NOT NULL,
            email VARCHAR(255) UNIQUE NOT NULL,
            password_hash VARCHAR(64) NOT NULL,
            created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
        )
    """)
    conn.commit()
    cursor.close()
    conn.close()


@app.on_event("startup")
async def startup():
    init_db()


@app.post("/api/auth/register", response_model=Token)
async def register(user_data: UserCreate):
    conn = psycopg2.connect(
        dbname=DB_NAME, user=DB_USER, password=DB_PASSWORD, host=DB_HOST, port=DB_PORT
    )
    cursor = conn.cursor()

    user_id = str(uuid.uuid4())
    password_hash = hash_password(user_data.password)

    try:
        cursor.execute(
            """INSERT INTO users (id, username, email, password_hash)
               VALUES (%s, %s, %s, %s)""",
            (user_id, user_data.username, user_data.email, password_hash),
        )
        conn.commit()
    except Exception as e:
        cursor.close()
        conn.close()
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Username or email already exists",
        )

    token = create_token(user_id, user_data.username)

    cursor.close()
    conn.close()

    return Token(
        access_token=token,
        token_type="bearer",
        user=User(
            id=user_id,
            username=user_data.username,
            email=user_data.email,
            created_at="",
        ),
    )


@app.post("/api/auth/login", response_model=Token)
async def login(form_data: OAuth2PasswordRequestForm = Depends()):
    conn = psycopg2.connect(
        dbname=DB_NAME, user=DB_USER, password=DB_PASSWORD, host=DB_HOST, port=DB_PORT
    )
    cursor = conn.cursor()

    cursor.execute(
        "SELECT id, username, email, password_hash FROM users WHERE username = %s",
        (form_data.username,),
    )
    row = cursor.fetchone()

    cursor.close()
    conn.close()

    if not row:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Incorrect username or password",
        )

    user_id, username, email, password_hash = row

    if not verify_password(form_data.password, password_hash):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Incorrect username or password",
        )

    token = create_token(user_id, username)

    return Token(
        access_token=token,
        token_type="bearer",
        user=User(id=user_id, username=username, email=email, created_at=""),
    )


@app.get("/api/auth/me", response_model=User)
async def get_current_user(token: str = Depends(oauth2_scheme)):
    conn = psycopg2.connect(
        dbname=DB_NAME, user=DB_USER, password=DB_PASSWORD, host=DB_HOST, port=DB_PORT
    )
    cursor = conn.cursor()

    cursor.execute(
        "SELECT id, username, email, created_at FROM users WHERE id = %s",
        (token.split(":")[0],),
    )
    row = cursor.fetchone()

    cursor.close()
    conn.close()

    if not row:
        raise HTTPException(status_code=401, detail="Invalid token")

    return User(id=row[0], username=row[1], email=row[2], created_at=str(row[3]))


# Existing game data endpoint (unchanged)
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
    frames: list[FrameData]
    date: str


@app.post("/api/game-data")
async def receive_game_data(
    data: GameDataSubmission, token: str = Depends(oauth2_scheme)
):
    user_id = token.split(":")[0]

    conn = psycopg2.connect(
        dbname=DB_NAME, user=DB_USER, password=DB_PASSWORD, host=DB_HOST, port=DB_PORT
    )
    register_uuid()
    cursor = conn.cursor()

    last_frame = None
    for frame in data.frames:
        last_frame = frame
        try:
            cursor.execute(
                """INSERT INTO game_data (date, game_id, winner, ball_x, ball_y, agent_y1, agent_y2, opp_y1, opp_y2, user_id)
                   VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s)""",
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
                    user_id,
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
