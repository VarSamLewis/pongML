CREATE TABLE IF NOT EXISTS users (
    id UUID PRIMARY KEY,
    username VARCHAR(50) UNIQUE NOT NULL,
    email VARCHAR(255) UNIQUE NOT NULL,
    password_hash VARCHAR(64) NOT NULL,
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);

CREATE TABLE IF NOT EXISTS game_data (
    id SERIAL PRIMARY KEY,
    game_id TEXT,
    winner TEXT,
    date DATE,
    ball_x REAL,
    ball_y REAL,
    agent_y1 REAL,
    agent_y2 REAL,
    opp_y1 REAL,
    opp_y2 REAL,
    user_id UUID REFERENCES users(id)
);
