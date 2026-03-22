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
    opp_y2 REAL
);
