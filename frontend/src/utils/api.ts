import { FrameData, GameDataSubmission } from '../game/types';

const BACKEND_URL = 'http://localhost:3001';

function getToken(): string | null {
  return localStorage.getItem('token');
}

export async function submitGameData(
  frames: FrameData[],
  date: string
): Promise<void> {
  const token = getToken();
  if (!token) {
    throw new Error('Not authenticated');
  }

  const data: GameDataSubmission = {
    frames,
    date,
  };

  const response = await fetch(`${BACKEND_URL}/api/game-data`, {
    method: 'POST',
    headers: {
      'Content-Type': 'application/json',
      'Authorization': `Bearer ${token}`,
    },
    body: JSON.stringify(data),
  });

  if (!response.ok) {
    const errorText = await response.text();
    throw new Error(`Failed to submit game data: ${response.status} ${errorText}`);
  }

  const result = await response.json();
  console.log('Game data submitted successfully:', result);
}
