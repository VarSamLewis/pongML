import { useState, useEffect } from "react";
import { Login } from "./components/Login";
import { PongGame } from "./components/PongGame";
import "./index.css";

interface User {
  id: string;
  username: string;
  email: string;
}

export function App() {
  const [user, setUser] = useState<User | null>(null);
  const [token, setToken] = useState<string | null>(null);
  const [loading, setLoading] = useState(true);

  useEffect(() => {
    const storedToken = localStorage.getItem("token");
    const storedUser = localStorage.getItem("user");

    if (storedToken && storedUser) {
      setToken(storedToken);
      setUser(JSON.parse(storedUser));
    }
    setLoading(false);
  }, []);

  const handleLogin = (newToken: string, newUser: User) => {
    setToken(newToken);
    setUser(newUser);
  };

  const handleLogout = () => {
    localStorage.removeItem("token");
    localStorage.removeItem("user");
    setToken(null);
    setUser(null);
  };

  if (loading) {
    return (
      <div className="min-h-screen bg-gradient-to-b from-[#0a0a0a] to-[#1a1a1a] flex items-center justify-center">
        <div className="text-[#fbf0df]">Loading...</div>
      </div>
    );
  }

  if (!user || !token) {
    return (
      <div className="min-h-screen bg-gradient-to-b from-[#0a0a0a] to-[#1a1a1a] flex items-center justify-center">
        <Login onLogin={handleLogin} />
      </div>
    );
  }

  return (
    <div className="min-h-screen bg-gradient-to-b from-[#0a0a0a] to-[#1a1a1a] flex flex-col items-center justify-center">
      <div className="absolute top-4 right-4 flex items-center gap-4">
        <span className="text-[#fbf0df80] text-sm">{user.username}</span>
        <button
          onClick={handleLogout}
          className="text-[#f3d5a3] text-sm hover:underline"
        >
          Logout
        </button>
      </div>
      <PongGame />
    </div>
  );
}

export default App;
