import { useState } from "react";

interface LoginProps {
  onLogin: (token: string, user: { id: string; username: string; email: string }) => void;
}

export function Login({ onLogin }: LoginProps) {
  const [isRegister, setIsRegister] = useState(false);
  const [username, setUsername] = useState("");
  const [email, setEmail] = useState("");
  const [password, setPassword] = useState("");
  const [error, setError] = useState("");
  const [loading, setLoading] = useState(false);

  const handleSubmit = async (e: React.FormEvent) => {
    e.preventDefault();
    setError("");
    setLoading(true);

    try {
      const endpoint = isRegister ? "/api/auth/register" : "/api/auth/login";
      const body = isRegister
        ? { username, email, password }
        : { username, password };

      const response = await fetch(`http://localhost:3001${endpoint}`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(body),
      });

      const data = await response.json();

      if (!response.ok) {
        throw new Error(data.detail || "Something went wrong");
      }

      localStorage.setItem("token", data.access_token);
      localStorage.setItem("user", JSON.stringify(data.user));
      onLogin(data.access_token, data.user);
    } catch (err) {
      setError(err instanceof Error ? err.message : "Something went wrong");
    } finally {
      setLoading(false);
    }
  };

  return (
    <div className="w-full max-w-md p-8 bg-[#1a1a1a] rounded-xl border-2 border-[#fbf0df]">
      <h1 className="text-3xl font-bold text-[#fbf0df] text-center mb-6">
        {isRegister ? "Create Account" : "Welcome Back"}
      </h1>

      <form onSubmit={handleSubmit} className="space-y-4">
        {isRegister && (
          <div>
            <label className="block text-[#fbf0df] mb-1 text-sm">Email</label>
            <input
              type="email"
              value={email}
              onChange={(e) => setEmail(e.target.value)}
              className="w-full px-4 py-2 bg-[#0a0a0a] border border-[#fbf0df40] rounded-lg text-[#fbf0df] focus:border-[#fbf0df] outline-none"
              required
            />
          </div>
        )}

        <div>
          <label className="block text-[#fbf0df] mb-1 text-sm">Username</label>
          <input
            type="text"
            value={username}
            onChange={(e) => setUsername(e.target.value)}
            className="w-full px-4 py-2 bg-[#0a0a0a] border border-[#fbf0df40] rounded-lg text-[#fbf0df] focus:border-[#fbf0df] outline-none"
            required
          />
        </div>

        <div>
          <label className="block text-[#fbf0df] mb-1 text-sm">Password</label>
          <input
            type="password"
            value={password}
            onChange={(e) => setPassword(e.target.value)}
            className="w-full px-4 py-2 bg-[#0a0a0a] border border-[#fbf0df40] rounded-lg text-[#fbf0df] focus:border-[#fbf0df] outline-none"
            required
          />
        </div>

        {error && (
          <p className="text-red-400 text-sm text-center">{error}</p>
        )}

        <button
          type="submit"
          disabled={loading}
          className="w-full py-3 bg-[#fbf0df] text-[#1a1a1a] font-bold rounded-lg hover:bg-[#f3d5a3] transition-colors disabled:opacity-50"
        >
          {loading ? "Loading..." : isRegister ? "Create Account" : "Sign In"}
        </button>
      </form>

      <p className="mt-4 text-center text-[#fbf0df80] text-sm">
        {isRegister ? "Already have an account?" : "Don't have an account?"}{" "}
        <button
          onClick={() => setIsRegister(!isRegister)}
          className="text-[#f3d5a3] hover:underline"
        >
          {isRegister ? "Sign In" : "Create one"}
        </button>
      </p>
    </div>
  );
}
