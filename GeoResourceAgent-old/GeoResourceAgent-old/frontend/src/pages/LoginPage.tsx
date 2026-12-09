import { useState } from "react";
import { useUser } from "../context/UserContext";
import { registerUser } from "../api/users";

type Mode = "login" | "register";

function LoginPage() {
  const { login } = useUser();
  const [mode, setMode] = useState<Mode>("login");
  const [email, setEmail] = useState("");
  const [password, setPassword] = useState("");
  const [loading, setLoading] = useState(false);
  const [err, setErr] = useState("");

  async function handleSubmit(e: React.FormEvent) {
    e.preventDefault();
    setLoading(true);
    setErr("");
    try {
      if (mode === "login") {
        await login({ email, password });
      } else {
        await registerUser({ email, password });
        await login({ email, password });
      }
    } catch (error: unknown) {
      const msg = error instanceof Error ? error.message : "Something went wrong";
      setErr(msg);
    } finally {
      setLoading(false);
    }
  }

  return (
    <div className="flex h-screen w-screen items-center justify-center bg-gray-50">
      <div className="w-full max-w-sm">
        <div className="mb-8 text-center">
          <h1 className="text-2xl font-bold text-gray-900">GeoResourceAgent</h1>
          <p className="mt-1 text-sm text-gray-500">
            {mode === "login" ? "Sign in to your account" : "Create a new account"}
          </p>
        </div>

        <form
          onSubmit={handleSubmit}
          className="rounded-2xl border border-gray-200 bg-white p-8 shadow-sm flex flex-col gap-4"
        >
          <h2 className="text-lg font-semibold text-gray-800">
            {mode === "login" ? "Login" : "Register"}
          </h2>

          <div className="flex flex-col gap-1">
            <label className="text-sm font-medium text-gray-700" htmlFor="email">
              Email
            </label>
            <input
              id="email"
              type="email"
              className="rounded-lg border border-gray-300 px-3 py-2 text-sm focus:border-blue-500 focus:outline-none focus:ring-1 focus:ring-blue-500"
              placeholder="you@example.com"
              value={email}
              onChange={(e) => setEmail(e.target.value)}
              required
              autoFocus
              disabled={loading}
            />
          </div>

          <div className="flex flex-col gap-1">
            <label className="text-sm font-medium text-gray-700" htmlFor="password">
              Password
            </label>
            <input
              id="password"
              type="password"
              className="rounded-lg border border-gray-300 px-3 py-2 text-sm focus:border-blue-500 focus:outline-none focus:ring-1 focus:ring-blue-500"
              placeholder="••••••••"
              value={password}
              onChange={(e) => setPassword(e.target.value)}
              required
              disabled={loading}
            />
          </div>

          {err && (
            <div className="rounded-lg bg-red-50 px-3 py-2 text-sm text-red-600 border border-red-200">
              {err}
            </div>
          )}

          <button
            type="submit"
            className="mt-1 w-full rounded-lg bg-blue-600 py-2 text-sm font-medium text-white transition hover:bg-blue-700 disabled:cursor-not-allowed disabled:opacity-50"
            disabled={loading}
          >
            {loading
              ? mode === "login" ? "Signing in..." : "Creating account..."
              : mode === "login" ? "Sign in" : "Create account"}
          </button>

          <button
            type="button"
            className="text-center text-sm text-blue-600 hover:underline"
            onClick={() => {
              setMode(mode === "login" ? "register" : "login");
              setErr("");
            }}
            disabled={loading}
          >
            {mode === "login"
              ? "No account? Register"
              : "Already have an account? Sign in"}
          </button>
        </form>
      </div>
    </div>
  );
}

export default LoginPage;
