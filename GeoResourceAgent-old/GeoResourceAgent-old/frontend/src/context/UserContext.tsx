import React, { createContext, useContext, useEffect, useState } from "react";

import { loginUser, fetchMe } from "../api/users";

type UserInfo = { id: number; email: string; full_name?: string } | null;

type UserContextType = {
  user: UserInfo;
  token: string | null;
  isAuthenticated: boolean;
  hydrated: boolean;
  login: (credentials: { email: string; password: string }) => Promise<void>;
  logout: () => void;
  setUser: React.Dispatch<React.SetStateAction<UserInfo>>;
  setToken: React.Dispatch<React.SetStateAction<string | null>>;
};

const UserContext = createContext<UserContextType | null>(null);

export function useUser(): UserContextType {
  const ctx = useContext(UserContext);
  if (!ctx) throw new Error("useUser must be used within UserProvider");
  return ctx;
}

export function UserProvider({ children }: { children: React.ReactNode }) {
  const [user, setUser] = useState<UserInfo>(null);
  const [token, setToken] = useState<string | null>(null);
  const [hydrated, setHydrated] = useState(false);

  // Restore session from localStorage, but verify the token is still valid
  useEffect(() => {
    const storedToken = localStorage.getItem("access_token");
    if (!storedToken) {
      setHydrated(true);
      return;
    }
    fetchMe(storedToken)
      .then((userInfo) => {
        setToken(storedToken);
        setUser(userInfo);
      })
      .catch(() => {
        localStorage.removeItem("access_token");
        localStorage.removeItem("user");
      })
      .finally(() => setHydrated(true));
  }, []);


  async function login({ email, password }: { email: string; password: string }) {
    const { access_token } = await loginUser({ email, password });
    setToken(access_token);

    const userInfo = await fetchMe(access_token);
    setUser(userInfo);

    localStorage.setItem("access_token", access_token);
    localStorage.setItem("user", JSON.stringify(userInfo));
  }

  function logout() {
    setUser(null);
    setToken(null);
    localStorage.removeItem("access_token");
    localStorage.removeItem("user");
  }

  const isAuthenticated = !!token && !!user;

  return (
    <UserContext.Provider value={{
      user,
      token,
      isAuthenticated,
      hydrated,
      login,
      logout,
      setUser,
      setToken,
    }}>
      {children}
    </UserContext.Provider>
  );
}