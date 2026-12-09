import { API_URL } from "./client";
export { API_URL };

export async function fetchConversationsList(token: string | null) {
  const res = await fetch(`${API_URL}/api/v1/conversations/`, {
    headers: token ? { Authorization: `Bearer ${token}` } : {},
  });
  if (!res.ok) throw new Error("Network error");
  return res.json();
}

export async function fetchRunningTablesList(token: string | null, conversationId: number | null) {
  const res = await fetch(`${API_URL}/api/v1/conversations/${conversationId}/running-tables/test`, {
    headers: token ? { Authorization: `Bearer ${token}` } : {},
  });
  if (!res.ok) throw new Error("Network error");
  return res.json();
}

export async function fetchMessagesList(token: string | null, conversationId: number) {
  const res = await fetch(`${API_URL}/api/v1/conversations/${conversationId}/messages/`, {
    headers: token ? { Authorization: `Bearer ${token}` } : {},
  });
  if (!res.ok) throw new Error("Network error");
  return res.json();
}

export async function sendMessage(token: string | null, conversationId: number, content: string, attachmentPath?: string | null) {
  const body: { conversation_id: number; content: string; attachment_path?: string } = {
    conversation_id: conversationId,
    content,
  };
  if (attachmentPath) {
    body.attachment_path = attachmentPath;
  }
  const res = await fetch(`${API_URL}/api/v1/conversations/${conversationId}/messages/`, {
    method: "POST",
    headers: {
      "Content-Type": "application/json",
      ...(token ? { Authorization: `Bearer ${token}` } : {}),
    },
    body: JSON.stringify(body),
  });
  if (!res.ok) {
    let errMsg = "Failed to send message";
    try {
      const data = await res.json();
      errMsg = data.detail || errMsg;
    } catch {}
    throw new Error(errMsg);
  }
  return res.json(); // { MessageResponse }
}

export type StreamCallbacks = {
  onChunk: (content: string) => void;
  onDone: (message: { id: number; content: string; type: string; created_at: string }) => void;
  onError: (error: Error) => void;
  onThinking?: (content: string) => void;
};

/**
 * Send a message and consume the agent reply as SSE stream.
 * Calls onChunk for each token, onDone with the final message, or onError.
 */
export async function sendMessageStream(
  token: string,
  conversationId: number,
  content: string,
  callbacks: StreamCallbacks,
  attachmentPaths?: string[]
): Promise<void> {
  const body: { conversation_id: number; content: string; attachment_paths?: string[] } = {
    conversation_id: conversationId,
    content,
  };
  if (attachmentPaths && attachmentPaths.length > 0) {
    body.attachment_paths = attachmentPaths;
  }
  const res = await fetch(`${API_URL}/api/v1/conversations/${conversationId}/messages/stream`, {
    method: "POST",
    headers: {
      "Content-Type": "application/json",
      ...(token ? { Authorization: `Bearer ${token}` } : {}),
    },
    body: JSON.stringify(body),
  });
  if (!res.ok) {
    let errMsg = "Failed to start stream";
    try {
      const data = await res.json();
      errMsg = data.detail || errMsg;
    } catch {}
    callbacks.onError(new Error(errMsg));
    return;
  }
  const reader = res.body?.getReader();
  if (!reader) {
    callbacks.onError(new Error("No response body"));
    return;
  }
  const decoder = new TextDecoder();
  let buffer = "";
  try {
    while (true) {
      const { done, value } = await reader.read();
      if (done) break;
      buffer += decoder.decode(value, { stream: true });
      const events = buffer.split("\n\n");
      buffer = events.pop() ?? "";
      for (const event of events) {
        const line = event.split("\n").find((l) => l.startsWith("data: "));
        if (!line) continue;
        const raw = line.slice(6).trim();
        if (!raw) continue;
        try {
          const data = JSON.parse(raw);
          if (data.type === "token" && data.content != null) {
            callbacks.onChunk(data.content);
          } else if (data.type === "thinking" && data.content != null) {
            callbacks.onThinking?.(data.content);
          } else if (data.type === "done") {
            callbacks.onDone({
              id: data.message_id,
              content: data.content ?? "",
              type: "agent",
              created_at: data.created_at ?? new Date().toISOString(),
            });
          } else if (data.type === "error") {
            callbacks.onError(new Error(data.content ?? "Stream error"));
          }
        } catch {
          // ignore parse errors for partial chunks
        }
      }
    }
  } catch (err) {
    callbacks.onError(err instanceof Error ? err : new Error(String(err)));
  }
}

export async function createConversation(token: string | null, title: string) {
  const res = await fetch(`${API_URL}/api/v1/conversations/`, {
    method: "POST",
    headers: {
      "Content-Type": "application/json",
      ...(token ? { Authorization: `Bearer ${token}` } : {}),
    },
    body: JSON.stringify({
      "title": title,
    }),
  });
  if (!res.ok) {
    let errMsg = "Failed to create conversation";
    try {
      const data = await res.json();
      errMsg = data.detail || errMsg;
    } catch {}
    throw new Error(errMsg);
  }
  return res.json(); // { ConversationResponse }
}

export async function deleteConversation(token: string, conversationId: number): Promise<void> {
  const res = await fetch(`${API_URL}/api/v1/conversations/${conversationId}`, {
    method: "DELETE",
    headers: token ? { Authorization: `Bearer ${token}` } : {},
  });
  if (!res.ok) {
    let errMsg = "Failed to delete conversation";
    try {
      const data = await res.json();
      errMsg = data.detail || errMsg;
    } catch {}
    throw new Error(errMsg);
  }
}

export async function updateConversation(token: string | null, conversationId: number, payload: { title?: string }) {
  const res = await fetch(`${API_URL}/api/v1/conversations/${conversationId}`, {
    method: "PATCH",
    headers: {
      "Content-Type": "application/json",
      ...(token ? { Authorization: `Bearer ${token}` } : {}),
    },
    body: JSON.stringify(payload),
  });
  if (!res.ok) {
    let errMsg = "Failed to update conversation";
    try {
      const data = await res.json();
      errMsg = data.detail || errMsg;
    } catch {}
    throw new Error(errMsg);
  }
  return res.json();
}