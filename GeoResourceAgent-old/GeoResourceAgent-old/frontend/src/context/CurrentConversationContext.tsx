import { createContext, useContext, useState, useCallback, ReactNode } from "react";

type Message = {
  id: number;
  name?: string;
  type: string;
  content: string;
};

type CurrentConversationContextType = {
  conversationName: string | null;
  setConversationName: (name: string | null) => void;
  conversationId: number | null;
  setConversationId: (id: number | null) => void;
  messages: Message[];
  setMessages: (msgs: Message[] | ((prev: Message[]) => Message[])) => void;
  // Streaming: show pending user message and live agent content
  pendingUserContent: string | null;
  setPendingUserContent: (s: string | null) => void;
  /** Filenames for attachments on the pending user bubble (while streaming; server message has path tags after refresh). */
  pendingUserAttachments: { filename: string }[] | null;
  setPendingUserAttachments: (a: { filename: string }[] | null) => void;
  streamingContent: string;
  setStreamingContent: (s: string | ((prev: string) => string)) => void;
  isStreaming: boolean;
  setStreaming: (b: boolean) => void;
  // Thinking content streamed while agent is reasoning (cleared on done/error)
  thinkingContent: string;
  setThinkingContent: (s: string | ((prev: string) => string)) => void;
  // Persisted thinking after streaming ends — shown collapsed above the final agent message
  doneThinkingContent: string;
  setDoneThinkingContent: (s: string) => void;
  doneThinkingSeconds: number | null;
  setDoneThinkingSeconds: (n: number | null) => void;
  refreshMessagesTrigger: number;
  triggerRefreshMessages: () => void;
  refreshConversationListTrigger: number;
  triggerRefreshConversationList: () => void;
};

const CurrentConversationContext = createContext<CurrentConversationContextType | undefined>(undefined);

export function useCurrentConversation() {
  const ctx = useContext(CurrentConversationContext);
  if (!ctx) throw new Error("useCurrentConversation must be used within Provider");
  return ctx;
}

export function CurrentConversationProvider({ children }: { children: ReactNode }) {
  const [conversationId, setConversationId] = useState<number | null>(null);
  const [conversationName, setConversationName] = useState<string | null>(null);
  const [messages, setMessages] = useState<Message[]>([]);
  const [pendingUserContent, setPendingUserContent] = useState<string | null>(null);
  const [pendingUserAttachments, setPendingUserAttachments] = useState<{ filename: string }[] | null>(null);
  const [streamingContent, setStreamingContent] = useState("");
  const [isStreaming, setStreaming] = useState(false);
  const [thinkingContent, setThinkingContent] = useState("");
  const [doneThinkingContent, setDoneThinkingContent] = useState("");
  const [doneThinkingSeconds, setDoneThinkingSeconds] = useState<number | null>(null);
  const [refreshMessagesTrigger, setRefreshMessagesTrigger] = useState(0);
  const triggerRefreshMessages = useCallback(() => {
    setRefreshMessagesTrigger((t) => t + 1);
  }, []);
  const [refreshConversationListTrigger, setRefreshConversationListTrigger] = useState(0);
  const triggerRefreshConversationList = useCallback(() => {
    setRefreshConversationListTrigger((t) => t + 1);
  }, []);

  return (
    <CurrentConversationContext.Provider value={{
      conversationId,
      setConversationId,
      conversationName,
      setConversationName,
      messages,
      setMessages,
      pendingUserContent,
      setPendingUserContent,
      pendingUserAttachments,
      setPendingUserAttachments,
      streamingContent,
      setStreamingContent,
      isStreaming,
      setStreaming,
      thinkingContent,
      setThinkingContent,
      doneThinkingContent,
      setDoneThinkingContent,
      doneThinkingSeconds,
      setDoneThinkingSeconds,
      refreshMessagesTrigger,
      triggerRefreshMessages,
      refreshConversationListTrigger,
      triggerRefreshConversationList,
    }}>
      {children}
    </CurrentConversationContext.Provider>
  );
}
