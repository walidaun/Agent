import { useEffect, useState, useRef, Fragment } from "react";
import { useUser } from "../../context/UserContext";
import { useCurrentConversation } from "../../context/CurrentConversationContext";

import ChatMessage from "./ChatMessage";
import ThinkingBox from "./ThinkingBox";

import { fetchMessagesList } from "../../api/conversations";


function MessageList() {
  const { token, isAuthenticated } = useUser();
  const {
    conversationId,
    setMessages,
    pendingUserContent,
    pendingUserAttachments,
    streamingContent,
    isStreaming,
    thinkingContent,
    doneThinkingContent,
    setDoneThinkingContent,
    doneThinkingSeconds,
    setDoneThinkingSeconds,
    refreshMessagesTrigger,
  } = useCurrentConversation();

  const [list, setList] = useState<{ id: number; type: string; content: string }[]>([]);
  const bottomRef = useRef<HTMLDivElement>(null);

  useEffect(() => {
    if (!isAuthenticated || conversationId == null) {
      setList([]);
      setMessages([]);
      setDoneThinkingContent("");
      setDoneThinkingSeconds(null);
      return;
    }
    fetchMessagesList(token, conversationId)
      .then((fetched) => {
        setList(fetched);
        setMessages(fetched);
      })
      .catch(console.error);
  }, [token, isAuthenticated, conversationId, refreshMessagesTrigger, setMessages, setDoneThinkingContent, setDoneThinkingSeconds]);

  const baseList = [
    ...list,
    ...(pendingUserContent
      ? [
          {
            id: "pending-user",
            type: "user",
            content: pendingUserContent,
            ...(pendingUserAttachments?.length
              ? { pendingAttachments: pendingUserAttachments }
              : {}),
          },
        ]
      : []),
  ];

  // Avoid duplicate "working" UI: skip the dots placeholder while ThinkingBox shows progress.
  // Still show the streaming bubble when there is answer text, or when there is no thinking stream.
  const hasThinking = Boolean(thinkingContent?.trim());
  const hasAnswerTokens = Boolean(streamingContent?.trim());
  const streamingItem =
    isStreaming && (hasAnswerTokens || !hasThinking)
      ? { id: "streaming", type: "agent", content: streamingContent || "..." }
      : null;

  useEffect(() => {
    bottomRef.current?.scrollIntoView({ behavior: "smooth" });
  }, [list, streamingContent, thinkingContent, doneThinkingContent]);

  return (
    <div className="h-full w-full bg-transparent max-w-6xl mt-20 mb-60">
      <div className="overflow-x-hidden">
        <ul>
          {baseList.map((item, idx) => (
            <Fragment key={item.id}>
              {/* Show collapsed "Thought for Xs" box just before the last agent message.
                  After streaming ends, doneThinkingContent is set and pendingUserContent
                  is cleared, so baseList === list and the last item is the new agent message. */}
              {doneThinkingContent &&
                idx === baseList.length - 1 &&
                item.type === "agent" && (
                  <ThinkingBox
                    content={doneThinkingContent}
                    isLive={false}
                    durationSeconds={doneThinkingSeconds}
                  />
                )}
              <ChatMessage item={item} />
            </Fragment>
          ))}
        </ul>
        {/* Live thinking box — auto-collapses when answer tokens arrive */}
        {isStreaming && thinkingContent && (
          <ThinkingBox
            content={thinkingContent}
            isLive={true}
            autoCollapse={hasAnswerTokens}
          />
        )}
        {streamingItem && <ChatMessage key={streamingItem.id} item={streamingItem} />}
      </div>
      <div ref={bottomRef} />
    </div>
  );
}


export default MessageList;