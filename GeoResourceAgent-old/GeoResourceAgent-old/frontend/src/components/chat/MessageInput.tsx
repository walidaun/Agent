import { useRef, useState } from "react";

import { sendMessageStream } from "../../api/conversations";
import { uploadFile } from "../../api/files";

import { useUser } from "../../context/UserContext";
import { useCurrentConversation } from "../../context/CurrentConversationContext";

const ALLOWED_EXTENSIONS = [".las", ".csv", ".txt", ".xlsx", ".xls"];

function fileKindLabel(filename: string): string {
  const name = filename.toLowerCase();
  if (name.endsWith(".las")) return "LAS file";
  if (name.endsWith(".xlsx") || name.endsWith(".xls")) return "Excel file";
  if (name.endsWith(".txt")) return "Text file";
  return "CSV file";
}

function MessageInput() {
  const { token } = useUser();
  const {
    conversationId,
    isStreaming,
    setPendingUserContent,
    setPendingUserAttachments,
    setStreamingContent,
    setStreaming,
    setThinkingContent,
    setDoneThinkingContent,
    setDoneThinkingSeconds,
    triggerRefreshMessages,
  } = useCurrentConversation();

  // Track accumulated thinking text and start time inside the closure
  const thinkingAccumRef = useRef("");
  const thinkingStartRef = useRef<number | null>(null);

  const [value, setValue] = useState("");
  const [uploadedFiles, setUploadedFiles] = useState<{ filename: string; path: string }[]>([]);
  const [uploading, setUploading] = useState(false);
  const inputRef = useRef<HTMLDivElement>(null);
  const fileInputRef = useRef<HTMLInputElement>(null);

  function handleInput(e: React.FormEvent<HTMLDivElement>) {
    setValue((e.target as HTMLDivElement).innerText);
  }

  function handleKeyDown(e: React.KeyboardEvent<HTMLDivElement>) {
    if (e.key === "Enter" && !e.shiftKey) {
      e.preventDefault();
      handleSend();
    }
  }

  async function handleFileSelect(e: React.ChangeEvent<HTMLInputElement>) {
    const files = Array.from(e.target.files ?? []);
    if (files.length === 0) return;

    const valid: File[] = [];
    for (const file of files) {
      const name = file.name.toLowerCase();
      if (ALLOWED_EXTENSIONS.some((ext) => name.endsWith(ext))) {
        valid.push(file);
      } else {
        alert(`Skipped "${file.name}": allowed types are ${ALLOWED_EXTENSIONS.join(", ")}.`);
      }
    }
    if (valid.length === 0) {
      if (fileInputRef.current) fileInputRef.current.value = "";
      return;
    }

    setUploading(true);
    try {
      for (const file of valid) {
        const response = await uploadFile(token!, file);
        setUploadedFiles((prev) => [...prev, { filename: response.filename, path: response.path }]);
      }
    } catch (err: unknown) {
      const msg = err instanceof Error ? err.message : String(err);
      alert(`Upload failed: ${msg}`);
    } finally {
      setUploading(false);
      if (fileInputRef.current) {
        fileInputRef.current.value = "";
      }
    }
  }

  function handleUploadClick() {
    fileInputRef.current?.click();
  }

  async function handleSend() {
    const trimmed = value.trim();
    if (!trimmed || conversationId == null || isStreaming) return;

    const attachmentPaths = uploadedFiles.map((f) => f.path);

    setPendingUserContent(trimmed);
    setPendingUserAttachments(
      uploadedFiles.length > 0 ? uploadedFiles.map((f) => ({ filename: f.filename })) : null
    );
    setStreamingContent("");
    setThinkingContent("");
    setDoneThinkingContent("");
    setDoneThinkingSeconds(null);
    thinkingAccumRef.current = "";
    thinkingStartRef.current = null;
    setStreaming(true);
    setValue("");
    if (inputRef.current) inputRef.current.innerText = "";
    setUploadedFiles([]);

    sendMessageStream(token!, conversationId, trimmed, {
      onChunk(chunk) {
        setStreamingContent((prev) => prev + chunk);
      },
      onThinking(content) {
        if (thinkingStartRef.current === null) thinkingStartRef.current = Date.now();
        thinkingAccumRef.current += content;
        setThinkingContent((prev) => prev + content);
      },
      onDone() {
        const secs = thinkingStartRef.current
          ? Math.round((Date.now() - thinkingStartRef.current) / 1000)
          : null;
        setDoneThinkingContent(thinkingAccumRef.current);
        setDoneThinkingSeconds(secs);
        thinkingAccumRef.current = "";
        thinkingStartRef.current = null;
        setStreaming(false);
        setPendingUserContent(null);
        setPendingUserAttachments(null);
        setThinkingContent("");
        triggerRefreshMessages();
        // Delay clearing streaming content so the refreshed message list
        // has time to load before the streaming bubble disappears (prevents jitter)
        setTimeout(() => setStreamingContent(""), 400);
      },
      onError(err) {
        thinkingAccumRef.current = "";
        thinkingStartRef.current = null;
        setStreaming(false);
        setPendingUserContent(null);
        setPendingUserAttachments(null);
        setStreamingContent("");
        setThinkingContent("");
        setDoneThinkingContent("");
        setDoneThinkingSeconds(null);
        alert(`Error: ${err.message}`);
      },
    }, attachmentPaths.length > 0 ? attachmentPaths : undefined);
  }

  return (
    <div className="flex h-full w-full flex-col max-w-6xl">
      <div className="w-full flex flex-col p-3 justify-center border rounded-2xl border-gray-300 bg-white">
        {uploadedFiles.length > 0 && (
          <div className="mb-2 flex w-full flex-row flex-wrap items-stretch gap-2.5">
            {uploadedFiles.map((file, idx) => (
              <div
                key={idx}
                className="flex max-w-full min-w-0 flex-shrink-0 items-center gap-2.5 rounded-xl border border-gray-200 bg-gray-50 px-3 py-2.5"
              >
                <div className="flex h-10 w-10 flex-shrink-0 items-center justify-center rounded-lg bg-blue-100">
                  <svg className="h-5 w-5 text-blue-600" fill="none" viewBox="0 0 24 24" stroke="currentColor" strokeWidth={2}>
                    <path strokeLinecap="round" strokeLinejoin="round" d="M9 12h6m-6 4h6m2 5H7a2 2 0 01-2-2V5a2 2 0 012-2h5.586a1 1 0 01.707.293l5.414 5.414a1 1 0 01.293.707V19a2 2 0 01-2 2z" />
                  </svg>
                </div>
                <div className="flex min-w-0 max-w-[min(280px,calc(100vw-8rem))] flex-col">
                  <span className="truncate text-sm font-medium text-gray-800">{file.filename}</span>
                  <span className="text-[11px] uppercase tracking-wide text-gray-400">
                    {fileKindLabel(file.filename)}
                  </span>
                </div>
                <button
                  type="button"
                  onClick={() => setUploadedFiles((prev) => prev.filter((_, i) => i !== idx))}
                  className="ml-0.5 flex-shrink-0 text-gray-400 transition hover:text-gray-600"
                  title="Remove file"
                >
                  <svg className="h-4 w-4" fill="none" viewBox="0 0 24 24" stroke="currentColor" strokeWidth={2.5}>
                    <path strokeLinecap="round" strokeLinejoin="round" d="M6 18L18 6M6 6l12 12" />
                  </svg>
                </button>
              </div>
            ))}
          </div>
        )}

        <div className="flex item-center pb-3 w-full mx-auto">
          <div
            ref={inputRef}
            contentEditable={!isStreaming}
            spellCheck={true}
            tabIndex={0}
            className={`
              flex-1 p-2 min-h-[5em] max-h-[15rem]
              focus:outline-none focus:ring-2 focus:ring-blue-200
              rounded-lg
              transparent-scrollbar
              overflow-y-auto
              transition-all
              text-base
              ${isStreaming ? "opacity-50 cursor-not-allowed" : ""}
            `}
            data-placeholder="Ask anything"
            onInput={handleInput}
            onKeyDown={handleKeyDown}
            style={{
              whiteSpace: "pre-wrap",
              wordBreak: "break-word",
            }}
            aria-label="Type your message"
          />
        </div>

        <div className="flex items-center gap-2">
          <input
            ref={fileInputRef}
            type="file"
            accept={ALLOWED_EXTENSIONS.join(",")}
            multiple
            onChange={handleFileSelect}
            className="hidden"
          />
          <button
            type="button"
            className="inline-flex items-center gap-2.5 rounded-full border border-blue-200 bg-blue-50 px-4 py-2.5 text-sm font-medium text-blue-700 transition-colors hover:border-blue-300 hover:bg-blue-100 disabled:cursor-not-allowed disabled:opacity-50"
            onClick={handleUploadClick}
            disabled={uploading}
            aria-label="Upload file"
          >
            <svg
              className="h-[1.125rem] w-[1.125rem] shrink-0"
              fill="none"
              viewBox="0 0 24 24"
              stroke="currentColor"
              strokeWidth={2}
              aria-hidden="true"
            >
              <path
                strokeLinecap="round"
                strokeLinejoin="round"
                d="M15.172 7l-6.586 6.586a2 2 0 102.828 2.828l6.414-6.586a4 4 0 00-5.656-5.656l-6.415 6.585a6 6 0 108.486 8.486L20.5 13"
              />
            </svg>
            <span>{uploading ? "Uploading…" : "Upload file"}</span>
          </button>
          <button
            className="ml-auto mr-0 px-4 py-2 bg-blue-500 text-white rounded-lg hover:bg-blue-600 transition disabled:bg-gray-300 disabled:cursor-not-allowed"
            onClick={handleSend}
            disabled={!value.trim() || isStreaming}
          >
            Send
          </button>
        </div>
      </div>

    <div className="left-0 bottom-0 w-full z-20 text-center text-xs text-gray-500 py-2 bg-gradient-to-t from-white via-white/80 to-transparent pointer-events-none select-none px-3">
      GeoResourceAgent says hello to you. Check important info.
      <span className="underline ml-2 cursor-pointer pointer-events-auto select-auto">Placeholder</span>
    </div>

  </div>

  );
}

export default MessageInput;
