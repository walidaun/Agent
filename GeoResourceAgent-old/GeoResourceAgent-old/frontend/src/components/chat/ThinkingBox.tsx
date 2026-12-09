import { useState, useEffect } from "react";

type ThinkingBoxProps = {
  content: string;
  isLive: boolean;
  autoCollapse?: boolean;
  durationSeconds?: number | null;
};

function ThinkingBox({ content, isLive, autoCollapse, durationSeconds }: ThinkingBoxProps) {
  const [open, setOpen] = useState(true);

  // Auto-collapse when the answer starts streaming in
  useEffect(() => {
    if (autoCollapse) setOpen(false);
  }, [autoCollapse]);

  const label = isLive
    ? "Thinking"
    : durationSeconds
    ? `Thought for ${durationSeconds}s`
    : "Thought";

  return (
    <div className="flex justify-start my-1">
      <div className="max-w-[70%] rounded-2xl rounded-bl-md border border-gray-200 bg-gray-50 text-xs text-gray-500 overflow-hidden">
        <button
          onClick={() => setOpen((o) => !o)}
          className="flex items-center gap-1.5 w-full px-3 py-2 text-left hover:bg-gray-100 transition-colors select-none"
        >
          <span className="font-medium text-gray-600">{label}</span>
          {isLive && (
            <span className="inline-flex items-center gap-0.5 ml-0.5">
              <span className="typing-dot" />
              <span className="typing-dot" />
              <span className="typing-dot" />
            </span>
          )}
          <span className="ml-auto text-gray-400">{open ? "▴" : "▾"}</span>
        </button>
        {open && (
          <div className="px-3 pb-3 pt-1 max-h-48 overflow-y-auto font-mono whitespace-pre-wrap border-t border-gray-200 leading-relaxed transparent-scrollbar">
            {content}
          </div>
        )}
      </div>
    </div>
  );
}

export default ThinkingBox;
