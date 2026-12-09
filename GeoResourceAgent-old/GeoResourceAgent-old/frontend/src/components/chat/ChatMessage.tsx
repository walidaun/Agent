import React, { useState, useRef, useEffect, useMemo, useCallback } from "react";
import ReactMarkdown from "react-markdown";
import remarkGfm from "remark-gfm";
import { API_URL } from "../../api/conversations";

/** Match facies plot URL to get plot_id (e.g. .../plot/uuid) */
const FACIES_PLOT_URL_REGEX = /\/plot\/([a-zA-Z0-9-]+)(?:\/|$)/;

type PlotData = {
  imageHeightPx?: number;
  topPlotPx?: number;
  bottomPlotPx?: number;
  topFrac?: number;
  bottomFrac?: number;
  ztop: number;
  zbot: number;
  depth: number[];
  curves: Record<string, number[]>;
  formation: (string | null)[];
  curve_names: string[];
  depth_unit?: string;
  curve_units?: Record<string, string>;
};

type TooltipState = {
  depth: string;
  curves: Record<string, string>;
  formation: string;
} | null;

export type MessageItem = {
  id: number | string;
  name?: string;
  type: string;
  content: string;
  pendingAttachments?: { filename?: string }[];
};

function authHeaders(): Record<string, string> {
  const token = localStorage.getItem("access_token");
  return token ? { Authorization: `Bearer ${token}` } : {};
}

/**
 * Plot endpoints require a Bearer token, which a plain <img src> cannot send.
 * Fetch the image with the auth header and expose it as an object URL.
 */
function useAuthedObjectUrl(url?: string) {
  const [objectUrl, setObjectUrl] = useState<string | undefined>(undefined);
  const [error, setError] = useState(false);
  useEffect(() => {
    if (!url) return;
    let revoked = false;
    let created: string | undefined;
    setError(false);
    fetch(url, { headers: authHeaders() })
      .then((res) => {
        if (!res.ok) throw new Error(`HTTP ${res.status}`);
        return res.blob();
      })
      .then((blob) => {
        if (revoked) return;
        created = URL.createObjectURL(blob);
        setObjectUrl(created);
      })
      .catch(() => { if (!revoked) setError(true); });
    return () => {
      revoked = true;
      if (created) URL.revokeObjectURL(created);
    };
  }, [url]);
  return { objectUrl, error };
}

function findClosestIndex(depth: number[], target: number) {
  let best = 0;
  let bestDiff = Math.abs(depth[0] - target);
  for (let i = 1; i < depth.length; i++) {
    const d = Math.abs(depth[i] - target);
    if (d < bestDiff) {
      bestDiff = d;
      best = i;
    }
  }
  return best;
}

// ---------------------------------------------------------------------------
// Lightbox — full-screen modal with scroll-to-zoom and drag-to-pan
// ---------------------------------------------------------------------------
function PlotLightbox({ src, alt, onClose }: { src?: string; alt?: string; onClose: () => void }) {
  const [scale, setScale] = useState(1);
  const [offset, setOffset] = useState({ x: 0, y: 0 });
  const dragStart = useRef<{ x: number; y: number; ox: number; oy: number } | null>(null);
  const containerRef = useRef<HTMLDivElement>(null);

  // Close on Escape
  useEffect(() => {
    const onKey = (e: KeyboardEvent) => { if (e.key === "Escape") onClose(); };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [onClose]);

  // Prevent body scroll while open
  useEffect(() => {
    document.body.style.overflow = "hidden";
    return () => { document.body.style.overflow = ""; };
  }, []);

  const handleWheel = useCallback((e: React.WheelEvent) => {
    e.preventDefault();
    setScale((s) => Math.min(10, Math.max(0.5, s - e.deltaY * 0.001)));
  }, []);

  const handleMouseDown = useCallback((e: React.MouseEvent) => {
    if (e.button !== 0) return;
    dragStart.current = { x: e.clientX, y: e.clientY, ox: offset.x, oy: offset.y };
  }, [offset]);

  const handleMouseMove = useCallback((e: React.MouseEvent) => {
    if (!dragStart.current) return;
    setOffset({
      x: dragStart.current.ox + (e.clientX - dragStart.current.x),
      y: dragStart.current.oy + (e.clientY - dragStart.current.y),
    });
  }, []);

  const handleMouseUp = useCallback(() => { dragStart.current = null; }, []);

  const resetView = useCallback(() => { setScale(1); setOffset({ x: 0, y: 0 }); }, []);

  return (
    <div
      className="fixed inset-0 z-[9999] flex items-center justify-center bg-black/80"
      onClick={(e) => { if (e.target === e.currentTarget) onClose(); }}
    >
      {/* Toolbar */}
      <div className="absolute top-4 right-4 flex items-center gap-2 z-10">
        <button
          onClick={resetView}
          className="px-3 py-1.5 text-xs font-medium bg-white/10 hover:bg-white/20 text-white rounded-lg transition"
          title="Reset zoom"
        >
          Reset
        </button>
        <span className="text-xs text-white/60 font-mono">{Math.round(scale * 100)}%</span>
        <button
          onClick={onClose}
          className="px-3 py-1.5 text-xs font-medium bg-white/10 hover:bg-white/20 text-white rounded-lg transition"
          title="Close (Esc)"
        >
          ✕ Close
        </button>
      </div>

      {/* Zoom hint */}
      <div className="absolute bottom-4 left-1/2 -translate-x-1/2 text-xs text-white/40 pointer-events-none select-none">
        Scroll to zoom · Drag to pan · Click outside to close
      </div>

      {/* Image container */}
      <div
        ref={containerRef}
        className="w-full h-full flex items-center justify-center overflow-hidden"
        style={{ cursor: scale > 1 ? "grab" : "zoom-in" }}
        onWheel={handleWheel}
        onMouseDown={handleMouseDown}
        onMouseMove={handleMouseMove}
        onMouseUp={handleMouseUp}
        onMouseLeave={handleMouseUp}
      >
        <img
          src={src}
          alt={alt || "Plot"}
          draggable={false}
          style={{
            transform: `translate(${offset.x}px, ${offset.y}px) scale(${scale})`,
            transformOrigin: "center center",
            transition: dragStart.current ? "none" : "transform 0.05s ease-out",
            maxWidth: "90vw",
            maxHeight: "90vh",
            objectFit: "contain",
            userSelect: "none",
          }}
        />
      </div>
    </div>
  );
}

// ---------------------------------------------------------------------------
// FaciesPlotImage — thumbnail in chat with hover tooltip + click-to-zoom
// ---------------------------------------------------------------------------
const FaciesPlotImage = React.memo(function FaciesPlotImage({ src, alt, plotId }: { src?: string; alt?: string; plotId: string }) {
  const [plotData, setPlotData] = useState<PlotData | null>(null);
  const [tooltip, setTooltip] = useState<TooltipState>(null);
  const [tooltipPos, setTooltipPos] = useState({ x: 0, y: 0 });
  const [lightboxOpen, setLightboxOpen] = useState(false);
  const imgRef = useRef<HTMLImageElement>(null);
  const dataUrl = `${API_URL}/api/v1/files/plot/${plotId}/data`;
  const { objectUrl: imgUrl, error: imgError } = useAuthedObjectUrl(src);

  const handleDownload = useCallback(() => {
    if (!imgUrl) return;
    const a = document.createElement("a");
    a.href = imgUrl;
    a.download = `facies_plot_${plotId}.png`;
    document.body.appendChild(a);
    a.click();
    a.remove();
  }, [imgUrl, plotId]);

  useEffect(() => {
    fetch(dataUrl, { headers: authHeaders() })
      .then((res) => (res.ok ? res.json() : null))
      .then(setPlotData)
      .catch(() => setPlotData(null));
  }, [dataUrl]);

  const handleMouseMove = (e: React.MouseEvent) => {
    if (!plotData || !imgRef.current) return;
    const rect = imgRef.current.getBoundingClientRect();
    const relY = e.clientY - rect.top;
    const imgHeight = imgRef.current.naturalHeight || rect.height;
    const pixelRow = relY * (imgHeight / rect.height);
    let nyPlot;
    if (
      typeof plotData.imageHeightPx === "number" &&
      typeof plotData.topPlotPx === "number" &&
      typeof plotData.bottomPlotPx === "number"
    ) {
      const { topPlotPx, bottomPlotPx } = plotData;
      if (pixelRow < topPlotPx || pixelRow > bottomPlotPx) {
        setTooltip(null);
        return;
      }
      nyPlot = (pixelRow - topPlotPx) / (bottomPlotPx - topPlotPx);
    } else {
      const topFrac = plotData.topFrac ?? 0.92;
      const bottomFrac = plotData.bottomFrac ?? 0.12;
      const topPlotFrac = 1 - topFrac;
      const bottomPlotFrac = 1 - bottomFrac;
      const ny = relY / rect.height;
      if (ny < topPlotFrac || ny > bottomPlotFrac) {
        setTooltip(null);
        return;
      }
      nyPlot = (ny - topPlotFrac) / (bottomPlotFrac - topPlotFrac);
    }
    const { ztop, zbot, depth, curves, formation, curve_names } = plotData;
    const targetDepth = ztop + nyPlot * (zbot - ztop);
    const i = findClosestIndex(depth, targetDepth);
    const curveVals: Record<string, string> = {};
    curve_names.forEach((col) => {
      const v = curves[col][i];
      curveVals[col] = v != null ? Number(v).toFixed(4) : "—";
    });
    setTooltip({
      depth: depth[i] != null ? Number(depth[i]).toFixed(1) : "—",
      curves: curveVals,
      formation: formation[i] ?? "—",
    });
    setTooltipPos({ x: e.clientX, y: e.clientY });
  };

  const handleMouseLeave = () => setTooltip(null);

  return (
    <>
      <div className="my-3 rounded-lg border border-gray-200 overflow-hidden bg-white relative">
        <div className="relative">
          {imgUrl ? (
            <img
              ref={imgRef}
              src={imgUrl}
              alt={alt || "Facies plot"}
              className="w-full h-auto block"
            />
          ) : (
            <div className="p-6 text-sm text-gray-500 text-center">
              {imgError ? "Could not load plot (try logging in again)." : "Loading plot…"}
            </div>
          )}
          {/* Tooltip tracking overlay */}
          {plotData && (
            <div
              className="absolute inset-0 cursor-crosshair"
              aria-label="Hover for values"
              onMouseMove={handleMouseMove}
              onMouseLeave={handleMouseLeave}
            />
          )}
          {/* Zoom button — always visible top-right */}
          {imgUrl && <button
            onClick={() => setLightboxOpen(true)}
            className="absolute top-2 right-2 flex items-center gap-1 px-2 py-1 text-xs font-medium bg-black/50 hover:bg-black/70 text-white rounded-full transition pointer-events-auto z-10"
            title="Open full-screen zoom"
          >
            🔍 Zoom
          </button>}
        </div>
        {tooltip && (
          <div
            className="fixed z-50 px-3 py-2 text-sm bg-white border border-gray-300 rounded shadow-lg pointer-events-none min-w-[160px]"
            style={{
              left: Math.min(tooltipPos.x + 12, window.innerWidth - 180),
              top:
                tooltipPos.y > window.innerHeight - 240
                  ? tooltipPos.y - 220
                  : Math.min(tooltipPos.y + 8, window.innerHeight - 200),
            }}
          >
            <div className="font-semibold text-gray-700">
              Depth: {tooltip.depth}
              {plotData?.depth_unit ? ` ${plotData.depth_unit}` : ""}
            </div>
            {Object.entries(tooltip.curves).map(([name, val]) => (
              <div key={name} className="text-gray-600">
                {name}: {val}
                {plotData?.curve_units?.[name] ? ` ${plotData.curve_units[name]}` : ""}
              </div>
            ))}
            <div className="text-gray-700 mt-1 border-t border-gray-200 pt-1">
              Formation: {tooltip.formation}
            </div>
          </div>
        )}
        <div className="px-3 py-2 bg-gray-50 border-t border-gray-200 flex justify-end">
          <button
            type="button"
            onClick={handleDownload}
            disabled={!imgUrl}
            className="text-sm font-medium text-blue-600 hover:text-blue-800 underline disabled:opacity-50"
          >
            Download PNG
          </button>
        </div>
      </div>

      {lightboxOpen && (
        <PlotLightbox
          src={imgUrl}
          alt={alt || "Facies plot"}
          onClose={() => setLightboxOpen(false)}
        />
      )}
    </>
  );
});

/**
 * Props:
 * - item: { id, name, type: "user" | "agent" | "system", content }
 */
function ChatMessage({ item }: { item: MessageItem }) {
  // useMemo must be called before any conditional return (Rules of Hooks)
  // eslint-disable-next-line @typescript-eslint/no-explicit-any
  const markdownComponents = useMemo(() => ({
    table: ({ children }: { children?: React.ReactNode }) => (
      <div className="table-wrapper">
        <table>{children}</table>
      </div>
    ),
    img: ({ src, alt }: { src?: string; alt?: string }) => {
      const match = src?.match(FACIES_PLOT_URL_REGEX);
      if (match) {
        return <FaciesPlotImage src={src} alt={alt} plotId={match[1]} />;
      }
      return <img src={src} alt={alt ?? ""} />;
    },
  }), []);

  if (item.type === "system") {
    return (
      <article
        className="flex justify-center my-2"
        aria-label="System message"
      >
        <div className="text-xs text-gray-400 bg-gray-50 px-3 py-1 rounded">
          {item.content}
        </div>
      </article>
    );
  }

  // type: user/agent
  const isUser = item.type === "user";
  const isTypingPlaceholder = !isUser && item.content === "...";

  // Extract attached filenames: pending stream uses pendingAttachments; persisted messages use path tags
  const attachedFileNames: string[] = [];
  if (isUser) {
    const pending = item.pendingAttachments as { filename?: string }[] | undefined;
    if (Array.isArray(pending) && pending.length > 0) {
      for (const a of pending) {
        if (a?.filename) attachedFileNames.push(a.filename);
      }
    } else {
      const re = /\[Attached LAS file path for analysis:\s*([^\]]*)\]/g;
      let m: RegExpExecArray | null;
      while ((m = re.exec(item.content)) !== null) {
        const fname = m[1].trim().split("/").pop();
        if (fname) attachedFileNames.push(fname);
      }
    }
  }
  const displayContent = isUser
    ? item.content.replace(/\s*\[Attached LAS file path for analysis:[^\]]*\]/g, "").trim()
    : item.content;

  return (
    <article
      className={
        isUser
          ? "flex justify-end my-2"
          : "flex justify-start my-2 min-w-0"
      }
      aria-label={isUser ? "User message" : "Agent message"}
    >
      <div
        className={[
          "px-4 py-2 rounded-2xl max-w-[70%] shadow",
          isUser
            ? "bg-blue-500 text-white rounded-br-md"
            : "min-w-0 bg-gray-100 text-gray-900 rounded-bl-md prose prose-sm max-w-none chat-agent-prose"
        ].join(" ")}
        title={item.name}
      >
        {isUser ? (
          <div className="flex flex-col gap-2">
            {attachedFileNames.length > 0 && (
              <div className="flex w-full min-w-0 flex-row flex-wrap gap-2.5">
                {attachedFileNames.map((fname, idx) => (
                  <div
                    key={idx}
                    className="flex max-w-full min-w-0 flex-shrink-0 items-center gap-2.5 rounded-xl bg-blue-400/30 px-3 py-2.5"
                  >
                    <div className="flex h-10 w-10 flex-shrink-0 items-center justify-center rounded-lg bg-white/20">
                      <svg className="h-5 w-5 text-white" fill="none" viewBox="0 0 24 24" stroke="currentColor" strokeWidth={2}>
                        <path strokeLinecap="round" strokeLinejoin="round" d="M9 12h6m-6 4h6m2 5H7a2 2 0 01-2-2V5a2 2 0 012-2h5.586a1 1 0 01.707.293l5.414 5.414a1 1 0 01.293.707V19a2 2 0 01-2 2z" />
                      </svg>
                    </div>
                    <div className="flex min-w-0 max-w-[min(280px,calc(100%-2rem))] flex-col">
                      <span className="truncate text-sm font-medium text-white">{fname}</span>
                      <span className="text-[11px] uppercase tracking-wide text-blue-100">
                        {fname.toLowerCase().endsWith(".las") ? "LAS file" : "CSV file"}
                      </span>
                    </div>
                  </div>
                ))}
              </div>
            )}
            {displayContent && <span className="text-sm">{displayContent}</span>}
          </div>
        ) : isTypingPlaceholder ? (
          <span className="inline-flex items-center gap-0.5 text-gray-500" aria-label="Thinking">
            <span className="typing-dot" />
            <span className="typing-dot" />
            <span className="typing-dot" />
          </span>
        ) : (
          <ReactMarkdown remarkPlugins={[remarkGfm]} components={markdownComponents as any}>
            {item.content}
          </ReactMarkdown>
        )}
      </div>
    </article>
  );
}

export default ChatMessage;
