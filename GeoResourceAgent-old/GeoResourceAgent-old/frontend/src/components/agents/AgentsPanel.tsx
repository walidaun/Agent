import { useState, useEffect, useRef } from "react";

const AGENTS = [
  {
    id: "supervisor",
    name: "Supervisor",
    initials: "SV",
    accent: "#7c3aed",
    accentLight: "#f5f3ff",
    description: "Routes messages to the right specialist and answers general geology questions directly.",
    tools: [
      {
        name: "web_search",
        label: "Web Search",
        description: "Searches the web via DuckDuckGo for current information — live data, recent papers, or field-specific facts not in training data.",
      },
    ],
  },
  {
    id: "memagent",
    name: "Well Log Specialist",
    initials: "WL",
    accent: "#2563eb",
    accentLight: "#eff6ff",
    description: "Analyzes LAS well log files, computes mechanical properties, and generates depth-track plots.",
    tools: [
      {
        name: "get_well_info",
        label: "get_well_info",
        description: "Reads a LAS file and returns the well name, depth range, and list of available curve mnemonics.",
      },
      {
        name: "get_curves_info",
        label: "get_curves_info",
        description: "Lists every curve in the LAS file with its mnemonic, unit, and description.",
      },
      {
        name: "list_formations",
        label: "list_formations",
        description: "Returns the formation tops and depth intervals for the loaded well from the reference dataset.",
      },
      {
        name: "detect_curve_duplicates",
        label: "detect_curve_duplicates",
        description: "Checks for duplicate compressional or shear sonic / density curves and generates a comparison plot so you can pick the right one.",
      },
      {
        name: "compute_mechanical_properties",
        label: "compute_mechanical_properties",
        description: "Computes Young's Modulus, Poisson's Ratio, Bulk Modulus, UCS, Cohesion, and Friction Angle for every formation.",
      },
      {
        name: "create_facies_plots",
        label: "create_facies_plots",
        description: "Generates three depth-track plots: log curves + formation overlay, mechanical properties vs. depth, and mean properties by formation.",
      },
      {
        name: "plot_all_curves",
        label: "plot_all_curves",
        description: "Plots every curve in the LAS file grouped by category (sonic, density, resistivity, etc.) on a single figure.",
      },
      {
        name: "compare_wells",
        label: "compare_wells",
        description: "Side-by-side mechanical-property comparison across two or more LAS files with downloadable CSV output.",
      },
      {
        name: "analyze_plot",
        label: "analyze_plot",
        description: "Uses GPT-4o vision to interpret a generated plot. Pass the plot UUID from the URL for a plain-English breakdown.",
      },
    ],
  },
  {
    id: "prodagent",
    name: "Production Analyst",
    initials: "PA",
    accent: "#059669",
    accentLight: "#ecfdf5",
    description: "Handles production forecasting, decline curve analysis, and CSV production data.",
    tools: [
      {
        name: "csv_to_database_table",
        label: "csv_to_database_table",
        description: "Imports a CSV file into a SQLite table so it can be queried and analyzed.",
      },
      {
        name: "table_quick_peak",
        label: "table_quick_peak",
        description: "Returns a preview of a database table — column names, types, and the first few rows.",
      },
      {
        name: "table_deep_query",
        label: "table_deep_query",
        description: "Runs an arbitrary SQL query on the production database and returns the results.",
      },
      {
        name: "ProcessSQL_merger",
        label: "ProcessSQL_merger",
        description: "Merges two or more production tables on a common key (e.g. date or well ID) into a single unified table.",
      },
      {
        name: "DCA_tool_conversation_source",
        label: "DCA_tool_conversation_source",
        description: "Fits a decline curve model (exponential, hyperbolic, or harmonic) to production data provided in the conversation.",
      },
      {
        name: "DCA_tool_table_source",
        label: "DCA_tool_table_source",
        description: "Runs decline curve analysis on data from a database table, then forecasts future production rates.",
      },
      {
        name: "smart_plot_production_curves",
        label: "smart_plot_production_curves",
        description: "Plots oil, gas, and water production rates from a table with automatic axis scaling and time formatting.",
      },
      {
        name: "plot_curves_from_multiple_tables",
        label: "plot_curves_from_multiple_tables",
        description: "Overlays production curves from several wells or time periods on a single chart for comparison.",
      },
    ],
  },
];

export default function AgentsPanel({ onClose }: { onClose: () => void }) {
  const [selected, setSelected] = useState(AGENTS[0].id);
  const panelRef = useRef<HTMLDivElement>(null);
  const agent = AGENTS.find((a) => a.id === selected)!;

  useEffect(() => {
    function handleKey(e: KeyboardEvent) {
      if (e.key === "Escape") onClose();
    }
    document.addEventListener("keydown", handleKey);
    return () => document.removeEventListener("keydown", handleKey);
  }, [onClose]);

  return (
    <div
      className="fixed inset-0 z-50 flex items-center justify-center"
      style={{ background: "rgba(0,0,0,0.25)", backdropFilter: "blur(2px)" }}
      onMouseDown={(e) => { if (e.target === e.currentTarget) onClose(); }}
    >
      <div
        ref={panelRef}
        className="bg-white rounded-2xl shadow-2xl flex flex-col overflow-hidden"
        style={{ width: 700, height: 540 }}
      >
        {/* Header */}
        <div className="flex items-center justify-between px-5 py-3.5 border-b border-gray-100 shrink-0">
          <div className="flex items-center gap-2.5">
            <div className="w-6 h-6 flex items-center justify-center">
              <svg viewBox="0 0 24 24" fill="currentColor" className="w-5 h-5 text-gray-900" xmlns="http://www.w3.org/2000/svg">
                <rect x="11.25" y="2" width="1.5" height="3" rx="0.75" fill="#374151" />
                <circle cx="12" cy="1.5" r="1.2" fill="#374151" />
                <rect x="4" y="5" width="16" height="11" rx="3" fill="#374151" />
                <circle cx="8.5" cy="10" r="2" fill="white" />
                <circle cx="15.5" cy="10" r="2" fill="white" />
                <circle cx="8.5" cy="10" r="1" fill="#374151" />
                <circle cx="15.5" cy="10" r="1" fill="#374151" />
                <rect x="8.5" y="13.5" width="7" height="1.2" rx="0.6" fill="white" />
                <rect x="7" y="17" width="10" height="5" rx="2" fill="#374151" />
                <rect x="10.5" y="15.5" width="3" height="2" rx="0.5" fill="#374151" />
              </svg>
            </div>
            <span className="text-sm font-semibold text-gray-900 tracking-tight">Active Agents</span>
            <span className="text-xs text-gray-400 font-normal">{AGENTS.length} agents · {AGENTS.reduce((n, a) => n + a.tools.length, 0)} tools</span>
          </div>
          <button
            onClick={onClose}
            className="w-7 h-7 flex items-center justify-center rounded-lg hover:bg-gray-100 text-gray-400 hover:text-gray-700 transition"
          >
            <svg className="w-3.5 h-3.5" fill="none" stroke="currentColor" viewBox="0 0 24 24">
              <path strokeLinecap="round" strokeLinejoin="round" strokeWidth={2.5} d="M6 18L18 6M6 6l12 12" />
            </svg>
          </button>
        </div>

        <div className="flex flex-1 overflow-hidden">
          {/* Sidebar */}
          <div className="w-44 border-r border-gray-100 py-2.5 flex flex-col shrink-0 overflow-y-auto">
            {AGENTS.map((a) => (
              <button
                key={a.id}
                onClick={() => setSelected(a.id)}
                className={`w-full text-left mx-2 px-2.5 py-2 rounded-xl transition-all duration-100 ${selected === a.id ? "bg-gray-950 text-white" : "hover:bg-gray-50 text-gray-700"}`}
                style={{ width: "calc(100% - 16px)" }}
              >
                <div className="flex items-center gap-2.5">
                  <div
                    className="w-7 h-7 rounded-lg flex items-center justify-center text-white font-semibold shrink-0"
                    style={{
                      fontSize: 10,
                      background: selected === a.id ? "rgba(255,255,255,0.15)" : a.accent,
                    }}
                  >
                    {a.initials}
                  </div>
                  <div className="min-w-0">
                    <div className={`text-xs font-medium leading-tight truncate ${selected === a.id ? "text-white" : "text-gray-800"}`}>{a.name}</div>
                    <div className={`text-xs mt-0.5 ${selected === a.id ? "text-gray-400" : "text-gray-400"}`}>{a.tools.length} tool{a.tools.length !== 1 ? "s" : ""}</div>
                  </div>
                </div>
              </button>
            ))}
          </div>

          {/* Content — fixed, scrollable tool list */}
          <div className="flex-1 flex flex-col overflow-hidden">
            {/* Agent header — fixed */}
            <div className="px-5 pt-4 pb-3 border-b border-gray-100 shrink-0">
              <div className="flex items-center gap-2 mb-1">
                <div
                  className="w-2 h-2 rounded-full shrink-0"
                  style={{ background: agent.accent }}
                />
                <span className="text-sm font-semibold text-gray-900">{agent.name}</span>
              </div>
              <p className="text-xs text-gray-500 leading-relaxed">{agent.description}</p>
            </div>

            {/* Tool list — scrollable */}
            <div className="flex-1 overflow-y-auto px-5 py-3">
              {agent.tools.map((tool, i) => (
                <div key={tool.name}>
                  {i > 0 && <div className="h-px bg-gray-100 my-2" />}
                  <div className="py-1">
                    <div className="flex items-baseline gap-2 mb-0.5">
                      <span
                        className="text-xs font-mono font-semibold"
                        style={{ color: agent.accent }}
                      >
                        {tool.label}
                      </span>
                    </div>
                    <p className="text-xs text-gray-500 leading-relaxed">{tool.description}</p>
                  </div>
                </div>
              ))}
            </div>
          </div>
        </div>
      </div>
    </div>
  );
}
