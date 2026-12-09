import { useState, useRef, useEffect } from "react";
import { useCurrentConversation } from "../../context/CurrentConversationContext";
import { useUser } from "../../context/UserContext";
import { updateConversation } from "../../api/conversations";

import UserMenu from "../layout/UserMenu";
import AgentsPanel from "../agents/AgentsPanel";

function TitleBar({ sidebarOpen, onSidebarOpen }: { sidebarOpen: boolean; onSidebarOpen: () => void }) {
  const { token } = useUser();
  const { conversationId, conversationName, setConversationName, triggerRefreshConversationList } = useCurrentConversation();

  const [ userMenuOpen, setUserMenuOpen ] = useState(false);
  const [ agentsPanelOpen, setAgentsPanelOpen ] = useState(false);
  const [ editingTitle, setEditingTitle ] = useState(false);
  const [ editValue, setEditValue ] = useState("");
  const userMenuRef = useRef<HTMLDivElement>(null);
  const editInputRef = useRef<HTMLInputElement>(null);

  // Close menu if click outside
  useEffect(() => {
    if (!userMenuOpen) return;
    function handleClickOutside(event: MouseEvent) {
      if (userMenuRef.current && !userMenuRef.current.contains(event.target as Node)) {
        setUserMenuOpen(false);
      }
    }
    document.addEventListener("mousedown", handleClickOutside);
    return () => document.removeEventListener("mousedown", handleClickOutside);
  }, [userMenuOpen]);

  useEffect(() => {
    if (editingTitle) {
      setEditValue(conversationName || "");
      editInputRef.current?.focus();
      editInputRef.current?.select();
    }
  }, [editingTitle, conversationName]);

  function handleRenameStart() {
    if (conversationId == null) return;
    setEditingTitle(true);
  }

  async function handleRenameSubmit() {
    if (conversationId == null || !editValue.trim()) {
      setEditingTitle(false);
      return;
    }
    const newTitle = editValue.trim();
    setEditingTitle(false);
    try {
      const data = await updateConversation(token, conversationId, { title: newTitle });
      setConversationName(data.title);
      triggerRefreshConversationList();
    } catch {
      setEditValue(conversationName || "");
    }
  }

  return (
    <div className="h-full w-full flex flex-row items-center justify-between bg-white overflow-hidden">
      
      <div className={`${sidebarOpen ? "invisible" : ""}`}>
        <button className="h-8 w-8 p-1 bg-white hover:bg-gray-200 rounded-lg mr-auto ml-0" onClick={onSidebarOpen}>
          <svg className="h-full w-full" viewBox="0 0 24 24" fill="currentColor" xmlns="http://www.w3.org/2000/svg">
            <path d="M8.85719 3H15.1428C16.2266 2.99999 17.1007 2.99998 17.8086 3.05782C18.5375 3.11737 19.1777 3.24318 19.77 3.54497C20.7108 4.02433 21.4757 4.78924 21.955 5.73005C22.2568 6.32234 22.3826 6.96253 22.4422 7.69138C22.5 8.39925 22.5 9.27339 22.5 10.3572V13.6428C22.5 14.7266 22.5 15.6008 22.4422 16.3086C22.3826 17.0375 22.2568 17.6777 21.955 18.27C21.4757 19.2108 20.7108 19.9757 19.77 20.455C19.1777 20.7568 18.5375 20.8826 17.8086 20.9422C17.1008 21 16.2266 21 15.1428 21H8.85717C7.77339 21 6.89925 21 6.19138 20.9422C5.46253 20.8826 4.82234 20.7568 4.23005 20.455C3.28924 19.9757 2.52433 19.2108 2.04497 18.27C1.74318 17.6777 1.61737 17.0375 1.55782 16.3086C1.49998 15.6007 1.49999 14.7266 1.5 13.6428V10.3572C1.49999 9.27341 1.49998 8.39926 1.55782 7.69138C1.61737 6.96253 1.74318 6.32234 2.04497 5.73005C2.52433 4.78924 3.28924 4.02433 4.23005 3.54497C4.82234 3.24318 5.46253 3.11737 6.19138 3.05782C6.89926 2.99998 7.77341 2.99999 8.85719 3ZM6.35424 5.05118C5.74907 5.10062 5.40138 5.19279 5.13803 5.32698C4.57354 5.6146 4.1146 6.07354 3.82698 6.63803C3.69279 6.90138 3.60062 7.24907 3.55118 7.85424C3.50078 8.47108 3.5 9.26339 3.5 10.4V13.6C3.5 14.7366 3.50078 15.5289 3.55118 16.1458C3.60062 16.7509 3.69279 17.0986 3.82698 17.362C4.1146 17.9265 4.57354 18.3854 5.13803 18.673C5.40138 18.8072 5.74907 18.8994 6.35424 18.9488C6.97108 18.9992 7.76339 19 8.9 19H9.5V5H8.9C7.76339 5 6.97108 5.00078 6.35424 5.05118ZM11.5 5V19H15.1C16.2366 19 17.0289 18.9992 17.6458 18.9488C18.2509 18.8994 18.5986 18.8072 18.862 18.673C19.4265 18.3854 19.8854 17.9265 20.173 17.362C20.3072 17.0986 20.3994 16.7509 20.4488 16.1458C20.4992 15.5289 20.5 14.7366 20.5 13.6V10.4C20.5 9.26339 20.4992 8.47108 20.4488 7.85424C20.3994 7.24907 20.3072 6.90138 20.173 6.63803C19.8854 6.07354 19.4265 5.6146 18.862 5.32698C18.5986 5.19279 18.2509 5.10062 17.6458 5.05118C17.0289 5.00078 16.2366 5 15.1 5H11.5ZM5 8.5C5 7.94772 5.44772 7.5 6 7.5H7C7.55229 7.5 8 7.94772 8 8.5C8 9.05229 7.55229 9.5 7 9.5H6C5.44772 9.5 5 9.05229 5 8.5ZM5 12C5 11.4477 5.44772 11 6 11H7C7.55229 11 8 11.4477 8 12C8 12.5523 7.55229 13 7 13H6C5.44772 13 5 12.5523 5 12Z" fill="currentColor"></path>
          </svg>
        </button>
      </div>
      
      <div className="absolute left-1/2 -translate-x-1/2 flex items-center gap-1 min-w-0 max-w-[50%]">
        {editingTitle ? (
          <input
            ref={editInputRef}
            type="text"
            value={editValue}
            onChange={(e) => setEditValue(e.target.value)}
            onBlur={handleRenameSubmit}
            onKeyDown={(e) => {
              if (e.key === "Enter") handleRenameSubmit();
              if (e.key === "Escape") {
                setEditValue(conversationName || "");
                setEditingTitle(false);
              }
            }}
            className="px-2 py-1 border border-gray-300 rounded text-center min-w-[8rem] max-w-full"
          />
        ) : (
          <>
            <span className="truncate">{conversationName || "No Conversation Selected"}</span>
            {conversationId != null && (
              <button
                type="button"
                onClick={handleRenameStart}
                className="p-1 rounded hover:bg-gray-200 shrink-0"
                aria-label="Rename conversation"
              >
                <svg className="w-4 h-4 text-gray-500" fill="none" stroke="currentColor" viewBox="0 0 24 24">
                  <path strokeLinecap="round" strokeLinejoin="round" strokeWidth={2} d="M15.232 5.232l3.536 3.536m-2.036-5.036a2.5 2.5 0 113.536 3.536L6.5 21.036H3v-3.572L16.732 3.732z" />
                </svg>
              </button>
            )}
          </>
        )}
      </div>

      <div className="flex items-center gap-1">
        {/* Agents button */}
        <button
          title="Active Agents"
          className="h-8 w-8 p-1.5 bg-white hover:bg-gray-200 rounded-lg"
          onClick={() => setAgentsPanelOpen(true)}
        >
          <svg className="h-full w-full" viewBox="0 0 24 24" fill="currentColor" xmlns="http://www.w3.org/2000/svg">
            {/* antenna */}
            <rect x="11.25" y="2" width="1.5" height="3" rx="0.75" fill="#374151" />
            <circle cx="12" cy="1.5" r="1.2" fill="#374151" />
            {/* head */}
            <rect x="4" y="5" width="16" height="11" rx="3" fill="#374151" />
            {/* eyes */}
            <circle cx="8.5" cy="10" r="2" fill="white" />
            <circle cx="15.5" cy="10" r="2" fill="white" />
            <circle cx="8.5" cy="10" r="1" fill="#374151" />
            <circle cx="15.5" cy="10" r="1" fill="#374151" />
            {/* mouth */}
            <rect x="8.5" y="13.5" width="7" height="1.2" rx="0.6" fill="white" />
            {/* body */}
            <rect x="7" y="17" width="10" height="5" rx="2" fill="#374151" />
            {/* neck */}
            <rect x="10.5" y="15.5" width="3" height="2" rx="0.5" fill="#374151" />
          </svg>
        </button>

        {/* Profile button */}
        <button className="h-8 w-8 p-1 bg-white hover:bg-gray-200 rounded-lg" onClick={() => setUserMenuOpen(true)}>
          <svg className="h-full w-full" viewBox="0 0 24 24" fill="currentColor" xmlns="http://www.w3.org/2000/svg">
            <path fill="currentColor" d="M12,2A10,10 90 0,0 2,12A10,10 0 0,0 12,22A10,10 0 0,0 22,12A10,10 0 0,0 12,2M7.07,18.28C7.5,17.38 10.12,16.5 12,16.5C13.88,16.5 16.5,17.38 16.93,18.28C15.57,19.36 13.86,20 12,20C10.14,20 8.43,19.36 7.07,18.28M18.36,16.83C16.93,15.09 13.46,14.5 12,14.5C10.54,14.5 7.07,15.09 5.64,16.83C4.62,15.5 4,13.82 4,12C4,7.59 7.59,4 12,4C16.41,4 20,7.59 20,12C20,13.82 19.38,15.5 18.36,16.83M12,6C10.06,6 8.5,7.56 8.5,9.5C8.5,11.44 10.06,13 12,13C13.94,13 15.5,11.44 15.5,9.5C15.5,7.56 13.94,6 12,6M12,11A1.5,1.5 0 0,1 10.5,9.5A1.5,1.5 0 0,1 12,8A1.5,1.5 0 0,1 13.5,9.5A1.5,1.5 0 0,1 12,11Z"/>
          </svg>
        </button>

        {userMenuOpen && (
          <div
            ref={userMenuRef}
            className="absolute right-6 mt-2 w-58 bg-white border border-gray-200 rounded-2xl shadow-lg z-20">
            <UserMenu onClose={() => setUserMenuOpen(false)} />
          </div>
        )}
      </div>

      {agentsPanelOpen && <AgentsPanel onClose={() => setAgentsPanelOpen(false)} />}

    </div>
  );
}


export default TitleBar;