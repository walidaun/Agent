import { useEffect, useRef, useState } from "react";
import { useUser } from "../../context/UserContext";
import { fetchConversationsList, fetchMessagesList, createConversation, deleteConversation } from "../../api/conversations";
import { useCurrentConversation } from "../../context/CurrentConversationContext";
import { Conversation } from "../../types/conversation";

type PendingDelete = { id: number; title: string } | null;

function ConversationList() {
  const { token, isAuthenticated } = useUser();
  const [list, setList] = useState<Conversation[]>([]);
  const [pendingDelete, setPendingDelete] = useState<PendingDelete>(null);
  const [deleting, setDeleting] = useState(false);
  const { conversationId, setConversationId, setConversationName, setMessages, refreshConversationListTrigger } = useCurrentConversation();
  const autoCreateDone = useRef(false);
  const fetchIdRef = useRef(0);
  const deletedIdsRef = useRef<Set<number>>(new Set());

  function handleClick(item: { id: number; title: string }) {
    setConversationId(item.id);
    setConversationName(item.title);
    fetchMessagesList(token, item.id)
      .then(setMessages)
      .catch(console.error);
  }

  function handleDeleteClick(e: React.MouseEvent, item: { id: number; title: string }) {
    e.stopPropagation();
    setPendingDelete({ id: item.id, title: item.title });
  }

  function closeDeleteModal() {
    if (!deleting) setPendingDelete(null);
  }

  async function confirmDelete() {
    if (!pendingDelete || !token) return;
    setDeleting(true);
    try {
      await deleteConversation(token, pendingDelete.id);
      deletedIdsRef.current.add(pendingDelete.id);
      const wasSelected = conversationId === pendingDelete.id;
      setList((prev) => prev.filter((c) => c.id !== pendingDelete.id));
      if (wasSelected) {
        setConversationId(null);
        setConversationName(null);
        setMessages([]);
      }
      setPendingDelete(null);
    } catch (err) {
      console.error(err);
      alert("Failed to delete conversation. Please try again.");
    } finally {
      setDeleting(false);
    }
  }

  useEffect(() => {
    if (!isAuthenticated || !token) {
      setList([]);
      return;
    }
    const thisFetchId = ++fetchIdRef.current;
    fetchConversationsList(token)
      .then((fetched) => {
        if (thisFetchId !== fetchIdRef.current) return;
        const withoutDeleted = fetched.filter((c: Conversation) => !deletedIdsRef.current.has(c.id));
        if (withoutDeleted.length === 0 && !autoCreateDone.current) {
          autoCreateDone.current = true;
          createConversation(token, "")
            .then((data) => {
              if (thisFetchId !== fetchIdRef.current) return;
              setConversationId(data.id);
              setConversationName(data.title);
              setMessages([]);
              setList([data]);
            })
            .catch((err) => {
              autoCreateDone.current = false;
              console.error(err);
            });
        } else {
          setList(withoutDeleted);
        }
      })
      .catch((err) => {
        if (thisFetchId === fetchIdRef.current) console.error(err);
      });
  }, [token, isAuthenticated, conversationId, refreshConversationListTrigger, setConversationId, setConversationName, setMessages]);

  // If the selected conversation is no longer in the list (e.g. was deleted elsewhere or list refreshed), clear selection
  useEffect(() => {
    if (conversationId == null || list.length === 0) return;
    const exists = list.some((c) => c.id === conversationId);
    if (!exists) {
      setConversationId(null);
      setConversationName(null);
      setMessages([]);
    }
  }, [list, conversationId, setConversationId, setConversationName, setMessages]);

  useEffect(() => {
    if (!pendingDelete) return;
    function handleEsc(e: KeyboardEvent) {
      if (e.key === "Escape") closeDeleteModal();
    }
    window.addEventListener("keydown", handleEsc);
    return () => window.removeEventListener("keydown", handleEsc);
  }, [pendingDelete, deleting]);

  return (
    <div className="p-4 relative">
      <ul>
        {list.map(item => (
          <li
            key={item.id}
            className={`
              ${item.id === conversationId ? "bg-blue-200 font-bold" : "bg-white"}
              group flex items-center justify-between gap-1 p-2 mb-1 rounded shadow hover:bg-blue-100 cursor-pointer
            `}
            onClick={() => handleClick(item)}
          >
            <span className="min-w-0 flex-1 truncate">{item.title}</span>
            <button
              type="button"
              className="opacity-0 group-hover:opacity-100 p-1.5 rounded hover:bg-red-100 text-gray-500 hover:text-red-600 shrink-0 transition-opacity"
              onClick={(e) => handleDeleteClick(e, item)}
              aria-label="Delete conversation"
            >
              <svg className="w-4 h-4" fill="none" stroke="currentColor" viewBox="0 0 24 24">
                <path strokeLinecap="round" strokeLinejoin="round" strokeWidth={2} d="M19 7l-.867 12.142A2 2 0 0116.138 21H7.862a2 2 0 01-1.995-1.858L5 7m5 4v6m4-6v6m1-10V4a1 1 0 00-1-1h-4a1 1 0 00-1 1v3M4 7h16" />
              </svg>
            </button>
          </li>
        ))}
      </ul>

      {pendingDelete && (
        <div className="fixed inset-0 z-50 flex items-center justify-center p-4">
          <div
            className="absolute inset-0 bg-black/40"
            aria-hidden
            onClick={closeDeleteModal}
          />
          <div
            role="dialog"
            aria-modal="true"
            aria-labelledby="delete-dialog-title"
            className="relative bg-white rounded-xl shadow-xl max-w-sm w-full p-5 border border-gray-200"
          >
            <h3 id="delete-dialog-title" className="text-lg font-semibold text-gray-900 mb-1">
              Delete conversation?
            </h3>
            <p className="text-gray-600 text-sm mb-4">
              &ldquo;{pendingDelete.title}&rdquo; will be permanently removed. This can&apos;t be undone.
            </p>
            <div className="flex justify-end gap-2">
              <button
                type="button"
                onClick={closeDeleteModal}
                disabled={deleting}
                className="px-4 py-2 rounded-lg border border-gray-300 text-gray-700 hover:bg-gray-50 disabled:opacity-50"
              >
                Cancel
              </button>
              <button
                type="button"
                onClick={confirmDelete}
                disabled={deleting}
                className="px-4 py-2 rounded-lg bg-red-600 text-white hover:bg-red-700 disabled:opacity-50 disabled:cursor-not-allowed"
              >
                {deleting ? "Deleting…" : "Delete"}
              </button>
            </div>
          </div>
        </div>
      )}
    </div>
  )
}

export default ConversationList;