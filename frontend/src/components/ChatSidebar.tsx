import { MessageSquare, Plus, Search, Trash2 } from "lucide-react";
import { ChatSessionSummary } from "../types";

interface ChatSidebarProps {
  sessions: ChatSessionSummary[];
  activeSessionId: string | null;
  searchQuery: string;
  onSearchChange: (q: string) => void;
  onSelectSession: (id: string) => void;
  onNewSession: () => void;
  onDeleteSession: (id: string) => void;
}

export function ChatSidebar({
  sessions,
  activeSessionId,
  searchQuery,
  onSearchChange,
  onSelectSession,
  onNewSession,
  onDeleteSession,
}: ChatSidebarProps) {
  return (
    <aside className="chat-sidebar">
      <div className="sidebar-top">
        <button type="button" className="primary" style={{ width: "100%", justifyContent: "center" }} onClick={onNewSession}>
          <Plus size={13} />
          New Chat
        </button>
        <div className="sidebar-search">
          <Search size={12} color="var(--dim)" />
          <input
            type="text"
            value={searchQuery}
            onChange={(e) => onSearchChange(e.target.value)}
            placeholder="Search past chats..."
          />
        </div>
      </div>

      <div className="sidebar-list">
        {sessions.length === 0 ? (
          <div style={{ color: "var(--dim)", fontSize: 11, padding: 10 }}>No saved chats</div>
        ) : (
          sessions.map((s) => (
            <div
              key={s.id}
              className={`chat-item${s.id === activeSessionId ? " active" : ""}`}
              onClick={() => onSelectSession(s.id)}
              title={s.title}
            >
              <div className="chat-item-main">
                <MessageSquare size={12} style={{ flexShrink: 0 }} />
                <span className="chat-item-title">{s.title}</span>
              </div>
              <button
                type="button"
                className="chat-delete-btn"
                title="Delete chat"
                onClick={(e) => {
                  e.stopPropagation();
                  onDeleteSession(s.id);
                }}
              >
                <Trash2 size={11} />
              </button>
            </div>
          ))
        )}
      </div>
    </aside>
  );
}
