import { Cpu, Plus, Settings2 } from "lucide-react";

interface HeaderProps {
  cppEngine: boolean | null;
  sessionId: string | null;
  tokens: number;
  maxTokens: number;
  settingsOpen: boolean;
  onToggleSettings: () => void;
  onNewSession: () => void;
}

export function Header({
  cppEngine,
  sessionId,
  tokens,
  maxTokens,
  settingsOpen,
  onToggleSettings,
  onNewSession,
}: HeaderProps) {
  const pct = Math.min(100, Math.round((tokens / Math.max(1, maxTokens)) * 100));

  return (
    <header>
      <div className="brand">
        <span className="brand-dot" />
        <span>Praxis Workbench</span>
        <span className={`pill ${cppEngine === true ? "ok" : cppEngine === false ? "warn" : ""}`}>
          <Cpu size={12} />
          {cppEngine === true ? "C++17: active" : cppEngine === false ? "C++17: fallback" : "Checking..."}
        </span>
        <span className="pill" title="Active isolated sandbox session">
          session: {sessionId ?? "..."}
        </span>
      </div>

      <div className="header-meta">
        <div className="ctx-meter" title="Active working context tokens">
          <span>
            {tokens} / {maxTokens} tok
          </span>
          <div className="ctx-bar">
            <div
              className="ctx-fill"
              style={{
                width: `${pct}%`,
                background: pct > 80 ? "var(--amber)" : "var(--accent)",
              }}
            />
          </div>
        </div>
        <button type="button" onClick={onToggleSettings} className={settingsOpen ? "primary" : ""}>
          <Settings2 size={13} />
          Settings
        </button>
        <button type="button" onClick={onNewSession}>
          <Plus size={13} />
          New Session
        </button>
      </div>
    </header>
  );
}
