import { FormEvent, KeyboardEvent, useEffect, useRef, useState } from "react";
import {
  Brain,
  ChevronDown,
  ChevronRight,
  FileEdit,
  FileSearch,
  Layers,
  Loader2,
  Send,
  Terminal,
  Wrench,
} from "lucide-react";
import { LivePhase, StreamItem } from "../types";

interface AgentStreamProps {
  items: StreamItem[];
  livePhase: LivePhase | null;
  running: boolean;
  onSubmitPrompt: (prompt: string) => void;
}

function ToolIcon({ name }: { name: string }) {
  if (name === "write_file") return <FileEdit size={13} />;
  if (name === "read_file" || name === "list_files") return <FileSearch size={13} />;
  if (name === "execute_python" || name === "run_cmd") return <Terminal size={13} />;
  if (name === "fold_context") return <Layers size={13} />;
  return <Wrench size={13} />;
}

function ThinkingBlock({ text }: { text: string }) {
  const [open, setOpen] = useState(false);
  return (
    <div className="thinking-box">
      <button type="button" className="thinking-toggle" onClick={() => setOpen((v) => !v)}>
        <span style={{ display: "inline-flex", alignItems: "center", gap: 6 }}>
          <Brain size={12} />
          Reasoning / Thinking
        </span>
        {open ? <ChevronDown size={13} /> : <ChevronRight size={13} />}
      </button>
      {open && <div className="thinking-content">{text}</div>}
    </div>
  );
}

function ToolCard({ item }: { item: Extract<StreamItem, { kind: "tool" }> }) {
  const [open, setOpen] = useState(true);
  const argPreview = JSON.stringify(item.arguments);

  return (
    <div className="tool-card">
      <div className="tool-head" onClick={() => setOpen((v) => !v)}>
        <div className="tool-head-left">
          {open ? <ChevronDown size={13} /> : <ChevronRight size={13} />}
          <ToolIcon name={item.name} />
          <span>
            turn {item.turn} · {item.name} ({argPreview.slice(0, 68)}
            {argPreview.length > 68 ? "..." : ""})
          </span>
        </div>
        <span className={`pill ${item.ok ? "ok" : "err"}`}>{item.ok ? "ok" : "error"}</span>
      </div>
      {open && (
        <div className="tool-body">
          {item.name === "write_file" && typeof item.arguments.content === "string" ? (
            <>
              <div style={{ color: "#93c5fd", marginBottom: 6 }}>
                File: {String(item.arguments.path ?? "")}
              </div>
              <div style={{ marginBottom: 6 }}>{item.observation}</div>
            </>
          ) : (
            item.observation || "(no output)"
          )}
        </div>
      )}
    </div>
  );
}

export function AgentStream({ items, livePhase, running, onSubmitPrompt }: AgentStreamProps) {
  const [draft, setDraft] = useState("");
  const endRef = useRef<HTMLDivElement>(null);

  useEffect(() => {
    endRef.current?.scrollIntoView({ behavior: "smooth" });
  }, [items, livePhase]);

  const submit = (e?: FormEvent) => {
    e?.preventDefault();
    if (!draft.trim() || running) return;
    const text = draft;
    setDraft("");
    onSubmitPrompt(text);
  };

  const onKeyDown = (e: KeyboardEvent<HTMLTextAreaElement>) => {
    if (e.key === "Enter" && !e.shiftKey) {
      e.preventDefault();
      submit();
    }
  };

  return (
    <section className="pane pane-left">
      <div className="stream">
        {items.length === 0 && !livePhase && (
          <div className="empty-state">
            <h2>Autonomous File &amp; Sandbox Agent</h2>
            <p>
              Ask for any script, module, API, or bug fix in plain English. The agent chooses
              filenames, writes code into the isolated sandbox, and tests it.
            </p>
          </div>
        )}

        {items.map((item) => {
          if (item.kind === "user") {
            return (
              <div key={item.id} className="msg user">
                <div className="msg-head">
                  <span>User</span>
                </div>
                <div className="msg-body">{item.content}</div>
              </div>
            );
          }

          if (item.kind === "assistant") {
            return (
              <div key={item.id} className="msg">
                <div className="msg-head">
                  <span>Assistant · turn {item.turn}</span>
                  {item.hasToolCall && <span className="pill accent">tool call</span>}
                </div>
                {item.thinking && <ThinkingBlock text={item.thinking} />}
                {item.content && <div className="msg-body">{item.content}</div>}
              </div>
            );
          }

          if (item.kind === "tool") {
            return <ToolCard key={item.id} item={item} />;
          }

          if (item.kind === "fold") {
            return (
              <div key={item.id} className="fold-badge">
                Context folded at turn {item.turn} → {item.tokens} tokens
              </div>
            );
          }

          return (
            <div key={item.id} className="msg error">
              <div className="msg-head">
                <span>Error</span>
              </div>
              <div className="msg-body">{item.message}</div>
            </div>
          );
        })}

        {livePhase && (
          <div className="live-phase">
            <Loader2 size={14} className="spin" />
            <span>{livePhase.label}</span>
          </div>
        )}

        <div ref={endRef} />
      </div>

      <form className="composer" onSubmit={submit}>
        <textarea
          value={draft}
          onChange={(e) => setDraft(e.target.value)}
          onKeyDown={onKeyDown}
          placeholder="Describe what you want built or fixed... (Enter to run, Shift+Enter for newline)"
        />
        <button className="primary" type="submit" disabled={running || !draft.trim()}>
          {running ? <Loader2 size={13} className="spin" /> : <Send size={13} />}
          {running ? "Running" : "Run"}
        </button>
      </form>
    </section>
  );
}
