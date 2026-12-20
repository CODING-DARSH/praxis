import { useCallback, useEffect, useState } from "react";
import { AgentStream } from "./components/AgentStream";
import { ChatSidebar } from "./components/ChatSidebar";
import { Header } from "./components/Header";
import { SettingsDrawer } from "./components/SettingsDrawer";
import { WorkspacePane } from "./components/WorkspacePane";
import {
  AgentConfig,
  ChatSessionSummary,
  LivePhase,
  StreamItem,
  VerifyResult,
  WorkspaceFile,
} from "./types";

const DEFAULT_CONFIG: AgentConfig = {
  backend: "local",
  modelName: "darshvit20/praxis-grpo-7b",
  baseUrl: "http://localhost:8000/v1",
  apiKey: "EMPTY",
  adapterPath: "",
  maxTurns: 8,
  maxContextTokens: 1536,
};

function uid() {
  return `${Date.now()}-${Math.random().toString(36).slice(2, 8)}`;
}

export default function App() {
  const [cppEngine, setCppEngine] = useState<boolean | null>(null);
  const [sessionId, setSessionId] = useState<string | null>(null);
  const [sessions, setSessions] = useState<ChatSessionSummary[]>([]);
  const [searchQuery, setSearchQuery] = useState("");
  const [config, setConfig] = useState<AgentConfig>(DEFAULT_CONFIG);
  const [settingsOpen, setSettingsOpen] = useState(false);

  const [tokens, setTokens] = useState(0);
  const [items, setItems] = useState<StreamItem[]>([]);
  const [livePhase, setLivePhase] = useState<LivePhase | null>(null);
  const [running, setRunning] = useState(false);

  const [files, setFiles] = useState<WorkspaceFile[]>([]);
  const [activeFile, setActiveFile] = useState<string | null>(null);
  const [editorContent, setEditorContent] = useState("");
  const [dirty, setDirty] = useState(false);

  const [verifyMode, setVerifyMode] = useState<"auto" | "python">("auto");
  const [verifying, setVerifying] = useState(false);
  const [verifyResult, setVerifyResult] = useState<VerifyResult | null>(null);

  const openFile = useCallback(async (sid: string, path: string) => {
    const res = await fetch(`/api/file/${sid}?path=${encodeURIComponent(path)}`);
    if (!res.ok) return;
    const data = await res.json();
    setActiveFile(data.path);
    setEditorContent(data.content);
    setDirty(false);
  }, []);

  const refreshSessions = useCallback(async (query = "") => {
    const url = query.trim()
      ? `/api/sessions?q=${encodeURIComponent(query.trim())}`
      : "/api/sessions";
    const res = await fetch(url);
    if (!res.ok) return;
    const data = await res.json();
    setSessions(data.sessions || []);
  }, []);

  const refreshFiles = useCallback(
    async (sid: string, currentActive: string | null) => {
      const res = await fetch(`/api/files/${sid}`);
      if (!res.ok) return;
      const data = await res.json();
      const nextFiles: WorkspaceFile[] = data.files || [];
      setFiles(nextFiles);
      if (nextFiles.length > 0) {
        const target =
          currentActive && nextFiles.some((f) => f.path === currentActive)
            ? currentActive
            : nextFiles[0].path;
        await openFile(sid, target);
      }
    },
    [openFile]
  );

  const selectSession = useCallback(
    async (sid: string) => {
      const res = await fetch(`/api/session/${sid}`);
      if (!res.ok) return;
      const data = await res.json();
      setSessionId(sid);
      setItems(data.items || []);
      setLivePhase(null);
      setTokens(data.session?.context_tokens || 0);
      const nextFiles: WorkspaceFile[] = data.files || [];
      setFiles(nextFiles);
      setVerifyResult(null);
      if (nextFiles.length > 0) {
        await openFile(sid, nextFiles[0].path);
      } else {
        setActiveFile(null);
        setEditorContent("");
        setDirty(false);
      }
    },
    [openFile]
  );

  const createSession = useCallback(async () => {
    const res = await fetch("/api/session", { method: "POST" });
    const data = await res.json();
    setSessionId(data.session_id);
    setItems([]);
    setLivePhase(null);
    setTokens(0);
    setFiles([]);
    setActiveFile(null);
    setEditorContent("");
    setDirty(false);
    setVerifyResult(null);
    await refreshSessions(searchQuery);
  }, [refreshSessions, searchQuery]);

  const handleDeleteSession = useCallback(
    async (sid: string) => {
      await fetch(`/api/session/${sid}`, { method: "DELETE" });
      await refreshSessions(searchQuery);
      if (sid === sessionId) {
        await createSession();
      }
    },
    [createSession, refreshSessions, searchQuery, sessionId]
  );

  useEffect(() => {
    fetch("/api/health")
      .then((r) => r.json())
      .then((d) => setCppEngine(Boolean(d.cpp_engine)))
      .catch(() => setCppEngine(false));

    (async () => {
      const res = await fetch("/api/sessions");
      const data = await res.json();
      const existing: ChatSessionSummary[] = data.sessions || [];
      setSessions(existing);
      if (existing.length > 0) {
        await selectSession(existing[0].id);
      } else {
        await createSession();
      }
    })();
  }, [createSession, selectSession]);

  useEffect(() => {
    refreshSessions(searchQuery);
  }, [refreshSessions, searchQuery]);

  const handleSaveFile = async () => {
    if (!sessionId || !activeFile) return;
    const res = await fetch(`/api/file/${sessionId}`, {
      method: "PUT",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ path: activeFile, content: editorContent }),
    });
    if (res.ok) {
      const data = await res.json();
      setFiles(data.files || []);
      setDirty(false);
    }
  };

  const handleCreateFile = async () => {
    if (!sessionId) return;
    const name = window.prompt("Enter relative file path (e.g. main.py or tests/test_main.py):");
    if (!name || !name.trim()) return;
    const clean = name.trim();
    const res = await fetch(`/api/file/${sessionId}`, {
      method: "PUT",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ path: clean, content: "" }),
    });
    if (res.ok) {
      const data = await res.json();
      setFiles(data.files || []);
      await openFile(sessionId, clean);
    }
  };

  const handleVerify = async () => {
    if (!sessionId) return;
    if (dirty && activeFile) {
      await handleSaveFile();
    }
    setVerifying(true);
    try {
      const res = await fetch(`/api/verify/${sessionId}`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ command_mode: verifyMode, entry_file: activeFile }),
      });
      const data: VerifyResult = await res.json();
      setVerifyResult(data);
    } catch (err) {
      setVerifyResult({
        passed: false,
        command: "verify",
        returncode: 1,
        stdout: "",
        stderr: String(err),
      });
    } finally {
      setVerifying(false);
    }
  };

  const handleRunPrompt = async (prompt: string) => {
    if (!sessionId || running) return;
    setRunning(true);
    setItems((prev) => [...prev, { id: uid(), kind: "user", content: prompt }]);

    try {
      const res = await fetch("/api/run", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          session_id: sessionId,
          prompt,
          backend: config.backend,
          model_name: config.modelName.trim(),
          base_url: config.baseUrl.trim(),
          api_key: config.apiKey,
          adapter_path: config.adapterPath.trim() || null,
          max_turns: config.maxTurns,
          max_context_tokens: config.maxContextTokens,
        }),
      });
      if (!res.ok || !res.body) {
        throw new Error(`HTTP ${res.status}`);
      }

      const reader = res.body.getReader();
      const decoder = new TextDecoder();
      let buffer = "";
      let trackedActive = activeFile;

      while (true) {
        const { value, done } = await reader.read();
        if (done) break;
        buffer += decoder.decode(value, { stream: true });
        const frames = buffer.split("\n\n");
        buffer = frames.pop() || "";

        for (const frame of frames) {
          let eventName = "message";
          let dataLine = "";
          for (const line of frame.split("\n")) {
            if (line.startsWith("event:")) eventName = line.slice(6).trim();
            else if (line.startsWith("data:")) dataLine += line.slice(5).trim();
          }
          if (!dataLine) continue;
          const data = JSON.parse(dataLine);

          if (eventName === "session") {
            refreshSessions(searchQuery);
          } else if (eventName === "status") {
            setTokens(data.tokens || 0);
          } else if (eventName === "phase") {
            setLivePhase(data as LivePhase);
          } else if (eventName === "assistant") {
            setTokens(data.tokens || 0);
            if (data.content || data.thinking) {
              setItems((prev) => [
                ...prev,
                {
                  id: uid(),
                  kind: "assistant",
                  turn: data.turn,
                  content: data.content || "",
                  thinking: data.thinking || "",
                  hasToolCall: Boolean(data.has_tool_call),
                },
              ]);
            }
          } else if (eventName === "tool") {
            setItems((prev) => [
              ...prev,
              {
                id: uid(),
                kind: "tool",
                turn: data.turn,
                name: data.name,
                arguments: data.arguments || {},
                ok: Boolean(data.ok),
                observation: data.observation || "",
              },
            ]);
          } else if (eventName === "fold") {
            setTokens(data.tokens || 0);
            setItems((prev) => [
              ...prev,
              { id: uid(), kind: "fold", turn: data.turn, tokens: data.tokens || 0 },
            ]);
          } else if (eventName === "files") {
            const nextFiles: WorkspaceFile[] = data.files || [];
            setFiles(nextFiles);
            if (nextFiles.length > 0) {
              const target =
                trackedActive && nextFiles.some((f) => f.path === trackedActive)
                  ? trackedActive
                  : nextFiles[0].path;
              trackedActive = target;
              await openFile(sessionId, target);
            }
          } else if (eventName === "done") {
            setTokens(data.tokens || 0);
            setLivePhase(null);
            refreshSessions(searchQuery);
          } else if (eventName === "error") {
            setLivePhase(null);
            setItems((prev) => [
              ...prev,
              { id: uid(), kind: "error", message: data.message || "Unknown error" },
            ]);
          }
        }
      }
    } catch (err) {
      setLivePhase(null);
      setItems((prev) => [...prev, { id: uid(), kind: "error", message: String(err) }]);
    } finally {
      setLivePhase(null);
      setRunning(false);
    }
  };

  return (
    <div className="app-shell">
      <Header
        cppEngine={cppEngine}
        sessionId={sessionId}
        tokens={tokens}
        maxTokens={config.maxContextTokens}
        settingsOpen={settingsOpen}
        onToggleSettings={() => setSettingsOpen((v) => !v)}
        onNewSession={createSession}
      />

      <SettingsDrawer open={settingsOpen} config={config} onChange={setConfig} />

      <main>
        <ChatSidebar
          sessions={sessions}
          activeSessionId={sessionId}
          searchQuery={searchQuery}
          onSearchChange={setSearchQuery}
          onSelectSession={selectSession}
          onNewSession={createSession}
          onDeleteSession={handleDeleteSession}
        />

        <AgentStream
          items={items}
          livePhase={livePhase}
          running={running}
          onSubmitPrompt={handleRunPrompt}
        />

        <WorkspacePane
          sessionId={sessionId}
          files={files}
          activeFile={activeFile}
          editorContent={editorContent}
          dirty={dirty}
          verifyMode={verifyMode}
          verifying={verifying}
          verifyResult={verifyResult}
          onSelectFile={(path) => sessionId && openFile(sessionId, path)}
          onChangeEditor={(val) => {
            setEditorContent(val);
            if (activeFile) setDirty(true);
          }}
          onSaveFile={handleSaveFile}
          onCreateFile={handleCreateFile}
          onRefreshFiles={() => sessionId && refreshFiles(sessionId, activeFile)}
          onChangeVerifyMode={setVerifyMode}
          onVerify={handleVerify}
        />
      </main>
    </div>
  );
}
