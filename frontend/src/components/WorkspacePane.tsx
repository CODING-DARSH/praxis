import { Download, FileCode2, FilePlus2, FolderOpen, Play, RefreshCw, Save } from "lucide-react";
import { VerifyResult, WorkspaceFile } from "../types";

interface WorkspacePaneProps {
  sessionId: string | null;
  files: WorkspaceFile[];
  activeFile: string | null;
  editorContent: string;
  dirty: boolean;
  verifyMode: "auto" | "python";
  verifying: boolean;
  verifyResult: VerifyResult | null;
  onSelectFile: (path: string) => void;
  onChangeEditor: (content: string) => void;
  onSaveFile: () => void;
  onCreateFile: () => void;
  onRefreshFiles: () => void;
  onChangeVerifyMode: (mode: "auto" | "python") => void;
  onVerify: () => void;
}

export function WorkspacePane({
  sessionId,
  files,
  activeFile,
  editorContent,
  dirty,
  verifyMode,
  verifying,
  verifyResult,
  onSelectFile,
  onChangeEditor,
  onSaveFile,
  onCreateFile,
  onRefreshFiles,
  onChangeVerifyMode,
  onVerify,
}: WorkspacePaneProps) {
  const downloadZip = () => {
    if (!sessionId) return;
    window.location.href = `/api/download/${sessionId}`;
  };

  const downloadSingle = () => {
    if (!sessionId || !activeFile) return;
    window.location.href = `/api/download/${sessionId}?path=${encodeURIComponent(activeFile)}`;
  };

  return (
    <section className="pane pane-right">
      <div className="workspace-top">
        <span className="workspace-title">
          <FolderOpen size={14} />
          SANDBOX WORKSPACE
        </span>
        <div className="workspace-actions">
          <button type="button" onClick={onCreateFile}>
            <FilePlus2 size={13} />
            New File
          </button>
          <button type="button" onClick={onRefreshFiles}>
            <RefreshCw size={13} />
            Refresh
          </button>
          <button type="button" onClick={downloadZip} disabled={!sessionId || files.length === 0}>
            <Download size={13} />
            Download .zip
          </button>
        </div>
      </div>

      <div className="workspace-grid">
        <div className="file-tree">
          {files.length === 0 ? (
            <div style={{ color: "var(--dim)", fontSize: 11, padding: 8 }}>No files yet</div>
          ) : (
            files.map((f) => (
              <div
                key={f.path}
                className={`file-item${activeFile === f.path ? " active" : ""}`}
                onClick={() => onSelectFile(f.path)}
                title={f.path}
              >
                <span className="file-name">
                  <FileCode2 size={12} />
                  {f.path}
                </span>
                <span className="file-size">{f.size}B</span>
              </div>
            ))
          )}
        </div>

        <div className="editor-col">
          <div className="editor-toolbar">
            <span>{activeFile ? `${activeFile}${dirty ? " *" : ""}` : "No file selected"}</span>
            <div style={{ display: "flex", gap: 6 }}>
              <button type="button" onClick={onSaveFile} disabled={!activeFile}>
                <Save size={12} />
                Save
              </button>
              <button type="button" onClick={downloadSingle} disabled={!activeFile || !sessionId}>
                <Download size={12} />
                Download
              </button>
            </div>
          </div>
          <textarea
            className="editor-area"
            spellCheck={false}
            value={editorContent}
            onChange={(e) => onChangeEditor(e.target.value)}
            placeholder="Select a file from the left tree or create a new file to inspect and edit its contents."
          />
        </div>
      </div>

      <div className="verify-panel">
        <div className="verify-bar">
          <div className="verify-controls">
            <strong style={{ fontSize: 12 }}>Sandbox Verification</strong>
            <select
              value={verifyMode}
              onChange={(e) => onChangeVerifyMode(e.target.value as "auto" | "python")}
            >
              <option value="auto">Auto (pytest if tests exist, else python)</option>
              <option value="python">Run active file with python</option>
            </select>
            {verifying ? (
              <span className="pill warn">Running...</span>
            ) : verifyResult ? (
              <span className={`pill ${verifyResult.passed ? "ok" : "err"}`}>
                {verifyResult.passed ? "PASSED" : `FAILED (exit ${verifyResult.returncode})`}
              </span>
            ) : (
              <span className="pill">Idle</span>
            )}
          </div>
          <button className="success" type="button" onClick={onVerify} disabled={verifying || !sessionId}>
            <Play size={12} />
            Verify in Sandbox
          </button>
        </div>
        <div className="verify-output">
          {verifyResult
            ? `$ ${verifyResult.command}\n\n${verifyResult.stdout || ""}${
                verifyResult.stderr ? `\n[stderr]\n${verifyResult.stderr}` : ""
              }`
            : 'Click "Verify in Sandbox" to run tests or execute the active Python file inside the isolated session directory.'}
        </div>
      </div>
    </section>
  );
}
