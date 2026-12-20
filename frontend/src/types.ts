export type BackendMode = "local" | "hf";

export interface AgentConfig {
  backend: BackendMode;
  modelName: string;
  baseUrl: string;
  apiKey: string;
  adapterPath: string;
  maxTurns: number;
  maxContextTokens: number;
}

export interface WorkspaceFile {
  path: string;
  size: number;
}

export interface VerifyResult {
  passed: boolean;
  command: string;
  returncode: number;
  stdout: string;
  stderr: string;
}

export type StreamItem =
  | { id: string; kind: "user"; content: string }
  | {
      id: string;
      kind: "assistant";
      turn: number;
      content: string;
      thinking?: string;
      hasToolCall?: boolean;
    }
  | {
      id: string;
      kind: "tool";
      turn: number;
      name: string;
      arguments: Record<string, unknown>;
      ok: boolean;
      observation: string;
    }
  | { id: string; kind: "fold"; turn: number; tokens: number }
  | { id: string; kind: "error"; message: string };

export interface LivePhase {
  turn: number;
  phase: "thinking" | "tool";
  name?: string;
  label: string;
}

export interface ChatSessionSummary {
  id: string;
  title: string;
  created_at: string;
  updated_at: string;
  context_tokens: number;
}
