import { AgentConfig, BackendMode } from "../types";

interface SettingsDrawerProps {
  open: boolean;
  config: AgentConfig;
  onChange: (next: AgentConfig) => void;
}

export function SettingsDrawer({ open, config, onChange }: SettingsDrawerProps) {
  if (!open) return null;

  const update = <K extends keyof AgentConfig>(key: K, value: AgentConfig[K]) => {
    onChange({ ...config, [key]: value });
  };

  return (
    <section className="settings-bar">
      <div className="field">
        <label htmlFor="cfg-backend">Inference Backend</label>
        <select
          id="cfg-backend"
          value={config.backend}
          onChange={(e) => update("backend", e.target.value as BackendMode)}
        >
          <option value="local">Local Model Server (vLLM / llama.cpp / Ollama)</option>
          <option value="hf">Local HuggingFace + PEFT</option>
        </select>
      </div>

      <div className="field" style={{ minWidth: 205 }}>
        <label htmlFor="cfg-model">Model / Repo Name</label>
        <input
          id="cfg-model"
          type="text"
          value={config.modelName}
          onChange={(e) => update("modelName", e.target.value)}
        />
      </div>

      {config.backend === "local" ? (
        <>
          <div className="field" style={{ minWidth: 220 }}>
            <label htmlFor="cfg-baseurl">Server Endpoint URL</label>
            <input
              id="cfg-baseurl"
              type="text"
              value={config.baseUrl}
              onChange={(e) => update("baseUrl", e.target.value)}
            />
          </div>
          <div className="field" style={{ minWidth: 120 }}>
            <label htmlFor="cfg-apikey">Bearer Token (optional)</label>
            <input
              id="cfg-apikey"
              type="password"
              value={config.apiKey}
              onChange={(e) => update("apiKey", e.target.value)}
            />
          </div>
        </>
      ) : (
        <div className="field" style={{ minWidth: 210 }}>
          <label htmlFor="cfg-adapter">PEFT Adapter Path (optional)</label>
          <input
            id="cfg-adapter"
            type="text"
            placeholder="e.g. darshvit20/praxis-grpo-7b"
            value={config.adapterPath}
            onChange={(e) => update("adapterPath", e.target.value)}
          />
        </div>
      )}

      <div className="field" style={{ minWidth: 85 }}>
        <label htmlFor="cfg-turns">Max Turns</label>
        <input
          id="cfg-turns"
          type="number"
          min={1}
          max={20}
          value={config.maxTurns}
          onChange={(e) => update("maxTurns", Number(e.target.value) || 8)}
        />
      </div>

      <div className="field" style={{ minWidth: 105 }}>
        <label htmlFor="cfg-ctx">Max Context</label>
        <input
          id="cfg-ctx"
          type="number"
          min={256}
          max={32768}
          value={config.maxContextTokens}
          onChange={(e) => update("maxContextTokens", Number(e.target.value) || 1536)}
        />
      </div>
    </section>
  );
}
