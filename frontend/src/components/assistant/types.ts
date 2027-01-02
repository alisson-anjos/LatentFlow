export interface ToolCall { id: string; name: string; args: Record<string, unknown>; action?: boolean }

export interface AssistantMessage {
  role: 'user' | 'assistant' | 'tool';
  content: string;
  calls?: ToolCall[];
  call_id?: string;
  name?: string;
  images?: string[];
}

export interface ThreadState { thread: string; messages: AssistantMessage[]; pending: ToolCall[]; busy?: boolean; error?: string | null }

export interface ModelList { models: string[]; default: string; error: string | null }

export interface AssistantSettings {
  context_tokens?: number;
  thinking?: boolean;
  dynamic_vram?: 'off' | 'auto' | 'full';
  reply_tokens?: number;
  enabled: boolean;
  provider: 'ollama' | 'lmstudio' | 'openai' | 'anthropic' | 'local' | 'local_transformers';
  model: string;
  history_scope: 'tab' | 'global';
  approval: 'ask' | 'canvas' | 'all';
  vision: boolean;
  research: boolean;
  hf_mcp: boolean;
  search_engine: 'none' | 'searxng' | 'brave' | 'tavily' | 'google' | 'keenable';
  search_url: string;
  search_cx: string;
  has_search_key: boolean;
}

export interface McpServerItem {
  name: string;
  transport: 'http' | 'stdio';
  url: string;
  enabled: boolean;
  read_only: boolean;
  source: 'builtin' | 'ui' | 'file';
  description: string;
  has_auth: boolean;
}
