export type LanguageMode = 'ja' | 'en' | 'zh' | 'auto';
export type SubtitleAlignMode = 'auto' | 'phonetic' | 'cross-lingual';
export type ChunkingMode = 'adaptive' | 'vad';
export type DownloadMirror = 'hf-mirror' | 'huggingface';
export type ThemeMode = 'system' | 'light' | 'dark';

export interface WordTimestamp {
  text: string;
  /** Start time in seconds */
  start: number;
  /** End time in seconds */
  end: number;
  /** Optional confidence score in [0, 1] */
  confidence?: number;
}

export interface SubtitleSegment {
  text: string;
  /** Optional translated line (rendered as primary bilingual line in ASS/SRT) */
  translation?: string;
  /** Start time in seconds */
  start: number;
  /** End time in seconds */
  end: number;
  /** Optional token/word-level timestamps in seconds */
  tokens?: WordTimestamp[];
  /** Optional speaker index if diarization is enabled */
  speaker?: number;
  /** Optional detected language code (e.g. 'ja', 'en') */
  language?: string;
}

export interface AsrStats {
  loadTimeMs?: number;
  audioDurationSec?: number;
  processTimeMs?: number;
  rtfx?: number;
  rawStderr: string;
}

export interface AsrResult {
  file: string;
  text: string;
  language: LanguageMode;
  model: string;
  segments: SubtitleSegment[];
  tokens: WordTimestamp[];
  languages?: string[];
  stop?: string;
  untimed?: boolean;
  stats: AsrStats;
  raw?: unknown;
}

export interface StorageConfig {
  /** Directory where speech.cpp binary lives */
  speechBinPath: string;
  /** Directory where all AI models are stored (never defaults to C:\) */
  modelDir: string;
  /** Directory for temporary extracted audio and intermediate cache */
  cacheDir: string;
  /** Path to ffmpeg executable */
  ffmpegPath: string;
  /** Optional HTTP/HTTPS proxy URL (leave empty for direct mirror download) */
  proxyUrl?: string;
  /** Model download source: domestic hf-mirror (default, no proxy needed) or official huggingface */
  downloadMirror?: DownloadMirror;
  /** Optional Python executable path for local FunASR worker */
  pythonPath?: string;
  /** Optional path to sidecars/funasr_zh_worker.py */
  funasrScriptPath?: string;
}

export interface VadOptions {
  model: string;
  threshold: number;
  speechPadMs: number;
  minSilenceDurationMs: number;
  maxSpeechDurationS: number;
  minSpeechDurationMs: number;
}

export interface PostProcessOptions {
  /** Lead-in shift in milliseconds (subtracted from start, clamped >= 0) */
  leadInMs: number;
  /** Lead-out shift in milliseconds (added to end) */
  leadOutMs: number;
  /** Bridge gaps smaller than this (ms) to prevent subtitle flicker */
  mergeGapMs: number;
  /** Drop blank or ultra-short garbage fragments shorter than this (ms) */
  minDurationMs: number;
  /** Soft max characters per line for smart splitting (JA) */
  maxCharsJa: number;
  /** Soft max characters per line for smart splitting (EN/Latin) */
  maxCharsEn: number;
  /** Soft max duration in seconds before attempting token-based split */
  maxDurationSec: number;
  /** Minimum silence gap inside tokens (sec) to prefer splitting */
  splitPauseSec: number;
}

export type PipelineStage =
  | 'prepare'
  | 'model'
  | 'extract'
  | 'chunk'
  | 'asr'
  | 'align'
  | 'export'
  | 'done';

export interface ProgressEvent {
  stage: PipelineStage;
  /** 0..100 */
  percent: number;
  message: string;
  chunkIndex?: number;
  chunkTotal?: number;
}

export interface DeviceInfo {
  id: string;
  type: 'gpu' | 'igpu' | 'cpu' | string;
  label: string;
  memoryText?: string;
}

export interface ModelCatalogItem {
  name: string;
  displayName: string;
  role: string;
  task: string;
  languages: string[];
  type: string;
  fileName: string;
  sizeBytes: number;
  sizeMB: number;
  sha256?: string;
  url?: string;
  license: string;
  fetched: boolean;
  partialBytes: number;
  path?: string;
  recommended?: boolean;
  tier?: 'primary' | 'optional';
  badge?: string;
}

export interface ModelPullProgress {
  model: string;
  percent: number;
  downloadedMB: number;
  totalMB: number;
  speedMBps?: number;
  message: string;
  done?: boolean;
}

export type ManagedEngineId = 'qwen3' | 'funasr';

export interface EngineInstallProgress {
  engine: ManagedEngineId;
  percent: number;
  message: string;
  done?: boolean;
}

export interface Qwen3SidecarStatus {
  installed: boolean;
  running: boolean;
  endpoint: string;
  qwen3Dir: string;
  modelDir: string;
  pythonPath: string;
  device?: string;
  reason?: string;
}

export interface FunAsrStatus {
  installed: boolean;
  modelDir: string;
  reason?: string;
}

export interface AudioTrackInfo {
  audioIndex: number;
  streamIndex: number;
  codec: string;
  channels: number;
  channelLayout?: string;
  language?: string;
  title?: string;
  isDefault?: boolean;
}

export type LlmTargetLang = 'zh-CN' | 'zh-TW' | 'en' | 'ja';

export interface CloudAsrSettings {
  enabled: boolean;
  baseUrl: string;
  apiKey: string;
  model: string;
}

export interface LlmSettings {
  baseUrl: string;
  apiKey: string;
  model: string;
  targetLang: LlmTargetLang;
  customPrompt: string;
}

export interface LlmTaskProgress {
  mode: 'proofread' | 'translate';
  percent: number;
  message: string;
}

export interface LlmTaskResult {
  segments: SubtitleSegment[];
  changedCount: number;
  skippedLines: number;
}

export interface AppSettings {
  modelDir: string;
  cacheDir: string;
  speechBinPath: string;
  ffmpegPath: string;
  downloadMirror: DownloadMirror;
  proxyUrl: string;
  alignerId: string;
  asrModelOverride: string;
  qwen3Dir: string;
  qwen3AutoStart: boolean;
  qwen3Port: number;
  qwen3Endpoint: string;
  nyraEndpoint: string;
  nyraPluginPath: string;
  defaultChunking: ChunkingMode;
  targetChunkSec: number;
  saveNextToVideo: boolean;
  exportEmptyTiming: boolean;
  sceneSnapEnabled: boolean;
  crossLingualUseLlm: boolean;
  onboardingDismissed?: boolean;
  theme?: ThemeMode;
  postProcess: PostProcessOptions;
  cloudAsr: CloudAsrSettings;
  llm: LlmSettings;
}

export interface PipelineConfig {
  inputPath: string;
  language: LanguageMode;
  chunkingMode: ChunkingMode;
  targetChunkSec?: number;
  audioStreamIndex?: number;
  exportEmptyText?: boolean;
  outputAssPath: string;
  outputSrtPath?: string;
  outputRawJsonPath?: string;
  alignerId: string;
  alignerEndpointUrl?: string;
  alignerPluginPath?: string;
  referenceText?: string;
  /** Optional pre-existing timed subtitle segments to re-align directly without re-running ASR */
  existingSegments?: SubtitleSegment[];
  /** When true, keep 1-to-1 line boundaries & translations instead of re-splitting multi-sentence lines */
  preserveLineCount?: boolean;
  /** Subtitle alignment strategy: phonetic (same language), cross-lingual (speech-span DP + snap), or auto */
  alignMode?: SubtitleAlignMode;
  /** Snap subtitle start/end boundaries to nearby video scene cuts */
  sceneSnapEnabled?: boolean;
  /** Whether cross-lingual alignment may use configured LLM for semantic line mapping */
  crossLingualUseLlm?: boolean;
  /** Optional LLM settings for semantic cross-lingual alignment */
  llm?: LlmSettings;
  device?: string;
  threads?: number;
  storage: StorageConfig;
  vad: VadOptions;
  postProcess: PostProcessOptions;
  /** Optional custom ASR model override */
  asrModelOverride?: string;
  /** Optional cloud OpenAI-compatible ASR configuration */
  cloudAsr?: CloudAsrSettings;
  /** Optional prompt/keywords hint for supported models */
  prompt?: string;
  /** Whether to reuse existing extracted WAV in cacheDir */
  reuseWav?: boolean;
}

export const DEFAULT_ASR_MODELS: Record<LanguageMode, string> = {
  ja: 'haas-ja-v1.5',
  en: 'parakeet-tdt-0.6b-v3',
  zh: 'qwen3-asr-0.6b',
  auto: 'qwen3-asr-0.6b',
};

/**
 * Per-model timing calibration applied ONLY in passthrough mode (when no external
 * forced aligner is used). Haas-ja-v1.5 TDT emits first-token timestamps roughly
 * ~380–420ms after acoustic speech onset; offsetting leadInMs aligns starts to audio.
 */
export const MODEL_PASSTHROUGH_TIMING: Partial<
  Record<string, Partial<Pick<PostProcessOptions, 'leadInMs' | 'leadOutMs'>>>
> = {
  'haas-ja-v1.5': { leadInMs: 400, leadOutMs: 100 },
};

export const DEFAULT_STORAGE_CONFIG: StorageConfig = {
  speechBinPath: 'speech.exe',
  modelDir: 'models',
  cacheDir: 'work',
  ffmpegPath: 'ffmpeg.exe',
  downloadMirror: 'hf-mirror',
  proxyUrl: '',
};

export const DEFAULT_VAD_OPTIONS: VadOptions = {
  model: 'silero-vad',
  threshold: 0.5,
  speechPadMs: 150,
  minSilenceDurationMs: 350,
  maxSpeechDurationS: 10,
  minSpeechDurationMs: 250,
};

export const DEFAULT_POST_PROCESS_OPTIONS: PostProcessOptions = {
  leadInMs: 50,
  leadOutMs: 150,
  mergeGapMs: 150,
  minDurationMs: 80,
  maxCharsJa: 26,
  maxCharsEn: 46,
  maxDurationSec: 6.5,
  splitPauseSec: 0.3,
};

export const DEFAULT_APP_SETTINGS: AppSettings = {
  modelDir: DEFAULT_STORAGE_CONFIG.modelDir,
  cacheDir: DEFAULT_STORAGE_CONFIG.cacheDir,
  speechBinPath: DEFAULT_STORAGE_CONFIG.speechBinPath,
  ffmpegPath: DEFAULT_STORAGE_CONFIG.ffmpegPath,
  downloadMirror: 'hf-mirror',
  proxyUrl: '',
  alignerId: 'passthrough',
  asrModelOverride: '',
  qwen3Dir: 'qwen3-aligner',
  qwen3AutoStart: true,
  qwen3Port: 18787,
  qwen3Endpoint: '',
  nyraEndpoint: '',
  nyraPluginPath: '',
  defaultChunking: 'adaptive',
  targetChunkSec: 28,
  saveNextToVideo: true,
  exportEmptyTiming: false,
  sceneSnapEnabled: true,
  crossLingualUseLlm: false,
  onboardingDismissed: false,
  theme: 'system',
  postProcess: { ...DEFAULT_POST_PROCESS_OPTIONS },
  cloudAsr: {
    enabled: false,
    baseUrl: 'https://api.groq.com/openai/v1',
    apiKey: '',
    model: 'whisper-large-v3-turbo',
  },
  llm: {
    baseUrl: 'https://api.deepseek.com/v1',
    apiKey: '',
    model: 'deepseek-chat',
    targetLang: 'zh-CN',
    customPrompt: '',
  },
};
