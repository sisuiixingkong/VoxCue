import { contextBridge, ipcRenderer, webUtils } from 'electron';
import type {
  AppSettings,
  AudioTrackInfo,
  ChunkingMode,
  CloudAsrSettings,
  DeviceInfo,
  EngineInstallProgress,
  FunAsrStatus,
  LanguageMode,
  LlmSettings,
  LlmTaskProgress,
  LlmTaskResult,
  ManagedEngineId,
  ModelCatalogItem,
  ModelPullProgress,
  ProgressEvent,
  Qwen3SidecarStatus,
  SubtitleAlignMode,
  SubtitleSegment,
  ThemeMode,
} from '../core/types';
import type { PipelineRunOutput } from '../core/pipeline';
import type { WaveformPeaksResult } from '../core/wav-chunker';

export interface AlignerInfo {
  id: string;
  displayName: string;
  license: string;
  isExternalPlugin: boolean;
  supportedLanguages: LanguageMode[];
  description: string;
  available: boolean;
  reason?: string;
  location?: string;
}

export interface AutoSubApi {
  getFilePath: (file: File) => string;
  getSettings: () => Promise<AppSettings>;
  saveSettings: (next: AppSettings) => Promise<AppSettings>;
  setTheme: (theme: ThemeMode) => Promise<void>;
  getQwen3Status: () => Promise<Qwen3SidecarStatus>;
  getFunAsrStatus: () => Promise<FunAsrStatus>;
  installEngine: (engine: ManagedEngineId) => Promise<{ ok: boolean }>;
  cancelEngineInstall: (engine: ManagedEngineId) => Promise<void>;
  pickMedia: () => Promise<string | null>;
  pickMediaBatch: () => Promise<string[]>;
  pickMediaFolder: () => Promise<string[]>;
  expandMediaPaths: (paths: string[]) => Promise<string[]>;
  probeAudioTracks: (filePath: string) => Promise<AudioTrackInfo[]>;
  pickScript: () => Promise<{
    filePath: string;
    text: string;
    lineCount: number;
    segments: SubtitleSegment[];
    hasTimestamps: boolean;
  } | null>;
  loadSubtitleFile: (filePath: string) => Promise<{
    filePath: string;
    text: string;
    lineCount: number;
    segments: SubtitleSegment[];
    hasTimestamps: boolean;
  }>;
  prepareWaveform: (params: {
    inputPath: string;
    audioStreamIndex?: number;
  }) => Promise<{
    wavPath: string;
    peaks: number[];
    durationSec: number;
    videoWidth?: number;
    videoHeight?: number;
  }>;
  pickFolder: (defaultPath?: string) => Promise<string | null>;
  pickPluginFile: () => Promise<string | null>;
  saveSubtitleDialog: (params: { defaultName: string; ext: 'ass' | 'srt' }) => Promise<string | null>;
  showInFolder: (filePath: string) => Promise<void>;
  openPath: (dirPath: string) => Promise<void>;
  listDevices: () => Promise<DeviceInfo[]>;
  listModels: () => Promise<{ directory: string; models: ModelCatalogItem[] }>;
  pullModel: (modelName: string) => Promise<{ ok: boolean; path: string }>;
  importLocalModel: (modelName: string) => Promise<{ ok: boolean; canceled?: boolean; path?: string; verified?: boolean }>;
  cancelPull: (modelName: string) => Promise<void>;
  removeModel: (modelName: string) => Promise<{ ok: boolean }>;
  clearCache: () => Promise<{ ok: boolean; dir: string; skipped?: number }>;
  listAligners: () => Promise<AlignerInfo[]>;
  checkAligner: (params: {
    alignerId: string;
    endpointUrl?: string;
    pluginPath?: string;
  }) => Promise<{ available: boolean; reason?: string; location?: string }>;
  getAudioPeaks: (wavPath: string, bucketCount?: number) => Promise<WaveformPeaksResult>;
  runPipeline: (params: {
    inputPath: string;
    language: LanguageMode;
    chunkingMode: ChunkingMode;
    alignerId?: string;
    outputDir?: string;
    referenceText?: string;
    existingSegments?: SubtitleSegment[];
    preserveLineCount?: boolean;
    alignMode?: SubtitleAlignMode;
    sceneSnapEnabled?: boolean;
    crossLingualUseLlm?: boolean;
    reuseWav?: boolean;
    audioStreamIndex?: number;
    saveNextToVideo?: boolean;
    exportEmptyTiming?: boolean;
  }) => Promise<PipelineRunOutput>;
  cancelPipeline: () => Promise<void>;
  exportSubtitle: (params: {
    segments: SubtitleSegment[];
    format: 'ass' | 'srt';
    targetPath: string;
    title: string;
    modelName?: string;
    alignerId?: string;
    playResX?: number;
    playResY?: number;
    emptyText?: boolean;
  }) => Promise<{ ok: boolean; path: string }>;
  onPipelineProgress: (cb: (ev: ProgressEvent) => void) => () => void;
  onModelPullProgress: (cb: (ev: ModelPullProgress) => void) => () => void;
  onEngineInstallProgress: (cb: (ev: EngineInstallProgress) => void) => () => void;
  runLlmTask: (params: {
    mode: 'proofread' | 'translate';
    segments: SubtitleSegment[];
    language: LanguageMode;
  }) => Promise<LlmTaskResult>;
  cancelLlmTask: () => Promise<void>;
  testLlm: (llm: LlmSettings) => Promise<{ ok: boolean; message: string }>;
  testCloudAsr: (cloudAsr: CloudAsrSettings) => Promise<{ ok: boolean; message: string }>;
  onLlmTaskProgress: (cb: (ev: LlmTaskProgress) => void) => () => void;
}

const api: AutoSubApi = {
  getFilePath: (file) => webUtils.getPathForFile(file),
  getSettings: () => ipcRenderer.invoke('settings:get'),
  saveSettings: (next) => ipcRenderer.invoke('settings:save', next),
  setTheme: (theme) => ipcRenderer.invoke('ui:setTheme', theme),
  getQwen3Status: () => ipcRenderer.invoke('qwen3:status'),
  getFunAsrStatus: () => ipcRenderer.invoke('funasr:status'),
  installEngine: (engine) => ipcRenderer.invoke('engines:install', engine),
  cancelEngineInstall: (engine) => ipcRenderer.invoke('engines:cancelInstall', engine),
  pickMedia: () => ipcRenderer.invoke('dialog:pickMedia'),
  pickMediaBatch: () => ipcRenderer.invoke('dialog:pickMediaBatch'),
  pickMediaFolder: () => ipcRenderer.invoke('dialog:pickMediaFolder'),
  expandMediaPaths: (paths) => ipcRenderer.invoke('media:expandPaths', paths),
  probeAudioTracks: (filePath) => ipcRenderer.invoke('media:probeAudioTracks', filePath),
  pickScript: () => ipcRenderer.invoke('dialog:pickScript'),
  loadSubtitleFile: (filePath) => ipcRenderer.invoke('subtitle:loadFile', filePath),
  prepareWaveform: (params) => ipcRenderer.invoke('media:prepareWaveform', params),
  pickFolder: (defaultPath) => ipcRenderer.invoke('dialog:pickFolder', defaultPath),
  pickPluginFile: () => ipcRenderer.invoke('dialog:pickPluginFile'),
  saveSubtitleDialog: (params) => ipcRenderer.invoke('dialog:saveSubtitle', params),
  showInFolder: (filePath) => ipcRenderer.invoke('shell:showInFolder', filePath),
  openPath: (dirPath) => ipcRenderer.invoke('shell:openPath', dirPath),
  listDevices: () => ipcRenderer.invoke('system:devices'),
  listModels: () => ipcRenderer.invoke('models:list'),
  pullModel: (modelName) => ipcRenderer.invoke('models:pull', modelName),
  importLocalModel: (modelName) => ipcRenderer.invoke('models:importLocal', modelName),
  cancelPull: (modelName) => ipcRenderer.invoke('models:cancelPull', modelName),
  removeModel: (modelName) => ipcRenderer.invoke('models:remove', modelName),
  clearCache: () => ipcRenderer.invoke('cache:clear'),
  listAligners: () => ipcRenderer.invoke('aligners:list'),
  checkAligner: (params) => ipcRenderer.invoke('aligners:check', params),
  getAudioPeaks: (wavPath, bucketCount) => ipcRenderer.invoke('audio:peaks', wavPath, bucketCount),
  runPipeline: (params) => ipcRenderer.invoke('pipeline:run', params),
  cancelPipeline: () => ipcRenderer.invoke('pipeline:cancel'),
  exportSubtitle: (params) => ipcRenderer.invoke('subtitle:export', params),
  onPipelineProgress: (cb) => {
    const handler = (_e: unknown, ev: ProgressEvent) => cb(ev);
    ipcRenderer.on('pipeline:progress', handler);
    return () => ipcRenderer.removeListener('pipeline:progress', handler);
  },
  onModelPullProgress: (cb) => {
    const handler = (_e: unknown, ev: ModelPullProgress) => cb(ev);
    ipcRenderer.on('models:pull-progress', handler);
    return () => ipcRenderer.removeListener('models:pull-progress', handler);
  },
  onEngineInstallProgress: (cb) => {
    const handler = (_e: unknown, ev: EngineInstallProgress) => cb(ev);
    ipcRenderer.on('engines:install-progress', handler);
    return () => ipcRenderer.removeListener('engines:install-progress', handler);
  },
  runLlmTask: (params) => ipcRenderer.invoke('ai:runLlmTask', params),
  cancelLlmTask: () => ipcRenderer.invoke('ai:cancelLlmTask'),
  testLlm: (llm) => ipcRenderer.invoke('ai:testLlm', llm),
  testCloudAsr: (cloudAsr) => ipcRenderer.invoke('ai:testCloudAsr', cloudAsr),
  onLlmTaskProgress: (cb) => {
    const handler = (_e: unknown, ev: LlmTaskProgress) => cb(ev);
    ipcRenderer.on('ai:llm-progress', handler);
    return () => ipcRenderer.removeListener('ai:llm-progress', handler);
  },
};

contextBridge.exposeInMainWorld('autosub', api);
