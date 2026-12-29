import { type ChildProcess, spawn, spawnSync } from 'node:child_process';
import { createReadStream, existsSync, mkdirSync, readdirSync, rmSync, statSync } from 'node:fs';
import { readFile, writeFile } from 'node:fs/promises';
import path from 'node:path';
import { Readable } from 'node:stream';
import {
  app,
  BrowserWindow,
  dialog,
  ipcMain,
  nativeTheme,
  protocol,
  safeStorage,
  shell,
} from 'electron';
import { createDefaultAlignerRegistry } from '../core/aligner/interface';
import {
  buildAssContent,
  buildSrtContent,
  parseAssSegments,
  parseSrtSegments,
} from '../core/ass-exporter';
import { runLlmSubtitleTask, testCloudAsrConnection, testLlmConnection } from '../core/cloud-ai';
import { isCrossLingualSubtitle } from '../core/cross-lingual-aligner';
import { installManagedEngine } from '../core/engine-installer';
import { runPipeline } from '../core/pipeline';
import {
  extractAudioWav,
  importLocalModelFile,
  listSpeechDevices,
  listSpeechModels,
  probeAudioTracks,
  probeVideoResolution,
  pullSpeechModel,
  removeSpeechModel,
} from '../core/speech-engine';
import type {
  AppSettings,
  ChunkingMode,
  CloudAsrSettings,
  EngineInstallProgress,
  FunAsrStatus,
  LanguageMode,
  LlmSettings,
  LlmTaskProgress,
  ManagedEngineId,
  ModelPullProgress,
  ProgressEvent,
  Qwen3SidecarStatus,
  StorageConfig,
  SubtitleAlignMode,
  SubtitleSegment,
  ThemeMode,
} from '../core/types';
import {
  DEFAULT_APP_SETTINGS,
  DEFAULT_ASR_MODELS,
  DEFAULT_VAD_OPTIONS,
} from '../core/types';
import { extractWaveformPeaks, isStandard16kMonoPcmWav } from '../core/wav-chunker';

// Keep all Electron cache, models, and settings inside the app directory (never C:\ drive)
const RESOURCE_ROOT = path.resolve(__dirname, '..');
const APP_ROOT = app.isPackaged ? path.dirname(process.execPath) : RESOURCE_ROOT;
const DEFAULT_MODEL_DIR = path.join(APP_ROOT, 'models');
const DEFAULT_CACHE_DIR = path.join(APP_ROOT, 'work');
const DEFAULT_QWEN3_DIR = path.join(APP_ROOT, 'qwen3-aligner');
const LOCAL_APPDATA_DIR = path.join(APP_ROOT, '.appdata');

function resolveDefaultBinary(name: string): string {
  const localBin = path.join(APP_ROOT, 'bin', name);
  return existsSync(localBin) ? localBin : name;
}
if (!existsSync(DEFAULT_MODEL_DIR)) {
  mkdirSync(DEFAULT_MODEL_DIR, { recursive: true });
}
if (!existsSync(LOCAL_APPDATA_DIR)) {
  mkdirSync(LOCAL_APPDATA_DIR, { recursive: true });
}
app.setPath('userData', LOCAL_APPDATA_DIR);
app.setPath('sessionData', path.join(LOCAL_APPDATA_DIR, 'session'));
app.setPath('crashDumps', path.join(LOCAL_APPDATA_DIR, 'crashDumps'));

const gotSingleInstanceLock = app.requestSingleInstanceLock();
if (!gotSingleInstanceLock) {
  app.quit();
}

protocol.registerSchemesAsPrivileged([
  {
    scheme: 'autosub-media',
    privileges: {
      standard: true,
      secure: true,
      stream: true,
      supportFetchAPI: true,
      bypassCSP: true,
    },
  },
]);

const SETTINGS_FILE = path.join(LOCAL_APPDATA_DIR, 'settings.json');
const QWEN3_SIDECAR_SCRIPT = path.join(RESOURCE_ROOT, 'sidecars', 'qwen3_aligner_server.py');
const FUNASR_WORKER_SCRIPT = path.join(RESOURCE_ROOT, 'sidecars', 'funasr_zh_worker.py');

let mainWindow: BrowserWindow | null = null;
let activePipelineController: AbortController | null = null;
let activeLlmController: AbortController | null = null;
const activePullControllers = new Map<string, AbortController>();
const activeEngineInstallControllers = new Map<ManagedEngineId, AbortController>();
let managedQwen3Proc: ChildProcess | null = null;
let managedQwen3Port = 0;
let currentThemeMode: ThemeMode = 'system';

function resolveDark(mode: ThemeMode): boolean {
  if (mode === 'dark') return true;
  if (mode === 'light') return false;
  return nativeTheme.shouldUseDarkColors;
}

function applyWindowTheme(mode: ThemeMode): void {
  currentThemeMode = mode;
  nativeTheme.themeSource = mode;
  const isDark = resolveDark(mode);
  if (mainWindow && !mainWindow.isDestroyed()) {
    mainWindow.setBackgroundColor(isDark ? '#0a0b0e' : '#f4f6fa');
    if (typeof mainWindow.setTitleBarOverlay === 'function') {
      mainWindow.setTitleBarOverlay({
        color: isDark ? '#0e1015' : '#ffffff',
        symbolColor: isDark ? '#94a3b8' : '#475569',
        height: 46,
      });
    }
  }
}

function sendToRenderer(channel: string, payload: unknown): void {
  if (mainWindow && !mainWindow.isDestroyed()) {
    mainWindow.webContents.send(channel, payload);
  }
}

function encryptSecret(plain: string): string {
  if (!plain) return '';
  if (plain.startsWith('enc:')) return plain;
  try {
    if (safeStorage.isEncryptionAvailable()) {
      return `enc:${safeStorage.encryptString(plain).toString('base64')}`;
    }
  } catch {
    // fall back to plain string if OS keyring is unavailable
  }
  return plain;
}

function decryptSecret(stored: string | undefined): string {
  if (!stored) return '';
  if (!stored.startsWith('enc:')) return stored;
  try {
    if (safeStorage.isEncryptionAvailable()) {
      return safeStorage.decryptString(Buffer.from(stored.slice(4), 'base64'));
    }
  } catch {
    return '';
  }
  return '';
}

async function loadSettings(): Promise<AppSettings> {
  const runtimeDefaults: AppSettings = {
    ...DEFAULT_APP_SETTINGS,
    modelDir: DEFAULT_MODEL_DIR,
    cacheDir: DEFAULT_CACHE_DIR,
    speechBinPath: resolveDefaultBinary('speech.exe'),
    ffmpegPath: resolveDefaultBinary('ffmpeg.exe'),
    qwen3Dir: DEFAULT_QWEN3_DIR,
    postProcess: { ...DEFAULT_APP_SETTINGS.postProcess },
    cloudAsr: { ...DEFAULT_APP_SETTINGS.cloudAsr },
    llm: { ...DEFAULT_APP_SETTINGS.llm },
  };
  try {
    if (existsSync(SETTINGS_FILE)) {
      const raw = await readFile(SETTINGS_FILE, 'utf8');
      const parsed = JSON.parse(raw.replace(/^\uFEFF/, '')) as Partial<AppSettings>;
      const merged: AppSettings = {
        ...runtimeDefaults,
        ...parsed,
        postProcess: {
          ...runtimeDefaults.postProcess,
          ...(parsed.postProcess ?? {}),
        },
        cloudAsr: {
          ...runtimeDefaults.cloudAsr,
          ...(parsed.cloudAsr ?? {}),
          apiKey: decryptSecret(parsed.cloudAsr?.apiKey),
        },
        llm: {
          ...runtimeDefaults.llm,
          ...(parsed.llm ?? {}),
          apiKey: decryptSecret(parsed.llm?.apiKey),
        },
      };
      let dirty = false;
      // Auto-migrate legacy default proxy setting to proxy-free domestic mirror
      if (!parsed.downloadMirror && parsed.proxyUrl === 'http://127.0.0.1:7897') {
        merged.downloadMirror = 'hf-mirror';
        merged.proxyUrl = '';
        dirty = true;
      }
      // Clear accidental proxy port entered into qwen3Endpoint
      if (merged.qwen3Endpoint === 'http://127.0.0.1:7897') {
        merged.qwen3Endpoint = '';
        dirty = true;
      }
      // Self-heal stale absolute paths after moving or renaming a portable folder
      if (
        merged.speechBinPath &&
        /[\\/]/.test(merged.speechBinPath) &&
        !existsSync(merged.speechBinPath) &&
        existsSync(runtimeDefaults.speechBinPath)
      ) {
        merged.speechBinPath = runtimeDefaults.speechBinPath;
        dirty = true;
      }
      if (
        merged.ffmpegPath &&
        /[\\/]/.test(merged.ffmpegPath) &&
        !existsSync(merged.ffmpegPath) &&
        existsSync(runtimeDefaults.ffmpegPath)
      ) {
        merged.ffmpegPath = runtimeDefaults.ffmpegPath;
        dirty = true;
      }
      if (
        merged.qwen3Dir &&
        !existsSync(merged.qwen3Dir) &&
        existsSync(DEFAULT_QWEN3_DIR)
      ) {
        merged.qwen3Dir = DEFAULT_QWEN3_DIR;
        dirty = true;
      }
      if (
        merged.modelDir &&
        !existsSync(merged.modelDir) &&
        existsSync(DEFAULT_MODEL_DIR)
      ) {
        merged.modelDir = DEFAULT_MODEL_DIR;
        dirty = true;
      }
      if (
        merged.cacheDir &&
        !existsSync(merged.cacheDir) &&
        existsSync(DEFAULT_CACHE_DIR)
      ) {
        merged.cacheDir = DEFAULT_CACHE_DIR;
        dirty = true;
      }
      if (dirty) {
        await saveSettings(merged);
      }
      return merged;
    }
  } catch {
    // fall back to defaults
  }
  return runtimeDefaults;
}

async function saveSettings(next: AppSettings): Promise<AppSettings> {
  const toPersist: AppSettings = {
    ...next,
    cloudAsr: {
      ...next.cloudAsr,
      apiKey: encryptSecret(next.cloudAsr?.apiKey ?? ''),
    },
    llm: {
      ...next.llm,
      apiKey: encryptSecret(next.llm?.apiKey ?? ''),
    },
  };
  await writeFile(SETTINGS_FILE, JSON.stringify(toPersist, null, 2), 'utf8');
  applyWindowTheme(next.theme ?? 'system');
  return next;
}

function toStorageConfig(settings: AppSettings): StorageConfig {
  const { pythonPath } = resolveQwen3Paths(settings);
  return {
    speechBinPath: settings.speechBinPath,
    modelDir: settings.modelDir,
    cacheDir: settings.cacheDir,
    ffmpegPath: settings.ffmpegPath,
    downloadMirror: settings.downloadMirror ?? 'hf-mirror',
    proxyUrl: settings.proxyUrl ?? '',
    pythonPath,
    funasrScriptPath: FUNASR_WORKER_SCRIPT,
  };
}

function getFunAsrStatus(settings: AppSettings): FunAsrStatus {
  const { qwen3Dir, pythonPath } = resolveQwen3Paths(settings);
  const modelsRoot = path.join(settings.modelDir, 'funasr');
  const required = [
    ['iic', 'speech_paraformer-large-vad-punc_asr_nat-zh-cn-16k-common-vocab8404-pytorch'],
    ['iic', 'speech_fsmn_vad_zh-cn-16k-common-pytorch'],
    ['iic', 'punc_ct-transformer_cn-en-common-vocab471067-large'],
  ];
  const existsModel = (org: string, name: string) =>
    [
      path.join(modelsRoot, 'models', `${org}--${name}`, 'snapshots', 'master'),
      path.join(modelsRoot, `${org}--${name}`, 'snapshots', 'master'),
      path.join(modelsRoot, org, name),
      path.join(modelsRoot, 'models', org, name),
      path.join(modelsRoot, 'hub', org, name),
      path.join(modelsRoot, name),
    ].some((dir) => existsSync(dir));

  if (!existsSync(pythonPath)) {
    return { installed: false, modelDir: modelsRoot, reason: `未找到 Python 环境：${pythonPath}` };
  }
  const funasrPkgDir = path.join(qwen3Dir, '.venv', 'Lib', 'site-packages', 'funasr');
  if (!existsSync(funasrPkgDir)) {
    return { installed: false, modelDir: modelsRoot, reason: `尚未安装 FunASR Python 依赖` };
  }
  if (!existsSync(FUNASR_WORKER_SCRIPT)) {
    return {
      installed: false,
      modelDir: modelsRoot,
      reason: `未找到中文识别脚本：${FUNASR_WORKER_SCRIPT}`,
    };
  }
  const missing = required.filter(([org, name]) => !existsModel(org, name));
  if (missing.length > 0) {
    return {
      installed: false,
      modelDir: modelsRoot,
      reason: `缺少中文模型组件（${missing.length} 个），路径：${modelsRoot}`,
    };
  }
  return { installed: true, modelDir: modelsRoot };
}

function resolveQwen3Paths(settings: AppSettings) {
  const qwen3Dir = settings.qwen3Dir || DEFAULT_APP_SETTINGS.qwen3Dir;
  const pythonPath = path.join(qwen3Dir, '.venv', 'Scripts', 'python.exe');
  const modelDir = path.join(qwen3Dir, 'models', 'Qwen', 'Qwen3-ForcedAligner-0.6B');
  const port = settings.qwen3Port || 18787;
  const endpoint =
    settings.qwen3Endpoint && settings.qwen3Endpoint.trim()
      ? settings.qwen3Endpoint.trim().replace(/\/+$/, '')
      : `http://127.0.0.1:${port}`;
  return { qwen3Dir, pythonPath, modelDir, port, endpoint };
}

async function probeQwen3Health(
  endpoint: string,
): Promise<{ ok: boolean; device?: string }> {
  const controller = new AbortController();
  const timer = setTimeout(() => controller.abort(), 1200);
  try {
    const res = await fetch(`${endpoint}/health`, { signal: controller.signal });
    if (!res.ok) return { ok: false };
    const data = (await res.json()) as { ok?: boolean; device?: string };
    return { ok: Boolean(data.ok), device: data.device };
  } catch {
    return { ok: false };
  } finally {
    clearTimeout(timer);
  }
}

async function getQwen3Status(settings: AppSettings): Promise<Qwen3SidecarStatus> {
  const { qwen3Dir, pythonPath, modelDir, endpoint } = resolveQwen3Paths(settings);
  const installed =
    existsSync(pythonPath) &&
    existsSync(path.join(modelDir, 'config.json')) &&
    existsSync(QWEN3_SIDECAR_SCRIPT);
  const health = await probeQwen3Health(endpoint);
  let reason: string | undefined;
  if (!installed) {
    if (!existsSync(pythonPath)) reason = `未找到 Python 环境：${pythonPath}`;
    else if (!existsSync(path.join(modelDir, 'config.json'))) reason = `未找到模型文件：${modelDir}`;
    else reason = `未找到侧车脚本：${QWEN3_SIDECAR_SCRIPT}`;
  }
  return {
    installed,
    running: health.ok,
    endpoint,
    qwen3Dir,
    modelDir,
    pythonPath,
    device: health.device,
    reason,
  };
}

function stopManagedQwen3(): void {
  const proc = managedQwen3Proc;
  if (!proc) return;
  const pid = proc.pid;
  managedQwen3Proc = null;
  managedQwen3Port = 0;

  if (process.platform === 'win32' && pid) {
    try {
      spawnSync('taskkill', ['/PID', String(pid), '/T', '/F'], {
        windowsHide: true,
        stdio: 'ignore',
      });
      return;
    } catch {
      // fall back to proc.kill()
    }
  }
  try {
    proc.kill();
  } catch {
    // ignore
  }
}

async function ensureQwen3Running(
  settings: AppSettings,
  onProgress?: (ev: ProgressEvent) => void,
  signal?: AbortSignal,
  progressBase = 85,
): Promise<string> {
  const status = await getQwen3Status(settings);
  if (status.running) return status.endpoint;
  if (settings.qwen3Endpoint && settings.qwen3Endpoint.trim()) {
    throw new Error(`无法连接到自定义的 Qwen3 对齐地址：${status.endpoint}`);
  }
  if (!status.installed) {
    throw new Error(`Qwen3-ForcedAligner 尚未就绪：${status.reason ?? '请检查安装目录'}`);
  }

  const { pythonPath, modelDir, port, qwen3Dir, endpoint } = resolveQwen3Paths(settings);
  const stage: ProgressEvent['stage'] = progressBase >= 50 ? 'align' : 'prepare';
  onProgress?.({
    stage,
    percent: progressBase,
    message: '正在自动启动本地 Qwen3 精对齐引擎（首次加载约 5–15 秒）…',
  });

  if (managedQwen3Proc && managedQwen3Port !== port) {
    stopManagedQwen3();
  }

  if (!managedQwen3Proc) {
    const cacheDir = path.join(qwen3Dir, 'models');
    managedQwen3Port = port;
    const proc = spawn(
      pythonPath,
      [QWEN3_SIDECAR_SCRIPT, '--model-dir', modelDir, '--port', String(port)],
      {
        windowsHide: true,
        stdio: 'ignore',
        env: {
          ...process.env,
          MODELSCOPE_CACHE: cacheDir,
          HF_HOME: cacheDir,
          TMP: cacheDir,
          TEMP: cacheDir,
          PYTHONUTF8: '1',
          PYTHONIOENCODING: 'utf-8',
          PYTHONUNBUFFERED: '1',
        },
      },
    );
    managedQwen3Proc = proc;
    proc.on('exit', () => {
      if (managedQwen3Proc === proc) {
        managedQwen3Proc = null;
        managedQwen3Port = 0;
      }
    });
  }

  const deadline = Date.now() + 55000;
  while (Date.now() < deadline) {
    if (signal?.aborted) {
      throw new Error('任务已取消');
    }
    const health = await probeQwen3Health(endpoint);
    if (health.ok) {
      onProgress?.({
        stage,
        percent: Math.min(99, progressBase + 2),
        message: `Qwen3 精对齐引擎已就绪（${health.device === 'cuda' ? 'GPU' : 'CPU'}）`,
      });
      return endpoint;
    }
    if (!managedQwen3Proc) {
      throw new Error(`Qwen3 精对齐引擎启动失败并提前退出，请检查目录：${qwen3Dir}`);
    }
    await new Promise((r) => setTimeout(r, 600));
  }

  throw new Error('等待 Qwen3 精对齐引擎启动超时（55s）。');
}

function getAlignerCreds(settings: AppSettings, alignerId: string) {
  if (alignerId === 'qwen3') {
    const { endpoint } = resolveQwen3Paths(settings);
    return {
      endpointUrl: endpoint,
      pluginPath: undefined,
    };
  }
  if (alignerId === 'nyra') {
    return {
      endpointUrl: settings.nyraEndpoint || undefined,
      pluginPath: settings.nyraPluginPath || undefined,
    };
  }
  return { endpointUrl: undefined, pluginPath: undefined };
}

async function loadSubtitleFilePayload(filePath: string) {
  const raw = await readFile(filePath, 'utf8');
  const clean = raw.replace(/^\uFEFF/, '');
  const lower = path.extname(filePath).toLowerCase();
  const segments =
    lower === '.ass'
      ? parseAssSegments(clean)
      : lower === '.srt'
        ? parseSrtSegments(clean)
        : [];
  const text =
    segments.length > 0
      ? segments.map((s) => s.text).join('\n')
      : clean
          .split(/\r?\n/)
          .map((l) => l.trim())
          .filter(Boolean)
          .join('\n');
  const lineCount =
    segments.length > 0
      ? segments.length
      : text.split(/\r?\n/).filter((l) => l.trim()).length;
  return {
    filePath,
    text,
    lineCount,
    segments,
    hasTimestamps: segments.length > 0,
  };
}

const MEDIA_EXTS = new Set([
  '.mkv',
  '.mp4',
  '.mov',
  '.avi',
  '.webm',
  '.wav',
  '.mp3',
  '.flac',
  '.m4a',
  '.ogg',
]);

function expandMediaPaths(rawPaths: string[]): string[] {
  const seen = new Set<string>();
  const out: string[] = [];
  const pushUnique = (p: string) => {
    const norm = path.normalize(p);
    const key = norm.toLowerCase();
    if (!seen.has(key)) {
      seen.add(key);
      out.push(norm);
    }
  };
  for (const raw of rawPaths) {
    if (!raw || !existsSync(raw)) continue;
    try {
      const st = statSync(raw);
      if (st.isDirectory()) {
        const entries = readdirSync(raw, { withFileTypes: true })
          .filter((e) => e.isFile() && MEDIA_EXTS.has(path.extname(e.name).toLowerCase()))
          .map((e) => e.name)
          .sort((a, b) => a.localeCompare(b, undefined, { numeric: true, sensitivity: 'base' }));
        for (const name of entries) {
          pushUnique(path.join(raw, name));
        }
      } else if (st.isFile() && MEDIA_EXTS.has(path.extname(raw).toLowerCase())) {
        pushUnique(raw);
      }
    } catch {
      // skip unreadable entries
    }
  }
  return out;
}

async function resolveOutputSubtitlePaths(
  inputPath: string,
  suffix: string,
  saveNextToVideo: boolean,
  fallbackOutDir: string,
): Promise<{ outputAssPath: string; outputSrtPath: string }> {
  const baseName = path.basename(inputPath, path.extname(inputPath));
  if (!saveNextToVideo) {
    if (!existsSync(fallbackOutDir)) mkdirSync(fallbackOutDir, { recursive: true });
    return {
      outputAssPath: path.join(fallbackOutDir, `${baseName}.${suffix}.ass`),
      outputSrtPath: path.join(fallbackOutDir, `${baseName}.${suffix}.srt`),
    };
  }
  const dir = path.dirname(inputPath);
  if (!existsSync(dir)) mkdirSync(dir, { recursive: true });
  const candidateAss = path.join(dir, `${baseName}.ass`);
  if (existsSync(candidateAss)) {
    try {
      const head = await readFile(candidateAss, 'utf8');
      const headerSlice = head.slice(0, 512);
      if (
        !headerSlice.includes('Script generated by VoxCue') &&
        !headerSlice.includes('Script generated by AutoSub-AI')
      ) {
        return {
          outputAssPath: path.join(dir, `${baseName}.VoxCue.ass`),
          outputSrtPath: path.join(dir, `${baseName}.VoxCue.srt`),
        };
      }
    } catch {
      return {
        outputAssPath: path.join(dir, `${baseName}.VoxCue.ass`),
        outputSrtPath: path.join(dir, `${baseName}.VoxCue.srt`),
      };
    }
  }
  return {
    outputAssPath: candidateAss,
    outputSrtPath: path.join(dir, `${baseName}.srt`),
  };
}

function getMimeType(filePath: string): string {
  const ext = path.extname(filePath).toLowerCase();
  if (ext === '.wav') return 'audio/wav';
  if (ext === '.mp3') return 'audio/mpeg';
  if (ext === '.flac') return 'audio/flac';
  if (ext === '.m4a' || ext === '.aac') return 'audio/mp4';
  if (ext === '.ogg') return 'audio/ogg';
  if (ext === '.mp4') return 'video/mp4';
  if (ext === '.mkv') return 'video/x-matroska';
  return 'application/octet-stream';
}

function registerMediaProtocol(): void {
  protocol.handle('autosub-media', (request) => {
    try {
      const url = new URL(request.url);
      const rawPath = url.searchParams.get('path');
      if (!rawPath) return new Response('Missing path', { status: 400 });
      const filePath = path.normalize(rawPath);
      const ext = path.extname(filePath).toLowerCase();
      if (!MEDIA_EXTS.has(ext) && ext !== '.aac') {
        return new Response('Forbidden media type', { status: 403 });
      }
      if (!existsSync(filePath)) return new Response('File not found', { status: 404 });
      const stat = statSync(filePath);
      const fileSize = stat.size;
      const mime = getMimeType(filePath);
      if (fileSize === 0) {
        return new Response(null, {
          status: 200,
          headers: {
            'Content-Type': mime,
            'Accept-Ranges': 'bytes',
            'Content-Length': '0',
          },
        });
      }
      const rangeHeader = request.headers.get('range');

      if (rangeHeader) {
        const match = rangeHeader.match(/bytes=(\d*)-(\d*)/);
        if (match) {
          let start: number;
          let end: number;
          if (!match[1] && match[2]) {
            const suffixLen = Number(match[2]);
            start = Math.max(0, fileSize - suffixLen);
            end = fileSize - 1;
          } else {
            start = match[1] ? Number(match[1]) : 0;
            end = match[2] ? Math.min(Number(match[2]), fileSize - 1) : fileSize - 1;
          }
          if (
            !Number.isFinite(start) ||
            !Number.isFinite(end) ||
            start < 0 ||
            start >= fileSize ||
            start > end
          ) {
            return new Response(null, {
              status: 416,
              headers: { 'Content-Range': `bytes */${fileSize}` },
            });
          }
          const nodeStream = createReadStream(filePath, { start, end });
          nodeStream.on('error', () => {});
          const webStream = Readable.toWeb(nodeStream) as ReadableStream;
          return new Response(webStream, {
            status: 206,
            headers: {
              'Content-Type': mime,
              'Accept-Ranges': 'bytes',
              'Content-Range': `bytes ${start}-${end}/${fileSize}`,
              'Content-Length': String(end - start + 1),
            },
          });
        }
      }

      const nodeStream = createReadStream(filePath);
      nodeStream.on('error', () => {});
      const webStream = Readable.toWeb(nodeStream) as ReadableStream;
      return new Response(webStream, {
        status: 200,
        headers: {
          'Content-Type': mime,
          'Accept-Ranges': 'bytes',
          'Content-Length': String(fileSize),
        },
      });
    } catch (err) {
      return new Response(String(err), { status: 500 });
    }
  });
}

function createWindow(initialTheme: ThemeMode = 'system'): void {
  currentThemeMode = initialTheme;
  nativeTheme.themeSource = initialTheme;
  const isDark = resolveDark(initialTheme);
  mainWindow = new BrowserWindow({
    width: 1340,
    height: 850,
    minWidth: 1024,
    minHeight: 680,
    backgroundColor: isDark ? '#0a0b0e' : '#f4f6fa',
    title: 'VoxCue 声轴',
    icon: path.join(RESOURCE_ROOT, 'assets', 'VoxCue.ico'),
    autoHideMenuBar: true,
    titleBarStyle: 'hidden',
    titleBarOverlay: {
      color: isDark ? '#0e1015' : '#ffffff',
      symbolColor: isDark ? '#94a3b8' : '#475569',
      height: 46,
    },
    webPreferences: {
      preload: path.join(__dirname, 'preload.cjs'),
      contextIsolation: true,
      nodeIntegration: false,
      sandbox: false,
    },
  });

  mainWindow.setMenuBarVisibility(false);
  mainWindow.loadFile(path.join(RESOURCE_ROOT, 'dist', 'index.html'));
  mainWindow.on('closed', () => {
    mainWindow = null;
  });
}

function registerIpcHandlers(): void {
  ipcMain.handle('settings:get', async () => loadSettings());
  ipcMain.handle('settings:save', async (_e, next: AppSettings) => saveSettings(next));
  ipcMain.handle('ui:setTheme', (_e, theme: ThemeMode) => {
    const mode: ThemeMode = theme === 'light' || theme === 'dark' ? theme : 'system';
    applyWindowTheme(mode);
  });

  ipcMain.handle('qwen3:status', async () => {
    const settings = await loadSettings();
    return getQwen3Status(settings);
  });

  ipcMain.handle('funasr:status', async () => {
    const settings = await loadSettings();
    return getFunAsrStatus(settings);
  });

  ipcMain.handle('engines:install', async (_e, engine: ManagedEngineId) => {
    if (engine !== 'qwen3' && engine !== 'funasr') {
      throw new Error(`未知引擎：${String(engine)}`);
    }
    if (activeEngineInstallControllers.size > 0) {
      throw new Error('当前已有引擎正在安装，请等待完成或先取消。');
    }
    const settings = await loadSettings();
    const { qwen3Dir } = resolveQwen3Paths(settings);
    const controller = new AbortController();
    activeEngineInstallControllers.set(engine, controller);
    try {
      await installManagedEngine(engine, {
        qwen3Dir,
        modelDir: settings.modelDir,
        uvBinPath: resolveDefaultBinary('uv.exe'),
        downloadMirror: settings.downloadMirror ?? 'hf-mirror',
        proxyUrl: settings.proxyUrl ?? '',
        signal: controller.signal,
        onProgress: (ev: EngineInstallProgress) => sendToRenderer('engines:install-progress', ev),
      });
      return { ok: true };
    } finally {
      activeEngineInstallControllers.delete(engine);
    }
  });

  ipcMain.handle('engines:cancelInstall', async (_e, engine: ManagedEngineId) => {
    const ctrl = activeEngineInstallControllers.get(engine);
    if (ctrl) {
      ctrl.abort();
      activeEngineInstallControllers.delete(engine);
    }
  });

  ipcMain.handle('dialog:pickMedia', async () => {
    if (!mainWindow) return null;
    const res = await dialog.showOpenDialog(mainWindow, {
      title: '选择视频或音频文件',
      properties: ['openFile'],
      filters: [
        {
          name: '音视频文件',
          extensions: ['mkv', 'mp4', 'mov', 'avi', 'webm', 'wav', 'mp3', 'flac', 'm4a', 'ogg'],
        },
        { name: '所有文件', extensions: ['*'] },
      ],
    });
    return res.canceled ? null : res.filePaths[0] ?? null;
  });

  ipcMain.handle('dialog:pickMediaBatch', async () => {
    if (!mainWindow) return [];
    const res = await dialog.showOpenDialog(mainWindow, {
      title: '选择视频或音频文件（可多选批量打轴）',
      properties: ['openFile', 'multiSelections'],
      filters: [
        {
          name: '音视频文件',
          extensions: ['mkv', 'mp4', 'mov', 'avi', 'webm', 'wav', 'mp3', 'flac', 'm4a', 'ogg'],
        },
        { name: '所有文件', extensions: ['*'] },
      ],
    });
    return res.canceled ? [] : expandMediaPaths(res.filePaths);
  });

  ipcMain.handle('dialog:pickMediaFolder', async () => {
    if (!mainWindow) return [];
    const res = await dialog.showOpenDialog(mainWindow, {
      title: '选择包含音视频的文件夹',
      properties: ['openDirectory'],
    });
    if (res.canceled || !res.filePaths[0]) return [];
    return expandMediaPaths([res.filePaths[0]]);
  });

  ipcMain.handle('media:expandPaths', async (_e, paths: string[]) => {
    return expandMediaPaths(Array.isArray(paths) ? paths : []);
  });

  ipcMain.handle('media:probeAudioTracks', async (_e, filePath: string) => {
    if (!filePath || !existsSync(filePath)) return [];
    const settings = await loadSettings();
    return probeAudioTracks(filePath, settings.ffmpegPath);
  });

  ipcMain.handle('dialog:pickScript', async () => {
    if (!mainWindow) return null;
    const res = await dialog.showOpenDialog(mainWindow, {
      title: '导入已有字幕或文稿（支持 .srt / .ass / .txt）',
      properties: ['openFile'],
      filters: [
        { name: '字幕 / 文稿文件', extensions: ['srt', 'ass', 'txt'] },
        { name: '所有文件', extensions: ['*'] },
      ],
    });
    if (res.canceled || !res.filePaths[0]) return null;
    return loadSubtitleFilePayload(res.filePaths[0]);
  });

  ipcMain.handle('subtitle:loadFile', async (_e, filePath: string) => {
    if (!filePath || !existsSync(filePath)) {
      throw new Error(`找不到字幕文件：${filePath}`);
    }
    return loadSubtitleFilePayload(filePath);
  });

  ipcMain.handle(
    'media:prepareWaveform',
    async (_e, params: { inputPath: string; audioStreamIndex?: number }) => {
      if (!params.inputPath || !existsSync(params.inputPath)) {
        throw new Error(`找不到音视频文件：${params.inputPath}`);
      }
      const settings = await loadSettings();
      if (!existsSync(settings.cacheDir)) {
        mkdirSync(settings.cacheDir, { recursive: true });
      }
      const audioStreamIndex = Math.max(0, Math.floor(params.audioStreamIndex ?? 0));
      const baseName = path.basename(params.inputPath, path.extname(params.inputPath));
      const isWav = path.extname(params.inputPath).toLowerCase() === '.wav';
      const canUseDirect = isWav && (await isStandard16kMonoPcmWav(params.inputPath));
      const wavPath = canUseDirect
        ? params.inputPath
        : audioStreamIndex > 0
          ? path.join(settings.cacheDir, `${baseName}.a${audioStreamIndex}.wav`)
          : path.join(settings.cacheDir, isWav ? `${baseName}.16k.wav` : `${baseName}.wav`);

      if (!canUseDirect && !existsSync(wavPath)) {
        await extractAudioWav(
          params.inputPath,
          wavPath,
          settings.ffmpegPath,
          undefined,
          audioStreamIndex,
        );
      }

      const [peakData, videoRes] = await Promise.all([
        extractWaveformPeaks(wavPath, 1600),
        probeVideoResolution(params.inputPath, settings.ffmpegPath),
      ]);
      return {
        wavPath,
        peaks: peakData.peaks,
        durationSec: peakData.durationSec,
        videoWidth: videoRes?.width,
        videoHeight: videoRes?.height,
      };
    },
  );

  ipcMain.handle('dialog:pickFolder', async (_e, defaultPath?: string) => {
    if (!mainWindow) return null;
    const res = await dialog.showOpenDialog(mainWindow, {
      title: '选择文件夹',
      defaultPath,
      properties: ['openDirectory', 'createDirectory'],
    });
    return res.canceled ? null : res.filePaths[0] ?? null;
  });

  ipcMain.handle('dialog:pickPluginFile', async () => {
    if (!mainWindow) return null;
    const res = await dialog.showOpenDialog(mainWindow, {
      title: '选择外部对齐插件可执行文件或脚本',
      properties: ['openFile'],
    });
    return res.canceled ? null : res.filePaths[0] ?? null;
  });

  ipcMain.handle(
    'dialog:saveSubtitle',
    async (_e, params: { defaultName: string; ext: 'ass' | 'srt' }) => {
      if (!mainWindow) return null;
      const res = await dialog.showSaveDialog(mainWindow, {
        title: `导出 .${params.ext} 字幕文件`,
        defaultPath: params.defaultName,
        filters: [{ name: `${params.ext.toUpperCase()} 字幕`, extensions: [params.ext] }],
      });
      return res.canceled ? null : res.filePath ?? null;
    },
  );

  ipcMain.handle('shell:showInFolder', async (_e, filePath: string) => {
    if (filePath && existsSync(filePath)) shell.showItemInFolder(filePath);
  });

  ipcMain.handle('shell:openPath', async (_e, dirPath: string) => {
    if (dirPath && existsSync(dirPath)) await shell.openPath(dirPath);
  });

  ipcMain.handle('system:devices', async () => {
    const settings = await loadSettings();
    return listSpeechDevices(toStorageConfig(settings));
  });

  ipcMain.handle('models:list', async () => {
    const settings = await loadSettings();
    return listSpeechModels(toStorageConfig(settings));
  });

  ipcMain.handle('models:pull', async (_e, modelName: string) => {
    const settings = await loadSettings();
    const controller = new AbortController();
    activePullControllers.set(modelName, controller);
    try {
      const modelPath = await pullSpeechModel(modelName, toStorageConfig(settings), {
        signal: controller.signal,
        onProgress: (p: ModelPullProgress) => sendToRenderer('models:pull-progress', p),
      });
      return { ok: true, path: modelPath };
    } finally {
      activePullControllers.delete(modelName);
    }
  });

  ipcMain.handle('models:importLocal', async (_e, modelName: string) => {
    if (!mainWindow) return { ok: false, canceled: true };
    const res = await dialog.showOpenDialog(mainWindow, {
      title: `导入 ${modelName} 离线模型文件（.gguf）`,
      properties: ['openFile'],
      filters: [{ name: 'GGUF 模型文件', extensions: ['gguf'] }],
    });
    if (res.canceled || !res.filePaths[0]) return { ok: false, canceled: true };
    const settings = await loadSettings();
    const imported = await importLocalModelFile(
      modelName,
      res.filePaths[0],
      toStorageConfig(settings),
    );
    return { ok: true, ...imported };
  });

  ipcMain.handle('models:cancelPull', async (_e, modelName: string) => {
    const ctrl = activePullControllers.get(modelName);
    if (ctrl) {
      ctrl.abort();
      activePullControllers.delete(modelName);
    }
  });

  ipcMain.handle('models:remove', async (_e, modelName: string) => {
    const settings = await loadSettings();
    await removeSpeechModel(modelName, toStorageConfig(settings));
    return { ok: true };
  });

  ipcMain.handle('cache:clear', async () => {
    if (activePipelineController) {
      throw new Error('当前有打轴任务正在运行，请等待完成或取消后再清理缓存。');
    }
    const settings = await loadSettings();
    const dir = settings.cacheDir;
    let skipped = 0;
    if (dir && existsSync(dir)) {
      for (const entry of readdirSync(dir)) {
        try {
          rmSync(path.join(dir, entry), { recursive: true, force: true });
        } catch {
          skipped++;
        }
      }
    } else if (dir) {
      mkdirSync(dir, { recursive: true });
    }
    return { ok: true, dir, skipped };
  });

  ipcMain.handle('aligners:list', async () => {
    const settings = await loadSettings();
    const reg = createDefaultAlignerRegistry();
    const list = reg.list();
    const qwen3Status = await getQwen3Status(settings);

    return Promise.all(
      list.map(async (p) => {
        if (p.id === 'qwen3') {
          const isManagedInstalled =
            !settings.qwen3Endpoint?.trim() && qwen3Status.installed;
          return {
            id: p.id,
            displayName: p.displayName,
            license: p.license,
            isExternalPlugin: p.isExternalPlugin,
            supportedLanguages: p.supportedLanguages,
            description: p.description,
            available: qwen3Status.running || isManagedInstalled,
            reason:
              qwen3Status.running || isManagedInstalled
                ? undefined
                : qwen3Status.reason,
            location: qwen3Status.endpoint,
          };
        }
        const creds = getAlignerCreds(settings, p.id);
        const availability = await p.checkAvailable({
          modelDir: settings.modelDir,
          ...creds,
        });
        return {
          id: p.id,
          displayName: p.displayName,
          license: p.license,
          isExternalPlugin: p.isExternalPlugin,
          supportedLanguages: p.supportedLanguages,
          description: p.description,
          available: availability.available,
          reason: availability.reason,
          location: availability.location,
        };
      }),
    );
  });

  ipcMain.handle(
    'aligners:check',
    async (
      _e,
      params: { alignerId: string; endpointUrl?: string; pluginPath?: string },
    ) => {
      const settings = await loadSettings();
      if (params.alignerId === 'qwen3' && !params.endpointUrl?.trim()) {
        const st = await getQwen3Status(settings);
        return {
          available: st.running || st.installed,
          reason: st.running || st.installed ? undefined : st.reason,
          location: st.running ? `${st.endpoint}（运行中）` : `已就绪，打轴时自动启动`,
        };
      }
      const reg = createDefaultAlignerRegistry();
      const plugin = reg.require(params.alignerId);
      return plugin.checkAvailable({
        modelDir: settings.modelDir,
        endpointUrl: params.endpointUrl,
        pluginPath: params.pluginPath,
      });
    },
  );

  ipcMain.handle('audio:peaks', async (_e, wavPath: string, bucketCount?: number) => {
    if (!wavPath || !existsSync(wavPath)) {
      throw new Error(`找不到音频文件：${wavPath}`);
    }
    return extractWaveformPeaks(wavPath, bucketCount ?? 1600);
  });

  ipcMain.handle(
    'pipeline:run',
    async (
      _e,
      params: {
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
      },
    ) => {
      if (activePipelineController) {
        throw new Error('当前已有打轴任务在运行，请等待完成或先取消。');
      }

      const settings = await loadSettings();
      const storage = toStorageConfig(settings);
      const controller = new AbortController();
      activePipelineController = controller;

      const emit = (ev: ProgressEvent) => sendToRenderer('pipeline:progress', ev);

      try {
        const alignerId = params.alignerId ?? settings.alignerId ?? 'passthrough';
        const hasScript = Boolean(params.referenceText && params.referenceText.trim());
        const hasExistingSegments = Boolean(
          params.existingSegments && params.existingSegments.length > 0,
        );
        const isCrossLingual =
          hasExistingSegments &&
          (params.alignMode === 'cross-lingual' ||
            (params.alignMode !== 'phonetic' &&
              isCrossLingualSubtitle(params.existingSegments!, params.language)));
        const skipAsr =
          !isCrossLingual && (hasScript || hasExistingSegments) && alignerId !== 'passthrough';

        const modelOverride = settings.asrModelOverride?.trim() || undefined;
        const effectiveAsrModel = modelOverride ?? DEFAULT_ASR_MODELS[params.language];

        // Stagger GPU VRAM: stop managed Qwen3 aligner BEFORE ASR starts so 8GB GPUs keep full headroom
        if (!skipAsr && managedQwen3Proc) {
          stopManagedQwen3();
        }

        const useCloudAsr = Boolean(settings.cloudAsr?.enabled && settings.cloudAsr.apiKey.trim());
        if (!skipAsr && !useCloudAsr) {
          if (effectiveAsrModel === 'paraformer-zh') {
            const st = getFunAsrStatus(settings);
            if (!st.installed) {
              throw new Error(`Paraformer-zh 中文引擎未就绪：${st.reason ?? '请检查模型目录'}`);
            }
          } else {
            const neededModel = effectiveAsrModel;
            const needsVad =
              params.chunkingMode === 'vad' || neededModel.startsWith('qwen3-asr');
            const modelsToEnsure = needsVad ? [neededModel, 'silero-vad'] : [neededModel];
            const catalog = await listSpeechModels(storage);
            for (const mName of modelsToEnsure) {
              const item = catalog.models.find((m) => m.name === mName);
              if (item && !item.fetched) {
                emit({
                  stage: 'model',
                  percent: 5,
                  message: `首次使用需下载 ${item.displayName}（约 ${item.sizeMB} MB）…`,
                });
                await pullSpeechModel(mName, storage, {
                  signal: controller.signal,
                  onProgress: (mp) => {
                    sendToRenderer('models:pull-progress', mp);
                    emit({
                      stage: 'model',
                      percent: Math.min(18, Math.round(5 + mp.percent * 0.13)),
                      message: mp.message,
                    });
                  },
                });
              }
            }
          }
        }

        const baseName = path.basename(params.inputPath, path.extname(params.inputPath));
        const outDir = params.outputDir ?? path.join(APP_ROOT, 'output');
        const suffix = isCrossLingual
          ? 'AI_SYNC'
          : hasScript || hasExistingSegments
            ? 'AI_ALIGN'
          : params.language === 'ja'
            ? 'AI_JA'
            : params.language === 'en'
              ? 'AI_EN'
              : params.language === 'zh'
                ? 'AI_ZH'
                : 'AI_AUTO';
        const saveNextToVideo = params.saveNextToVideo ?? settings.saveNextToVideo;
        const exportEmptyText = params.exportEmptyTiming ?? settings.exportEmptyTiming;
        const { outputAssPath, outputSrtPath } = await resolveOutputSubtitlePaths(
          params.inputPath,
          suffix,
          saveNextToVideo,
          outDir,
        );
        const outputRawJsonPath = path.join(storage.cacheDir, `${baseName}.asr.json`);

        const creds = getAlignerCreds(settings, alignerId);

        return await runPipeline(
          {
            inputPath: params.inputPath,
            language: params.language,
            chunkingMode: params.chunkingMode,
            targetChunkSec: settings.targetChunkSec,
            audioStreamIndex: params.audioStreamIndex ?? 0,
            exportEmptyText,
            outputAssPath,
            outputSrtPath,
            outputRawJsonPath,
            alignerId,
            asrModelOverride: effectiveAsrModel,
            cloudAsr: useCloudAsr ? settings.cloudAsr : undefined,
            alignerEndpointUrl: creds.endpointUrl,
            alignerPluginPath: creds.pluginPath,
            referenceText: params.referenceText,
            existingSegments: params.existingSegments,
            preserveLineCount: params.preserveLineCount,
            alignMode: params.alignMode,
            sceneSnapEnabled: params.sceneSnapEnabled ?? settings.sceneSnapEnabled,
            crossLingualUseLlm: params.crossLingualUseLlm ?? settings.crossLingualUseLlm,
            llm: settings.llm,
            reuseWav: params.reuseWav,
            storage,
            vad: { ...DEFAULT_VAD_OPTIONS },
            postProcess: { ...settings.postProcess },
          },
          {
            signal: controller.signal,
            onProgress: emit,
            beforeAlign: async (id) => {
              if (id === 'qwen3') {
                const endpointUrl = await ensureQwen3Running(
                  settings,
                  emit,
                  controller.signal,
                  skipAsr ? 52 : 85,
                );
                return { endpointUrl };
              }
            },
          },
        );
      } finally {
        activePipelineController = null;
      }
    },
  );

  ipcMain.handle('pipeline:cancel', async () => {
    if (activePipelineController) {
      activePipelineController.abort();
      activePipelineController = null;
    }
    stopManagedQwen3();
  });

  ipcMain.handle(
    'ai:runLlmTask',
    async (
      _e,
      params: {
        mode: 'proofread' | 'translate';
        segments: SubtitleSegment[];
        language: LanguageMode;
      },
    ) => {
      if (activeLlmController) {
        throw new Error('当前已有 AI 校对或翻译任务在运行，请等待完成或先取消。');
      }
      const settings = await loadSettings();
      const ctrl = new AbortController();
      activeLlmController = ctrl;
      try {
        return await runLlmSubtitleTask({
          mode: params.mode,
          segments: params.segments,
          language: params.language,
          llm: settings.llm,
          signal: ctrl.signal,
          onProgress: (ev: LlmTaskProgress) => sendToRenderer('ai:llm-progress', ev),
        });
      } finally {
        if (activeLlmController === ctrl) activeLlmController = null;
      }
    },
  );

  ipcMain.handle('ai:cancelLlmTask', async () => {
    if (activeLlmController) {
      activeLlmController.abort();
      activeLlmController = null;
    }
  });

  ipcMain.handle('ai:testLlm', async (_e, llm: LlmSettings) => {
    return testLlmConnection(llm);
  });

  ipcMain.handle('ai:testCloudAsr', async (_e, cloudAsr: CloudAsrSettings) => {
    return testCloudAsrConnection(cloudAsr);
  });

  ipcMain.handle(
    'subtitle:export',
    async (
      _e,
      params: {
        segments: SubtitleSegment[];
        format: 'ass' | 'srt';
        targetPath: string;
        title: string;
        modelName?: string;
        alignerId?: string;
        playResX?: number;
        playResY?: number;
        emptyText?: boolean;
      },
    ) => {
      const content =
        params.format === 'ass'
          ? buildAssContent(params.segments, {
              title: params.title,
              playResX: params.playResX,
              playResY: params.playResY,
              modelName: params.modelName,
              alignerId: params.alignerId,
              emptyText: params.emptyText,
            })
          : buildSrtContent(params.segments, { emptyText: params.emptyText });
      const dir = path.dirname(params.targetPath);
      if (!existsSync(dir)) mkdirSync(dir, { recursive: true });
      await writeFile(params.targetPath, content, 'utf8');
      return { ok: true, path: params.targetPath };
    },
  );
}

if (gotSingleInstanceLock) {
  app.on('second-instance', () => {
    if (mainWindow && !mainWindow.isDestroyed()) {
      if (mainWindow.isMinimized()) mainWindow.restore();
      mainWindow.focus();
    }
  });

  app.whenReady().then(async () => {
    registerMediaProtocol();
    registerIpcHandlers();
    const initialSettings = await loadSettings();
    createWindow(initialSettings.theme ?? 'system');

    nativeTheme.on('updated', () => {
      if (currentThemeMode === 'system') applyWindowTheme('system');
    });

    app.on('activate', () => {
      if (BrowserWindow.getAllWindows().length === 0) createWindow(currentThemeMode);
    });
  });
}

function cleanupAllBackgroundWork(): void {
  if (activePipelineController) {
    activePipelineController.abort();
    activePipelineController = null;
  }
  if (activeLlmController) {
    activeLlmController.abort();
    activeLlmController = null;
  }
  for (const ctrl of activePullControllers.values()) {
    ctrl.abort();
  }
  activePullControllers.clear();
  for (const ctrl of activeEngineInstallControllers.values()) {
    ctrl.abort();
  }
  activeEngineInstallControllers.clear();
  stopManagedQwen3();
}

app.on('before-quit', () => {
  cleanupAllBackgroundWork();
});

app.on('window-all-closed', () => {
  cleanupAllBackgroundWork();
  if (process.platform !== 'darwin') app.quit();
});
