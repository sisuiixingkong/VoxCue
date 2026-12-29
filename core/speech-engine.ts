import { type ChildProcess, spawn, spawnSync } from 'node:child_process';
import { createHash } from 'node:crypto';
import {
  copyFileSync,
  createReadStream,
  createWriteStream,
  existsSync,
  mkdirSync,
  renameSync,
  rmSync,
  statSync,
} from 'node:fs';
import path from 'node:path';
import { Readable } from 'node:stream';
import type {
  AsrResult,
  AsrStats,
  AudioTrackInfo,
  ChunkingMode,
  DeviceInfo,
  LanguageMode,
  ModelCatalogItem,
  ModelPullProgress,
  ProgressEvent,
  StorageConfig,
  SubtitleSegment,
  VadOptions,
  WordTimestamp,
} from './types';
import { DEFAULT_ASR_MODELS } from './types';
import { chunkWavAtEnergyValleys, sliceWavByRegions } from './wav-chunker';

interface SpeechCppJsonToken {
  start: number;
  end: number;
  text: string;
}

interface SpeechCppJsonSegment {
  start: number;
  end: number;
  text: string;
  speaker?: number;
}

interface SpeechCppJsonOutput {
  file: string;
  text: string;
  stop?: string;
  languages?: string[];
  segments?: SpeechCppJsonSegment[];
  regions?: SpeechCppJsonSegment[];
  tokens?: SpeechCppJsonToken[];
  untimed?: boolean;
}

export interface RunAsrOptions {
  wavPath: string;
  language: LanguageMode;
  storage: StorageConfig;
  vad: VadOptions;
  chunkingMode: ChunkingMode;
  targetChunkSec?: number;
  modelOverride?: string;
  device?: string;
  threads?: number;
  prompt?: string;
  signal?: AbortSignal;
  onStderrLine?: (line: string) => void;
  onProgress?: (event: ProgressEvent) => void;
}

const CORE_MODEL_META: Record<
  string,
  {
    displayName: string;
    role: string;
    license: string;
    recommended?: boolean;
    tier: 'primary' | 'optional';
    badge?: string;
  }
> = {
  'haas-ja-v1.5': {
    displayName: '日语主力（Haas-ja v1.5）',
    role: '日漫 / 日剧对白听写必装，实测 99.2% 覆盖率，几乎零幻觉',
    license: 'Apache-2.0',
    tier: 'primary',
    badge: '日漫/日剧必装',
    recommended: true,
  },
  'qwen3-asr-0.6b': {
    displayName: '中文/多语主力（Qwen3-ASR 0.6B）',
    role: '国语 / 粤语、中英日混说及 30 种语言听写必装',
    license: 'Apache-2.0',
    tier: 'primary',
    badge: '国语/混说必装',
    recommended: true,
  },
  'parakeet-tdt-0.6b-v3': {
    displayName: '英语主力（Parakeet-TDT v3）',
    role: '英美剧及 25 种欧洲语言极速听写必装，自带标点与时间戳',
    license: 'CC-BY-4.0',
    tier: 'primary',
    badge: '英美剧必装',
    recommended: true,
  },
  'silero-vad': {
    displayName: '人声静音检测（Silero VAD）（一般不用）',
    role: '仅「纯人声播客/会议模式」需要，普通影视与动漫打轴无需下载（1.2 MB）',
    license: 'MIT',
    tier: 'optional',
    badge: '仅播客模式',
    recommended: false,
  },
  'haas-ja-v1.0-dialogue': {
    displayName: '日语客服对话版（Haas-ja v1.0-dialogue）（一般不用）',
    role: '降噪极强，仅适合播客/访谈；动漫与日剧请用上方 Haas-ja v1.5',
    license: 'Apache-2.0',
    tier: 'optional',
    badge: '备选 · 访谈',
    recommended: false,
  },
};

const CORE_MODEL_ORDER = [
  'haas-ja-v1.5',
  'qwen3-asr-0.6b',
  'parakeet-tdt-0.6b-v3',
  'silero-vad',
  'haas-ja-v1.0-dialogue',
];

function parseStderrStats(stderr: string): AsrStats {
  const stats: AsrStats = { rawStderr: stderr };

  const loadMatch = stderr.match(/Loaded\s+.+?\s+in\s+([\d.]+)\s*s/i);
  if (loadMatch) {
    stats.loadTimeMs = Math.round(Number(loadMatch[1]) * 1000);
  }

  const batchMatch = stderr.match(
    /\d+\s+files?,\s*([\d.]+)\s*s\s+of\s+audio\s+in\s+([\d.]+)\s*s,\s*RTFx\s+([\d.]+)/i,
  );
  if (batchMatch) {
    stats.audioDurationSec = Number(batchMatch[1]);
    stats.processTimeMs = Math.round(Number(batchMatch[2]) * 1000);
    stats.rtfx = Number(batchMatch[3]);
    return stats;
  }

  let totalAudio = 0;
  let totalProc = 0;
  let matchedAny = false;
  const runRe = /([\d.]+)\s*s\s+of\s+audio\s+in\s+([\d.]+)\s*s,\s*RTFx\s+([\d.]+)/gi;
  for (const m of stderr.matchAll(runRe)) {
    matchedAny = true;
    totalAudio += Number(m[1]);
    totalProc += Number(m[2]);
  }
  if (matchedAny && totalProc > 0) {
    stats.audioDurationSec = Number(totalAudio.toFixed(2));
    stats.processTimeMs = Math.round(totalProc * 1000);
    stats.rtfx = Number((totalAudio / totalProc).toFixed(1));
  }

  return stats;
}

function attachTokensToSegments(
  segments: SpeechCppJsonSegment[],
  allTokens: WordTimestamp[],
): SubtitleSegment[] {
  return segments.map((seg) => {
    const eps = 0.005;
    const matched = allTokens.filter(
      (t) => t.start >= seg.start - eps && t.end <= seg.end + eps,
    );
    return {
      text: seg.text,
      start: seg.start,
      end: seg.end,
      speaker: seg.speaker,
      tokens: matched.length > 0 ? matched : undefined,
    };
  });
}

function buildSpeechEnv(storage: StorageConfig): NodeJS.ProcessEnv {
  const env: NodeJS.ProcessEnv = {
    ...process.env,
    // Enforce user-configured model directory so speech.cpp never writes to C:\
    SPEECH_MODEL_DIR: storage.modelDir,
    SPEECH_NO_UPDATE_CHECK: '1',
  };
  if (storage.proxyUrl && storage.proxyUrl.trim()) {
    env.HTTPS_PROXY = storage.proxyUrl.trim();
    env.HTTP_PROXY = storage.proxyUrl.trim();
  }
  return env;
}

interface ExecResult {
  stdoutText: string;
  stderrText: string;
  exitCode: number;
}

function killProcessTreeAsync(pid?: number): void {
  if (!pid) return;
  if (process.platform === 'win32') {
    try {
      const killer = spawn('taskkill', ['/PID', String(pid), '/T', '/F'], {
        windowsHide: true,
        stdio: 'ignore',
      });
      killer.on('error', () => {});
      killer.unref();
      return;
    } catch {
      // fall back to process.kill
    }
  }
  try {
    process.kill(pid);
  } catch {
    // ignore kill race
  }
}

function execProcess(
  command: string,
  args: string[],
  options: {
    env?: NodeJS.ProcessEnv;
    cwd?: string;
    signal?: AbortSignal;
    onStderrLine?: (line: string) => void;
  } = {},
): Promise<ExecResult> {
  return new Promise((resolve, reject) => {
    if (options.signal?.aborted) {
      reject(new Error('任务已取消'));
      return;
    }

    const child = spawn(command, args, {
      cwd: options.cwd,
      env: options.env,
      windowsHide: true,
      stdio: ['ignore', 'pipe', 'pipe'],
    });

    const stdoutChunks: Buffer[] = [];
    const stderrChunks: Buffer[] = [];
    const stderrDecoder = new TextDecoder('utf-8');
    let lineBuf = '';
    let settled = false;

    const cleanup = () => {
      options.signal?.removeEventListener('abort', onAbort);
    };

    const onAbort = () => {
      if (settled) return;
      settled = true;
      cleanup();
      try {
        child.stdout.destroy();
      } catch {}
      try {
        child.stderr.destroy();
      } catch {}
      if (child.pid) {
        killProcessTreeAsync(child.pid);
      } else {
        try {
          child.kill();
        } catch {}
      }
      reject(new Error('任务已取消'));
    };
    options.signal?.addEventListener('abort', onAbort, { once: true });

    child.stdout.on('data', (chunk: Buffer) => {
      stdoutChunks.push(chunk);
    });

    child.stderr.on('data', (chunk: Buffer) => {
      stderrChunks.push(chunk);
      if (options.onStderrLine) {
        lineBuf += stderrDecoder.decode(chunk, { stream: true });
        const parts = lineBuf.split(/\r?\n|\r/);
        lineBuf = parts.pop() ?? '';
        for (const line of parts) {
          if (line.trim()) options.onStderrLine(line.trim());
        }
      }
    });

    child.on('error', (err) => {
      if (settled) return;
      settled = true;
      cleanup();
      reject(err);
    });

    child.on('close', (code) => {
      if (settled) return;
      settled = true;
      cleanup();
      if (options.onStderrLine && lineBuf.trim()) {
        options.onStderrLine(lineBuf.trim());
      }
      resolve({
        stdoutText: Buffer.concat(stdoutChunks).toString('utf8'),
        stderrText: Buffer.concat(stderrChunks).toString('utf8'),
        exitCode: code ?? -1,
      });
    });
  });
}

interface FfprobeAudioStream {
  index?: number;
  codec_name?: string;
  channels?: number;
  channel_layout?: string;
  disposition?: { default?: number };
  tags?: { language?: string; title?: string };
}

function resolveFfprobeBin(ffmpegPath: string): string {
  if (/[\\/]/.test(ffmpegPath)) {
    const sibling = path.join(path.dirname(ffmpegPath), 'ffprobe.exe');
    if (existsSync(sibling)) return sibling;
  }
  return 'ffprobe';
}

function hasPathSeparator(p: string): boolean {
  return /[\\/]/.test(p);
}

export async function probeAudioTracks(
  inputPath: string,
  ffmpegPath: string,
): Promise<AudioTrackInfo[]> {
  const ffprobePath = resolveFfprobeBin(ffmpegPath);
  if (hasPathSeparator(ffprobePath) && !existsSync(ffprobePath)) return [];
  try {
    const { stdoutText, exitCode } = await execProcess(ffprobePath, [
      '-v',
      'error',
      '-select_streams',
      'a',
      '-show_entries',
      'stream=index,codec_name,channels,channel_layout:stream_disposition=default:stream_tags=language,title',
      '-of',
      'json',
      inputPath,
    ]);
    if (exitCode !== 0) return [];
    const parsed = JSON.parse(stdoutText) as { streams?: FfprobeAudioStream[] };
    const streams = Array.isArray(parsed.streams) ? parsed.streams : [];
    return streams.map((s, idx) => ({
      audioIndex: idx,
      streamIndex: typeof s.index === 'number' ? s.index : idx,
      codec: s.codec_name ?? 'unknown',
      channels: typeof s.channels === 'number' && s.channels > 0 ? s.channels : 2,
      channelLayout: s.channel_layout || undefined,
      language: s.tags?.language || undefined,
      title: s.tags?.title || undefined,
      isDefault: s.disposition?.default === 1,
    }));
  } catch {
    return [];
  }
}

async function probeAudioChannels(
  inputPath: string,
  ffmpegPath: string,
  audioStreamIndex = 0,
): Promise<number> {
  const ffprobePath = resolveFfprobeBin(ffmpegPath);
  if (hasPathSeparator(ffprobePath) && !existsSync(ffprobePath)) return 2;
  try {
    const { stdoutText, exitCode } = await execProcess(ffprobePath, [
      '-v',
      'error',
      '-select_streams',
      `a:${audioStreamIndex}`,
      '-show_entries',
      'stream=channels',
      '-of',
      'default=noprint_wrappers=1:nokey=1',
      inputPath,
    ]);
    if (exitCode !== 0) return 2;
    const n = Number(stdoutText.trim());
    return Number.isFinite(n) && n > 0 ? n : 2;
  } catch {
    return 2;
  }
}

export interface VideoResolution {
  width: number;
  height: number;
}

export async function probeVideoResolution(
  inputPath: string,
  ffmpegPath: string,
): Promise<VideoResolution | null> {
  const ffprobePath = resolveFfprobeBin(ffmpegPath);
  if (hasPathSeparator(ffprobePath) && !existsSync(ffprobePath)) return null;
  try {
    const { stdoutText, exitCode } = await execProcess(ffprobePath, [
      '-v',
      'error',
      '-select_streams',
      'v:0',
      '-show_entries',
      'stream=width,height',
      '-of',
      'csv=p=0:s=x',
      inputPath,
    ]);
    if (exitCode !== 0) return null;
    const firstLine = stdoutText
      .split(/\r?\n/)
      .map((l) => l.trim())
      .find(Boolean);
    if (!firstLine) return null;
    const m = firstLine.match(/^(\d+)x(\d+)$/);
    if (!m) return null;
    const width = Number(m[1]);
    const height = Number(m[2]);
    if (Number.isFinite(width) && Number.isFinite(height) && width >= 100 && height >= 100) {
      return { width, height };
    }
    return null;
  } catch {
    return null;
  }
}

export async function extractAudioWav(
  inputPath: string,
  outputWavPath: string,
  ffmpegPath: string,
  signal?: AbortSignal,
  audioStreamIndex = 0,
): Promise<void> {
  const safeTrackIdx = Math.max(0, Math.floor(audioStreamIndex));
  const channels = await probeAudioChannels(inputPath, ffmpegPath, safeTrackIdx);
  // For 5.1/7.1 surround mixes (e.g. DDP 5.1 Atmos movies/shows), prioritize the center
  // dialogue channel (FC) with clean fixed gain so whispers are clear WITHOUT dynamic
  // loudness pumping that turns silence/music into ASR hallucinations.
  const audioFilter =
    channels >= 6
      ? 'pan=mono|c0=0.85*FC+0.15*FL+0.15*FR,highpass=f=80,volume=6dB,alimiter=limit=0.95'
      : 'highpass=f=80';

  const args = [
    '-y',
    '-hide_banner',
    '-loglevel',
    'error',
    '-i',
    inputPath,
    '-map',
    `0:a:${safeTrackIdx}`,
    '-af',
    audioFilter,
    '-ac',
    '1',
    '-ar',
    '16000',
    '-c:a',
    'pcm_s16le',
    outputWavPath,
  ];
  const { stderrText, exitCode } = await execProcess(ffmpegPath, args, { signal });
  if (exitCode !== 0) {
    // Fallback without pan filter for unusual multi-channel layouts lacking FC
    if (channels >= 6) {
      const fallbackArgs = [
        '-y',
        '-hide_banner',
        '-loglevel',
        'error',
        '-i',
        inputPath,
        '-map',
        `0:a:${safeTrackIdx}`,
        '-af',
        'highpass=f=80,volume=6dB,alimiter=limit=0.95',
        '-ac',
        '1',
        '-ar',
        '16000',
        '-c:a',
        'pcm_s16le',
        outputWavPath,
      ];
      const fb = await execProcess(ffmpegPath, fallbackArgs, { signal });
      if (fb.exitCode === 0) return;
      throw new Error(`FFmpeg 音频提取失败 (exit ${fb.exitCode}): ${fb.stderrText.trim()}`);
    }
    throw new Error(`FFmpeg 音频提取失败 (exit ${exitCode}): ${stderrText.trim()}`);
  }
}

export async function listSpeechDevices(storage: StorageConfig): Promise<DeviceInfo[]> {
  if (hasPathSeparator(storage.speechBinPath) && !existsSync(storage.speechBinPath)) {
    return [];
  }
  const { stdoutText, exitCode } = await execProcess(storage.speechBinPath, ['devices'], {
    env: buildSpeechEnv(storage),
  });
  if (exitCode !== 0) return [];
  const devices: DeviceInfo[] = [];
  for (const rawLine of stdoutText.split(/\r?\n/)) {
    const line = rawLine.trim();
    if (!line) continue;
    const m = line.match(/^(\S+)\s+(\S+)\s+(.+)$/);
    if (!m) continue;
    const [, id, type, rest] = m;
    const parts = rest.split(',').map((s) => s.trim());
    devices.push({
      id,
      type,
      label: parts[0] ?? rest,
      memoryText: parts.slice(1).join(' · ') || undefined,
    });
  }
  return devices;
}

interface RawCatalogJson {
  directory: string;
  models: Array<{
    name: string;
    task: string;
    languages: string[];
    type: string;
    files: Array<{
      type: string;
      file: string;
      size: number;
      sha256?: string;
      url?: string;
      path?: string;
      fetched: boolean;
      partial?: number;
    }>;
  }>;
}

export async function listSpeechModels(
  storage: StorageConfig,
): Promise<{ directory: string; models: ModelCatalogItem[] }> {
  if (hasPathSeparator(storage.speechBinPath) && !existsSync(storage.speechBinPath)) {
    throw new Error(`未找到 speech.exe: ${storage.speechBinPath}`);
  }
  const { stdoutText, stderrText, exitCode } = await execProcess(
    storage.speechBinPath,
    ['models', '--json'],
    { env: buildSpeechEnv(storage) },
  );
  if (exitCode !== 0) {
    throw new Error(`读取模型列表失败 (exit ${exitCode}): ${stderrText.trim()}`);
  }
  const parsed = JSON.parse(stdoutText) as RawCatalogJson;
  const items: ModelCatalogItem[] = [];

  for (const name of CORE_MODEL_ORDER) {
    const found = parsed.models.find((m) => m.name === name);
    if (!found) continue;
    const file = found.files.find((f) => f.type === found.type) ?? found.files[0];
    if (!file) continue;
    const meta = CORE_MODEL_META[name];
    items.push({
      name: found.name,
      displayName: meta?.displayName ?? found.name,
      role: meta?.role ?? found.task,
      task: found.task,
      languages: found.languages ?? [],
      type: file.type,
      fileName: file.file,
      sizeBytes: file.size,
      sizeMB: Number((file.size / (1024 * 1024)).toFixed(1)),
      sha256: file.sha256,
      url: file.url,
      license: meta?.license ?? 'Unknown',
      fetched: Boolean(file.fetched),
      partialBytes: file.partial ?? 0,
      path: file.path,
      recommended: meta?.recommended,
      tier: meta?.tier,
      badge: meta?.badge,
    });
  }

  return { directory: parsed.directory, models: items };
}

function computeFileSha256(filePath: string): Promise<string> {
  return new Promise((resolve, reject) => {
    const hash = createHash('sha256');
    const stream = createReadStream(filePath);
    stream.on('data', (chunk) => hash.update(chunk));
    stream.on('error', reject);
    stream.on('end', () => resolve(hash.digest('hex').toLowerCase()));
  });
}

function resolveDownloadUrl(originalUrl: string, mirror: StorageConfig['downloadMirror']): string {
  if (mirror === 'huggingface') return originalUrl;
  return originalUrl.replace(/^https:\/\/huggingface\.co\//i, 'https://hf-mirror.com/');
}

/**
 * Direct HTTP downloader with domestic hf-mirror support, HTTP Range resume,
 * live progress callback, and SHA-256 verification.
 * Writes directly into speech.cpp's exact cache path so `speech.exe` uses it offline.
 */
export async function downloadModelDirect(
  modelName: string,
  storage: StorageConfig,
  options: {
    signal?: AbortSignal;
    onProgress?: (progress: ModelPullProgress) => void;
    overrideUrl?: string;
    overridePath?: string;
    overrideSizeBytes?: number;
    overrideSha256?: string;
    stallTimeoutMs?: number;
    maxAttempts?: number;
  } = {},
): Promise<string> {
  let item: {
    name: string;
    url?: string;
    path?: string;
    sizeBytes: number;
    sizeMB: number;
    sha256?: string;
    fetched?: boolean;
  };
  if (options.overrideUrl && options.overridePath) {
    const sz = options.overrideSizeBytes ?? 0;
    item = {
      name: modelName,
      url: options.overrideUrl,
      path: options.overridePath,
      sizeBytes: sz,
      sizeMB: Number((sz / 1048576).toFixed(1)),
      sha256: options.overrideSha256,
      fetched: false,
    };
  } else {
    const catalog = await listSpeechModels(storage);
    const found = catalog.models.find((m) => m.name === modelName);
    if (!found || !found.url || !found.path) {
      throw new Error(`模型目录中未找到 ${modelName} 的下载信息`);
    }
    item = found;
  }

  if (item.fetched && item.path && existsSync(item.path)) {
    options.onProgress?.({
      model: modelName,
      percent: 100,
      downloadedMB: item.sizeMB,
      totalMB: item.sizeMB,
      message: `${modelName} 已就绪`,
      done: true,
    });
    return item.path;
  }

  const mirror = storage.downloadMirror ?? 'hf-mirror';
  const targetUrl = options.overrideUrl ?? resolveDownloadUrl(item.url!, mirror);
  const targetPath = item.path!;
  const targetDir = path.dirname(targetPath);
  if (!existsSync(targetDir)) mkdirSync(targetDir, { recursive: true });
  const partPath = `${targetPath}.part`;

  const maxAttempts = Math.max(1, options.maxAttempts ?? 3);
  const stallTimeoutMs = Math.max(500, options.stallTimeoutMs ?? 20000);
  let totalBytes = item.sizeBytes;
  let totalMB = item.sizeMB;

  for (let attempt = 1; attempt <= maxAttempts; attempt++) {
    if (options.signal?.aborted) {
      throw new Error('任务已取消');
    }

    let existingBytes = 0;
    if (existsSync(partPath)) {
      existingBytes = statSync(partPath).size;
      if (item.sizeBytes > 0 && existingBytes > item.sizeBytes) {
        rmSync(partPath, { force: true });
        existingBytes = 0;
      }
    }

    const headers: Record<string, string> = {};
    if (existingBytes > 0) {
      headers.Range = `bytes=${existingBytes}-`;
    }

    options.onProgress?.({
      model: modelName,
      percent: item.sizeBytes ? Math.round((existingBytes / item.sizeBytes) * 100) : 0,
      downloadedMB: Number((existingBytes / 1048576).toFixed(1)),
      totalMB: item.sizeMB,
      message:
        attempt === 1
          ? `正在连接${mirror === 'hf-mirror' ? '国内镜像' : '官方源'}下载 ${modelName}…`
          : `连接停滞，正在断点续传重试（第 ${attempt}/${maxAttempts} 次）…`,
    });

    const attemptCtrl = new AbortController();
    let stallTimedOut = false;
    let stallTimer: ReturnType<typeof setTimeout> | null = null;
    const clearStallTimer = () => {
      if (stallTimer) {
        clearTimeout(stallTimer);
        stallTimer = null;
      }
    };
    const armStallTimer = () => {
      clearStallTimer();
      stallTimer = setTimeout(() => {
        stallTimedOut = true;
        attemptCtrl.abort(new Error('下载连接超时'));
      }, stallTimeoutMs);
    };
    const onUserAbort = () => {
      clearStallTimer();
      attemptCtrl.abort(new Error('任务已取消'));
    };
    options.signal?.addEventListener('abort', onUserAbort, { once: true });

    try {
      armStallTimer();
      const res = await fetch(targetUrl, {
        headers,
        redirect: 'follow',
        signal: attemptCtrl.signal,
      });

      if (options.signal?.aborted) {
        throw new Error('任务已取消');
      }
      if (!res.ok && res.status !== 206) {
        throw new Error(`下载失败 HTTP ${res.status}（${targetUrl}）`);
      }

      const resumed = res.status === 206 && existingBytes > 0;
      let downloaded = resumed ? existingBytes : 0;
      totalBytes = item.sizeBytes || Number(res.headers.get('content-length') ?? 0) + downloaded;
      totalMB = Number((totalBytes / 1048576).toFixed(1));

      const body = res.body;
      if (!body) {
        throw new Error('下载响应体为空');
      }

      const writer = createWriteStream(partPath, { flags: resumed ? 'a' : 'w' });
      const nodeStream = Readable.fromWeb(body as import('node:stream/web').ReadableStream);
      const startTime = Date.now();
      const startBytes = downloaded;
      let lastReport = 0;

      await new Promise<void>((resolve, reject) => {
        let settled = false;
        const finish = (err?: unknown) => {
          if (settled) return;
          settled = true;
          clearStallTimer();
          attemptCtrl.signal.removeEventListener('abort', onAttemptAbort);
          if (err) {
            try {
              nodeStream.destroy();
            } catch {}
            try {
              writer.destroy();
            } catch {}
            reject(err);
          } else {
            resolve();
          }
        };

        const onAttemptAbort = () => {
          const reason = options.signal?.aborted
            ? new Error('任务已取消')
            : new Error('下载连接超时');
          finish(reason);
        };

        if (attemptCtrl.signal.aborted) {
          onAttemptAbort();
          return;
        }
        attemptCtrl.signal.addEventListener('abort', onAttemptAbort, { once: true });

        nodeStream.on('data', (chunk: Buffer) => {
          if (settled) return;
          armStallTimer();
          downloaded += chunk.length;
          const now = Date.now();
          if (now - lastReport >= 250 || (totalBytes > 0 && downloaded >= totalBytes)) {
            lastReport = now;
            const elapsedSec = Math.max(0.1, (now - startTime) / 1000);
            const speedMBps = Number((((downloaded - startBytes) / 1048576) / elapsedSec).toFixed(1));
            const percent =
              totalBytes > 0 ? Math.min(99, Math.round((downloaded / totalBytes) * 100)) : 0;
            const downloadedMB = Number((downloaded / 1048576).toFixed(1));
            options.onProgress?.({
              model: modelName,
              percent,
              downloadedMB,
              totalMB,
              speedMBps,
              message: `正在下载 ${modelName}：${downloadedMB}/${totalMB} MB (${percent}%) · ${speedMBps} MB/s`,
            });
          }
        });

        nodeStream.on('error', (err) => finish(err));
        writer.on('error', (err) => finish(err));
        writer.on('finish', () => finish());

        nodeStream.pipe(writer);
      });

      break;
    } catch (err) {
      clearStallTimer();
      options.signal?.removeEventListener('abort', onUserAbort);
      if (options.signal?.aborted) {
        throw new Error('任务已取消');
      }
      if (attempt < maxAttempts && (stallTimedOut || err instanceof Error)) {
        await new Promise((r) => setTimeout(r, 800));
        continue;
      }
      throw err;
    } finally {
      clearStallTimer();
      options.signal?.removeEventListener('abort', onUserAbort);
    }
  }

  if (options.signal?.aborted) {
    throw new Error('任务已取消');
  }

  if (item.sha256) {
    options.onProgress?.({
      model: modelName,
      percent: 99,
      downloadedMB: totalMB,
      totalMB,
      message: `正在校验 ${modelName} 文件完整性…`,
    });
    const actualSha = await computeFileSha256(partPath);
    if (actualSha !== item.sha256.toLowerCase()) {
      rmSync(partPath, { force: true });
      throw new Error(`SHA-256 校验失败，已删除损坏文件。期望 ${item.sha256}，实际 ${actualSha}`);
    }
  }

  renameSync(partPath, targetPath);
  options.onProgress?.({
    model: modelName,
    percent: 100,
    downloadedMB: totalMB,
    totalMB,
    message: `${modelName} 下载并校验完成`,
    done: true,
  });
  return targetPath;
}

export async function importLocalModelFile(
  modelName: string,
  sourceFilePath: string,
  storage: StorageConfig,
): Promise<{ path: string; verified: boolean }> {
  if (!existsSync(sourceFilePath)) {
    throw new Error(`找不到本地模型文件：${sourceFilePath}`);
  }
  const catalog = await listSpeechModels(storage);
  const item = catalog.models.find((m) => m.name === modelName);
  if (!item || !item.path) {
    throw new Error(`未知模型：${modelName}`);
  }
  const targetDir = path.dirname(item.path);
  if (!existsSync(targetDir)) mkdirSync(targetDir, { recursive: true });

  let verified = false;
  if (item.sha256) {
    const actual = await computeFileSha256(sourceFilePath);
    if (actual !== item.sha256.toLowerCase()) {
      throw new Error(
        `该文件与 ${modelName}（${item.fileName}）不匹配，SHA-256 校验未通过。`,
      );
    }
    verified = true;
  }

  copyFileSync(sourceFilePath, item.path);
  return { path: item.path, verified };
}

export async function pullSpeechModel(
  modelName: string,
  storage: StorageConfig,
  options: {
    signal?: AbortSignal;
    onProgress?: (progress: ModelPullProgress) => void;
  } = {},
): Promise<string> {
  if (hasPathSeparator(storage.speechBinPath) && !existsSync(storage.speechBinPath)) {
    throw new Error(`未找到 speech.exe: ${storage.speechBinPath}`);
  }

  // Prefer direct domestic mirror download when no proxy is configured
  if (!storage.proxyUrl?.trim()) {
    try {
      return await downloadModelDirect(modelName, storage, options);
    } catch (mirrorErr) {
      if (options.signal?.aborted) throw mirrorErr;
      options.onProgress?.({
        model: modelName,
        percent: 0,
        downloadedMB: 0,
        totalMB: 0,
        message: `镜像下载异常，尝试回退官方工具拉取 ${modelName}…`,
      });
    }
  }

  options.onProgress?.({
    model: modelName,
    percent: 0,
    downloadedMB: 0,
    totalMB: 0,
    message: `准备下载 ${modelName}…`,
  });

  const { stdoutText, stderrText, exitCode } = await execProcess(
    storage.speechBinPath,
    ['pull', modelName],
    {
      env: buildSpeechEnv(storage),
      signal: options.signal,
      onStderrLine: (line) => {
        // Format: "  71 MB of 684 MB, 10%, 33.7 MB/s"
        const m = line.match(/([\d.]+)\s*MB\s+of\s+([\d.]+)\s*MB,\s*([\d.]+)%(?:,\s*([\d.]+)\s*MB\/s)?/i);
        if (m) {
          const downloadedMB = Number(m[1]);
          const totalMB = Number(m[2]);
          const percent = Number(m[3]);
          const speedMBps = m[4] ? Number(m[4]) : undefined;
          options.onProgress?.({
            model: modelName,
            percent,
            downloadedMB,
            totalMB,
            speedMBps,
            message: `正在下载 ${modelName}：${downloadedMB}/${totalMB} MB (${percent}%)${speedMBps ? ` · ${speedMBps} MB/s` : ''}`,
          });
        } else if (/checked its SHA-256/i.test(line)) {
          options.onProgress?.({
            model: modelName,
            percent: 100,
            downloadedMB: 0,
            totalMB: 0,
            message: `${modelName} 下载并校验完成`,
            done: true,
          });
        }
      },
    },
  );

  if (exitCode !== 0) {
    throw new Error(`下载模型 ${modelName} 失败 (exit ${exitCode}): ${stderrText.trim()}`);
  }

  options.onProgress?.({
    model: modelName,
    percent: 100,
    downloadedMB: 0,
    totalMB: 0,
    message: `${modelName} 已就绪`,
    done: true,
  });

  return stdoutText.trim();
}

export async function removeSpeechModel(
  modelName: string,
  storage: StorageConfig,
): Promise<void> {
  const { stderrText, exitCode } = await execProcess(
    storage.speechBinPath,
    ['rm', modelName],
    { env: buildSpeechEnv(storage) },
  );
  if (exitCode !== 0) {
    throw new Error(`删除模型 ${modelName} 失败 (exit ${exitCode}): ${stderrText.trim()}`);
  }
}

export async function runFunAsrZh(options: RunAsrOptions): Promise<AsrResult> {
  const pythonPath = options.storage.pythonPath?.trim() || 'python';
  const scriptPath =
    options.storage.funasrScriptPath?.trim() ||
    path.resolve(__dirname, '..', 'sidecars', 'funasr_zh_worker.py');
  const modelsRoot = path.join(options.storage.modelDir, 'funasr');

  if (!existsSync(pythonPath)) {
    throw new Error(`未找到 FunASR Python 环境：${pythonPath}`);
  }
  if (!existsSync(scriptPath)) {
    throw new Error(`未找到 FunASR 中文识别脚本：${scriptPath}`);
  }
  if (!existsSync(modelsRoot)) {
    throw new Error(`未找到本地 Paraformer-zh 模型目录：${modelsRoot}`);
  }

  if (!existsSync(options.storage.cacheDir)) {
    mkdirSync(options.storage.cacheDir, { recursive: true });
  }
  const outJsonPath = path.join(
    options.storage.cacheDir,
    `_funasr_${Date.now()}_${Math.random().toString(36).slice(2, 7)}.json`,
  );

  const env: NodeJS.ProcessEnv = {
    ...process.env,
    MODELSCOPE_CACHE: modelsRoot,
    HF_HOME: modelsRoot,
    TMP: options.storage.cacheDir,
    TEMP: options.storage.cacheDir,
    DISABLE_MODEL_SOURCE_CHECK: 'True',
    PYTHONUTF8: '1',
    PYTHONUNBUFFERED: '1',
    PYTHONIOENCODING: 'utf-8',
  };

  try {
    options.onProgress?.({
      stage: 'asr',
      percent: 28,
      message: '正在启动 Paraformer-zh 中文极速识别…',
    });

    const deviceArg =
      options.device && /cpu/i.test(options.device) ? 'cpu' : 'auto';
    const { stderrText, exitCode } = await execProcess(
      pythonPath,
      [
        scriptPath,
        '--wav',
        options.wavPath,
        '--models-root',
        modelsRoot,
        '--out-json',
        outJsonPath,
        '--device',
        deviceArg,
      ],
      {
        env,
        signal: options.signal,
        onStderrLine: (line) => {
          options.onStderrLine?.(line);
          const m = line.match(/^\[funasr\]\s+PROGRESS\s+(\d+)\s+(.+)$/);
          if (m) {
            options.onProgress?.({
              stage: 'asr',
              percent: Math.min(86, Math.max(25, Number(m[1]))),
              message: m[2].trim(),
            });
          }
        },
      },
    );

    if (exitCode !== 0) {
      throw new Error(`FunASR Paraformer-zh 识别失败 (exit ${exitCode}): ${stderrText.trim()}`);
    }
    if (!existsSync(outJsonPath)) {
      throw new Error(`FunASR 未生成结果文件：${outJsonPath}`);
    }

    const { readFile } = await import('node:fs/promises');
    const rawText = await readFile(outJsonPath, 'utf8');
    const parsed = JSON.parse(rawText) as {
      file: string;
      model: string;
      text: string;
      segments: SubtitleSegment[];
      tokens: WordTimestamp[];
      stats?: {
        loadTimeMs?: number;
        audioDurationSec?: number;
        processTimeMs?: number;
        rtfx?: number;
      };
    };

    return {
      file: parsed.file || options.wavPath,
      text: parsed.text ?? '',
      language: options.language,
      model: 'paraformer-zh',
      segments: parsed.segments ?? [],
      tokens: parsed.tokens ?? [],
      languages: ['zh'],
      stats: {
        loadTimeMs: parsed.stats?.loadTimeMs,
        audioDurationSec: parsed.stats?.audioDurationSec,
        processTimeMs: parsed.stats?.processTimeMs,
        rtfx: parsed.stats?.rtfx,
        rawStderr: stderrText,
      },
      raw: parsed,
    };
  } finally {
    if (existsSync(outJsonPath)) {
      rmSync(outJsonPath, { force: true });
    }
  }
}

async function runVadThenBatchedQwen3Asr(
  options: RunAsrOptions,
  model: string,
): Promise<AsrResult> {
  const env = buildSpeechEnv(options.storage);
  const baseName = path.basename(options.wavPath, path.extname(options.wavPath));
  const regionDir = path.join(options.storage.cacheDir, `vad_regions_${baseName}`);

  try {
    // Stage A: Silero VAD to locate real speech intervals & skip silence/BGM
    options.onProgress?.({
      stage: 'chunk',
      percent: 24,
      message: '正在通过 Silero VAD 定位人声区间（自动跳过静音与纯音乐）…',
    });

    const vadArgs = [
      'vad',
      options.vad.model || 'silero-vad',
      '--threshold',
      '0.35',
      '--speech-pad-ms',
      '200',
      '--min-silence-duration-ms',
      '400',
      '--max-speech-duration-s',
      '12',
      '--format',
      'json',
      options.wavPath,
    ];

    const vadRes = await execProcess(options.storage.speechBinPath, vadArgs, {
      env,
      signal: options.signal,
      onStderrLine: options.onStderrLine,
    });

    let regions: Array<{ start: number; end: number }> = [];
    if (vadRes.exitCode === 0 || vadRes.exitCode === 3) {
      const vadLine = vadRes.stdoutText
        .split(/\r?\n/)
        .map((l) => l.trim())
        .find(Boolean);
      if (vadLine) {
        try {
          const parsedVad = JSON.parse(vadLine) as SpeechCppJsonOutput;
          regions = (parsedVad.regions ?? parsedVad.segments ?? []).filter(
            (r) =>
              typeof r.start === 'number' &&
              typeof r.end === 'number' &&
              Number.isFinite(r.start) &&
              Number.isFinite(r.end) &&
              r.end > r.start,
          );
        } catch {
          regions = [];
        }
      }
    }

    if (regions.length === 0) {
      options.onStderrLine?.('Silero VAD returned 0 regions; falling back to adaptive chunking.');
      return await runSpeechCppAsrAdaptiveFallback(options, model);
    }

    const { chunks, totalDurationSec } = await sliceWavByRegions({
      wavPath: options.wavPath,
      outputDir: regionDir,
      regions,
      mergeGapSec: 0.12,
      maxRegionSec: 12,
    });

    if (chunks.length === 0) {
      return {
        file: options.wavPath,
        text: '',
        language: options.language,
        model,
        segments: [],
        tokens: [],
        stats: { audioDurationSec: Number(totalDurationSec.toFixed(2)), rawStderr: vadRes.stderrText },
        raw: { mode: 'vad-batched-qwen3', file: options.wavPath, model, chunkCount: 0, segments: [] },
      };
    }

    const totalSpeechSec = chunks.reduce((sum, c) => sum + c.durationSec, 0);
    options.onStderrLine?.(
      `Silero VAD found ${chunks.length} speech regions (${totalSpeechSec.toFixed(1)} s / ${totalDurationSec.toFixed(1)} s total, ${((100 * totalSpeechSec) / Math.max(1, totalDurationSec)).toFixed(1)}%).`,
    );

    // Stage B: Run Qwen3-ASR in batches of 150 files (safe under Windows 32KB CLI limit)
    const BATCH_SIZE = 150;
    const finishedRegions = new Set<string>();
    const mergedSegments: SubtitleSegment[] = [];
    const texts: string[] = [];
    const languages: string[] = [];
    const rawChunks: unknown[] = [];
    let totalProcessMs = 0;
    let loadTimeMs: number | undefined;
    let rawStderr = vadRes.stderrText;

    for (let bStart = 0; bStart < chunks.length; bStart += BATCH_SIZE) {
      const batch = chunks.slice(bStart, bStart + BATCH_SIZE);
      const args: string[] = ['asr', model, '--format', 'json'];
      if (options.language !== 'auto') {
        args.push('--language', options.language);
      }
      if (options.device) {
        args.push('--device', options.device);
      }
      if (typeof options.threads === 'number' && options.threads > 0) {
        args.push('--threads', String(options.threads));
      }
      if (options.prompt) {
        args.push('--prompt', options.prompt);
      }
      for (const c of batch) {
        args.push(c.fileName);
      }

      const { stdoutText, stderrText, exitCode } = await execProcess(
        options.storage.speechBinPath,
        args,
        {
          cwd: regionDir,
          env,
          signal: options.signal,
          onStderrLine: (line) => {
            options.onStderrLine?.(line);
            const m = line.match(/^(region_\d+\.wav):/i);
            if (m) {
              const key = m[1].toLowerCase();
              if (!finishedRegions.has(key)) {
                finishedRegions.add(key);
                const done = finishedRegions.size;
                const ratio = done / Math.max(1, chunks.length);
                options.onProgress?.({
                  stage: 'asr',
                  percent: Math.min(84, Math.round(30 + ratio * 54)),
                  message: `AI 听写中（${done} / ${chunks.length} 句）…`,
                  chunkIndex: done,
                  chunkTotal: chunks.length,
                });
              }
            }
          },
        },
      );

      rawStderr += `\n${stderrText}`;
      if (exitCode !== 0 && exitCode !== 3) {
        throw new Error(`speech.cpp Qwen3-ASR 推理失败 (exit ${exitCode}): ${stderrText.trim()}`);
      }

      const bStats = parseStderrStats(stderrText);
      if (bStats.processTimeMs) totalProcessMs += bStats.processTimeMs;
      if (loadTimeMs === undefined && bStats.loadTimeMs) loadTimeMs = bStats.loadTimeMs;

      const lines = stdoutText
        .split(/\r?\n/)
        .map((l) => l.trim())
        .filter(Boolean);

      if (lines.length !== batch.length) {
        throw new Error(
          `speech.cpp 返回行数 (${lines.length}) 与分段数 (${batch.length}) 不一致。`,
        );
      }

      for (let i = 0; i < batch.length; i++) {
        const chunk = batch[i];
        const parsed = JSON.parse(lines[i]) as SpeechCppJsonOutput;
        rawChunks.push({
          chunk: chunk.fileName,
          offsetSec: Number(chunk.startSec.toFixed(3)),
          durationSec: Number(chunk.durationSec.toFixed(3)),
          rmsDb: chunk.rmsDb,
          peakDb: chunk.peakDb,
          ...parsed,
        });

        const t = (parsed.text ?? '').trim();
        if (!t) continue;
        if (parsed.languages) {
          for (const lang of parsed.languages) {
            if (!languages.includes(lang)) languages.push(lang);
          }
        }

        const isPureSilence = chunk.peakDb !== undefined && chunk.peakDb < -44;
        const isStopWordHallucination = /^(the|a|an|and|uh|um)[.!?…]*$/i.test(t);
        const isLowEnergyFiller =
          chunk.rmsDb !== undefined &&
          chunk.rmsDb < -30 &&
          /^(oh|ah|mm|hmm|yeah|huh|so|well|you|i|啊|嗯|呃|哦)[.!?…。]*$/i.test(t);

        if (!isPureSilence && !isStopWordHallucination && !isLowEnergyFiller) {
          texts.push(t);
          mergedSegments.push({
            start: Number(chunk.startSec.toFixed(3)),
            end: Number((chunk.startSec + chunk.durationSec).toFixed(3)),
            text: t,
          });
        }
      }
    }

    const rtfx =
      totalProcessMs > 0
        ? Number((totalDurationSec / (totalProcessMs / 1000)).toFixed(1))
        : undefined;

    return {
      file: options.wavPath,
      text: texts.join(options.language === 'en' ? ' ' : ''),
      language: options.language,
      model,
      segments: mergedSegments,
      tokens: [],
      languages: languages.length > 0 ? languages : undefined,
      stats: {
        loadTimeMs,
        audioDurationSec: Number(totalDurationSec.toFixed(2)),
        processTimeMs: totalProcessMs || undefined,
        rtfx,
        rawStderr,
      },
      raw: {
        mode: 'vad-batched-qwen3',
        file: options.wavPath,
        model,
        chunkCount: chunks.length,
        segments: mergedSegments,
        chunks: rawChunks,
      },
    };
  } finally {
    if (existsSync(regionDir)) {
      rmSync(regionDir, { recursive: true, force: true });
    }
  }
}

export async function runSpeechCppAsr(options: RunAsrOptions): Promise<AsrResult> {
  const model = options.modelOverride ?? DEFAULT_ASR_MODELS[options.language];
  if (model === 'paraformer-zh') {
    return runFunAsrZh(options);
  }
  if (model.startsWith('qwen3-asr')) {
    return runVadThenBatchedQwen3Asr(options, model);
  }
  return runSpeechCppAsrAdaptiveFallback(options, model);
}

async function runSpeechCppAsrAdaptiveFallback(
  options: RunAsrOptions,
  model: string,
): Promise<AsrResult> {
  const env = buildSpeechEnv(options.storage);

  if (options.chunkingMode === 'adaptive') {
    const baseName = path.basename(options.wavPath, path.extname(options.wavPath));
    const chunkDir = path.join(options.storage.cacheDir, `chunks_${baseName}`);

    try {
      options.onProgress?.({
        stage: 'chunk',
        percent: 25,
        message: '正在分析音频停顿点并自适应分段…',
      });

      const { chunks, totalDurationSec } = await chunkWavAtEnergyValleys({
        wavPath: options.wavPath,
        outputDir: chunkDir,
        targetChunkSec: options.targetChunkSec ?? 28,
      });

      options.onStderrLine?.(
        `Adaptive chunker created ${chunks.length} chunks across ${totalDurationSec.toFixed(1)} s (target=${options.targetChunkSec ?? 28} s).`,
      );
      options.onProgress?.({
        stage: 'asr',
        percent: 30,
        message: `正在加载 ${model} 并推理 ${chunks.length} 个音频分段…`,
        chunkIndex: 0,
        chunkTotal: chunks.length,
      });

      const supportsTimestamps = !model.startsWith('qwen3-asr');
      const BATCH_SIZE = 200;
      const finishedChunks = new Set<string>();
      const mergedRawSegments: SpeechCppJsonSegment[] = [];
      const mergedTokens: WordTimestamp[] = [];
      const texts: string[] = [];
      const languages: string[] = [];
      const chunkRawList: unknown[] = [];
      let totalProcessMs = 0;
      let loadTimeMs: number | undefined;
      let combinedStderr = '';

      for (let bStart = 0; bStart < chunks.length; bStart += BATCH_SIZE) {
        const batch = chunks.slice(bStart, bStart + BATCH_SIZE);
        const args: string[] = ['asr', model];
        if (supportsTimestamps) {
          args.push('--timestamps');
        }
        args.push('--format', 'json');
        if (options.language !== 'auto' && model.startsWith('qwen3-asr')) {
          args.push('--language', options.language);
        }
        if (options.device) {
          args.push('--device', options.device);
        }
        if (typeof options.threads === 'number' && options.threads > 0) {
          args.push('--threads', String(options.threads));
        }
        if (options.prompt) {
          args.push('--prompt', options.prompt);
        }
        for (const c of batch) {
          args.push(c.fileName);
        }

        const { stdoutText, stderrText, exitCode } = await execProcess(
          options.storage.speechBinPath,
          args,
          {
            cwd: chunkDir,
            env,
            signal: options.signal,
            onStderrLine: (line) => {
              options.onStderrLine?.(line);
              const m = line.match(/^(chunk_\d+\.wav):/i);
              if (m) {
                const key = m[1].toLowerCase();
                if (!finishedChunks.has(key)) {
                  finishedChunks.add(key);
                  const doneChunks = finishedChunks.size;
                  const ratio = doneChunks / Math.max(1, chunks.length);
                  options.onProgress?.({
                    stage: 'asr',
                    percent: Math.min(84, Math.round(30 + ratio * 54)),
                    message: `AI 听写与打轴中（${doneChunks} / ${chunks.length} 段）…`,
                    chunkIndex: doneChunks,
                    chunkTotal: chunks.length,
                  });
                }
              }
            },
          },
        );

        combinedStderr += (combinedStderr ? '\n' : '') + stderrText;
        if (exitCode !== 0 && exitCode !== 3) {
          throw new Error(`speech.cpp 推理失败 (exit ${exitCode}): ${stderrText.trim()}`);
        }

        const bStats = parseStderrStats(stderrText);
        if (bStats.processTimeMs) totalProcessMs += bStats.processTimeMs;
        if (loadTimeMs === undefined && bStats.loadTimeMs) loadTimeMs = bStats.loadTimeMs;

        const lines = stdoutText
          .split(/\r?\n/)
          .map((l) => l.trim())
          .filter(Boolean);

        if (lines.length !== batch.length) {
          throw new Error(
            `speech.cpp 返回行数 (${lines.length}) 与分段数 (${batch.length}) 不一致。`,
          );
        }

        for (let i = 0; i < batch.length; i++) {
          const chunk = batch[i];
          const parsed = JSON.parse(lines[i]) as SpeechCppJsonOutput;
          chunkRawList.push({
            chunk: chunk.fileName,
            offsetSec: Number(chunk.startSec.toFixed(3)),
            durationSec: Number(chunk.durationSec.toFixed(3)),
            ...parsed,
          });

          const t = (parsed.text ?? '').trim();
          if (t) texts.push(t);
          if (parsed.languages) {
            for (const lang of parsed.languages) {
              if (!languages.includes(lang)) languages.push(lang);
            }
          }

          const offset = chunk.startSec;
          const parsedSegs = parsed.segments ?? parsed.regions ?? [];
          if (parsedSegs.length > 0) {
            for (const s of parsedSegs) {
              if (
                typeof s.start === 'number' &&
                typeof s.end === 'number' &&
                Number.isFinite(s.start) &&
                Number.isFinite(s.end)
              ) {
                mergedRawSegments.push({
                  ...s,
                  start: Math.max(0, s.start + offset),
                  end: Math.max(0, s.end + offset),
                });
              }
            }
          } else if (t.length > 0) {
            // Drop pure-silence chunks and single-word filler hallucinations Qwen3-ASR occasionally emits on music/silence
            const isPureSilence = chunk.peakDb !== undefined && chunk.peakDb < -44;
            const isStopWordHallucination =
              model.startsWith('qwen3-asr') && /^(the|a|an|and|uh|um)[.!?…]*$/i.test(t);
            const isLowEnergyFiller =
              model.startsWith('qwen3-asr') &&
              chunk.rmsDb !== undefined &&
              chunk.rmsDb < -30 &&
              /^(oh|ah|mm|hmm|yeah|huh|so|well|you|i|啊|嗯|呃|哦)[.!?…。]*$/i.test(t);
            if (!isPureSilence && !isStopWordHallucination && !isLowEnergyFiller) {
              mergedRawSegments.push({
                start: Math.max(0, offset),
                end: Math.max(offset + 0.1, offset + chunk.durationSec),
                text: t,
              });
            }
          }
          for (const tok of parsed.tokens ?? []) {
            if (
              typeof tok.start === 'number' &&
              typeof tok.end === 'number' &&
              Number.isFinite(tok.start) &&
              Number.isFinite(tok.end)
            ) {
              const start = Math.max(0, tok.start + offset);
              const end = Math.max(start, tok.end + offset);
              mergedTokens.push({
                text: tok.text ?? '',
                start,
                end,
              });
            }
          }
        }
      }

      const segments = attachTokensToSegments(mergedRawSegments, mergedTokens);
      const stats: AsrStats = {
        loadTimeMs,
        audioDurationSec: Number(totalDurationSec.toFixed(2)),
        processTimeMs: totalProcessMs || undefined,
        rtfx:
          totalProcessMs > 0
            ? Number((totalDurationSec / (totalProcessMs / 1000)).toFixed(1))
            : undefined,
        rawStderr: combinedStderr,
      };

      return {
        file: options.wavPath,
        text: texts.join(options.language === 'en' ? ' ' : ''),
        language: options.language,
        model,
        segments,
        tokens: mergedTokens,
        languages: languages.length > 0 ? languages : undefined,
        stats,
        raw: {
          mode: 'adaptive',
          file: options.wavPath,
          model,
          chunkCount: chunks.length,
          segments: mergedRawSegments,
          tokens: mergedTokens,
          chunks: chunkRawList,
        },
      };
    } finally {
      if (existsSync(chunkDir)) {
        rmSync(chunkDir, { recursive: true, force: true });
      }
    }
  }

  // Classic Silero VAD mode (best for clean podcasts / meetings)
  options.onProgress?.({
    stage: 'asr',
    percent: 35,
    message: `正在使用 ${model} + Silero VAD 识别纯人声…`,
  });

  const supportsTimestamps = !model.startsWith('qwen3-asr');
  const args: string[] = ['asr', model, '--vad', options.vad.model];
  if (supportsTimestamps) {
    args.push('--timestamps');
  }
  args.push(
    '--format',
    'json',
    '--threshold',
    String(options.vad.threshold),
    '--speech-pad-ms',
    String(options.vad.speechPadMs),
    '--min-silence-duration-ms',
    String(options.vad.minSilenceDurationMs),
    '--max-speech-duration-s',
    String(options.vad.maxSpeechDurationS),
    '--min-speech-duration-ms',
    String(options.vad.minSpeechDurationMs),
  );

  if (options.language !== 'auto' && model.startsWith('qwen3-asr')) {
    args.push('--language', options.language);
  }
  if (options.device) {
    args.push('--device', options.device);
  }
  if (typeof options.threads === 'number' && options.threads > 0) {
    args.push('--threads', String(options.threads));
  }
  if (options.prompt) {
    args.push('--prompt', options.prompt);
  }
  args.push(options.wavPath);

  const { stdoutText, stderrText, exitCode } = await execProcess(
    options.storage.speechBinPath,
    args,
    {
      env,
      signal: options.signal,
      onStderrLine: options.onStderrLine,
    },
  );
  if (exitCode !== 0 && exitCode !== 3) {
    throw new Error(`speech.cpp 推理失败 (exit ${exitCode}): ${stderrText.trim()}`);
  }

  const lines = stdoutText
    .split(/\r?\n/)
    .map((l) => l.trim())
    .filter(Boolean);
  if (lines.length === 0) {
    throw new Error(`speech.cpp 未返回有效输出: ${stderrText.trim()}`);
  }

  const parsed = JSON.parse(lines[0]) as SpeechCppJsonOutput;
  const tokens: WordTimestamp[] = (parsed.tokens ?? [])
    .filter(
      (t) =>
        typeof t.start === 'number' &&
        typeof t.end === 'number' &&
        Number.isFinite(t.start) &&
        Number.isFinite(t.end),
    )
    .map((t) => ({
      text: t.text ?? '',
      start: Math.max(0, t.start),
      end: Math.max(t.start, t.end),
    }));

  const rawSegments: SpeechCppJsonSegment[] = (parsed.segments ?? parsed.regions ?? []).filter(
    (s) =>
      typeof s.start === 'number' &&
      typeof s.end === 'number' &&
      Number.isFinite(s.start) &&
      Number.isFinite(s.end),
  );

  const segments = attachTokensToSegments(rawSegments, tokens);
  const stats = parseStderrStats(stderrText);

  return {
    file: parsed.file,
    text: parsed.text ?? '',
    language: options.language,
    model,
    segments,
    tokens,
    languages: parsed.languages,
    stop: parsed.stop,
    untimed: parsed.untimed,
    stats,
    raw: { mode: 'vad', ...parsed },
  };
}
