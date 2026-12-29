import { spawn, spawnSync } from 'node:child_process';
import { existsSync } from 'node:fs';
import type { LanguageMode, SubtitleSegment } from '../types';

export interface AlignerAvailability {
  available: boolean;
  reason?: string;
  /** Optional resolved endpoint or binary path */
  location?: string;
}

export interface AlignOptions {
  language: LanguageMode;
  modelDir: string;
  cacheDir: string;
  device?: string;
  /** Optional external endpoint (e.g. local HTTP sidecar) */
  endpointUrl?: string;
  /** Optional external executable or Python script path */
  pluginPath?: string;
  /** Optional full reference transcript text (script-alignment mode) */
  referenceText?: string;
  /** When true, keep 1-to-1 line boundaries and preserve per-line metadata such as translation */
  preserveLineCount?: boolean;
  signal?: AbortSignal;
}

export interface AlignResult {
  pluginId: string;
  segments: SubtitleSegment[];
  applied: boolean;
  note?: string;
}

/**
 * Pluggable forced-alignment contract.
 * Main desktop app ships lightweight and delegates optional heavy aligners
 * to modular plugins without inflating the base installer.
 */
export interface ForcedAlignerPlugin {
  readonly id: string;
  readonly displayName: string;
  readonly license: string;
  /** True when the plugin is installed/loaded externally outside the core bundle */
  readonly isExternalPlugin: boolean;
  readonly supportedLanguages: LanguageMode[];
  readonly description: string;

  checkAvailable(
    options: Pick<AlignOptions, 'modelDir' | 'endpointUrl' | 'pluginPath'>,
  ): Promise<AlignerAvailability>;
  align(
    audioWavPath: string,
    segments: SubtitleSegment[],
    options: AlignOptions,
  ): Promise<AlignResult>;
}

async function probeHealthEndpoint(endpointUrl: string): Promise<AlignerAvailability> {
  const base = endpointUrl.trim().replace(/\/+$/, '');
  const controller = new AbortController();
  const timer = setTimeout(() => controller.abort(), 1500);
  try {
    const res = await fetch(`${base}/health`, { signal: controller.signal });
    if (res.ok) {
      return { available: true, location: base };
    }
    return {
      available: false,
      reason: `侧车服务返回 HTTP ${res.status}（${base}/health）`,
      location: base,
    };
  } catch (err) {
    const msg = err instanceof Error ? err.message : String(err);
    return {
      available: false,
      reason: `无法连接到侧车服务 ${base}（${msg}）`,
      location: base,
    };
  } finally {
    clearTimeout(timer);
  }
}

async function callHttpAlign(
  endpointUrl: string,
  audioWavPath: string,
  segments: SubtitleSegment[],
  options: AlignOptions,
): Promise<SubtitleSegment[]> {
  const base = endpointUrl.trim().replace(/\/+$/, '');
  const res = await fetch(`${base}/align`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    signal: options.signal,
    body: JSON.stringify({
      audioWavPath,
      segments,
      language: options.language,
      referenceText: options.referenceText,
      preserveLineCount: Boolean(options.preserveLineCount),
      modelDir: options.modelDir,
    }),
  });
  if (!res.ok) {
    throw new Error(`对齐服务返回错误 HTTP ${res.status}: ${await res.text()}`);
  }
  const data = (await res.json()) as { segments?: SubtitleSegment[] };
  if (!Array.isArray(data.segments)) {
    throw new Error('对齐服务返回数据缺少 segments 数组。');
  }
  return data.segments;
}

async function callSubprocessAlign(
  pluginPath: string,
  audioWavPath: string,
  segments: SubtitleSegment[],
  options: AlignOptions,
): Promise<SubtitleSegment[]> {
  return new Promise((resolve, reject) => {
    if (options.signal?.aborted) {
      reject(new Error('任务已取消'));
      return;
    }

    const child = spawn(
      pluginPath,
      ['--audio', audioWavPath, '--lang', options.language, '--json'],
      { windowsHide: true, stdio: ['pipe', 'pipe', 'pipe'] },
    );
    const outChunks: Buffer[] = [];
    const errChunks: Buffer[] = [];
    let aborted = false;

    const onAbort = () => {
      aborted = true;
      if (process.platform === 'win32' && child.pid) {
        try {
          spawnSync('taskkill', ['/PID', String(child.pid), '/T', '/F'], {
            windowsHide: true,
            stdio: 'ignore',
          });
          return;
        } catch {
          // fall back to child.kill()
        }
      }
      try {
        child.kill();
      } catch {
        // ignore kill race
      }
    };
    options.signal?.addEventListener('abort', onAbort, { once: true });

    child.stdout.on('data', (c: Buffer) => outChunks.push(c));
    child.stderr.on('data', (c: Buffer) => errChunks.push(c));
    child.on('error', (err) => {
      options.signal?.removeEventListener('abort', onAbort);
      reject(err);
    });
    child.on('close', (code) => {
      options.signal?.removeEventListener('abort', onAbort);
      if (aborted) {
        reject(new Error('任务已取消'));
        return;
      }
      if (code !== 0) {
        reject(
          new Error(
            `外部插件执行失败 (exit ${code}): ${Buffer.concat(errChunks).toString('utf8').trim()}`,
          ),
        );
        return;
      }
      try {
        const raw = Buffer.concat(outChunks).toString('utf8').trim();
        const data = JSON.parse(raw) as { segments?: SubtitleSegment[] };
        if (!Array.isArray(data.segments)) {
          throw new Error('插件输出缺少 segments 数组。');
        }
        resolve(data.segments);
      } catch (e) {
        reject(e);
      }
    });
    child.stdin.write(
      JSON.stringify({
        segments,
        referenceText: options.referenceText,
        preserveLineCount: Boolean(options.preserveLineCount),
      }),
    );
    child.stdin.end();
  });
}

/**
 * Default baseline aligner: keeps ASR's native segment and token timestamps as-is.
 */
export class PassthroughAligner implements ForcedAlignerPlugin {
  readonly id = 'passthrough';
  readonly displayName = 'ASR 原生时间戳（极速直通）';
  readonly license = 'MIT';
  readonly isExternalPlugin = false;
  readonly supportedLanguages: LanguageMode[] = ['ja', 'en', 'zh', 'auto'];
  readonly description =
    '直接使用语音识别模型（Haas-ja v1.5 / Parakeet-TDT）输出的原生句/词时间戳，已完成起点校准，零额外耗时与显存开销。';

  async checkAvailable(): Promise<AlignerAvailability> {
    return { available: true };
  }

  async align(
    _audioWavPath: string,
    segments: SubtitleSegment[],
    _options: AlignOptions,
  ): Promise<AlignResult> {
    return {
      pluginId: this.id,
      segments,
      applied: false,
      note: '直通模式：已保留 ASR 原生时间戳与停顿校准。',
    };
  }
}

/**
 * Default precision forced-aligner plugin: Qwen3-ForcedAligner-0.6B (Apache 2.0).
 * Connects to a local HTTP sidecar (GET /health, POST /align) so the main Electron
 * bundle stays tiny and Python/PyTorch-free.
 */
export class Qwen3ForcedAlignerPlugin implements ForcedAlignerPlugin {
  readonly id = 'qwen3';
  readonly displayName = 'Qwen3-ForcedAligner-0.6B（默认精对齐）';
  readonly license = 'Apache-2.0';
  readonly isExternalPlugin = false;
  readonly supportedLanguages: LanguageMode[] = ['ja', 'en', 'zh', 'auto'];
  readonly description =
    '英/日/中通吃的非自回归强制对齐模型，商用安全。请在「高级与插件」中配置本地 HTTP 侧车服务地址（例如 http://127.0.0.1:8787）。';

  async checkAvailable(
    options: Pick<AlignOptions, 'modelDir' | 'endpointUrl' | 'pluginPath'>,
  ): Promise<AlignerAvailability> {
    if (options.endpointUrl && options.endpointUrl.trim()) {
      return probeHealthEndpoint(options.endpointUrl);
    }
    return {
      available: false,
      reason: '未配置 Qwen3-ForcedAligner 侧车地址。请在「高级与插件」中填写（如 http://127.0.0.1:8787），或先使用直通模式。',
      location: options.modelDir,
    };
  }

  async align(
    audioWavPath: string,
    segments: SubtitleSegment[],
    options: AlignOptions,
  ): Promise<AlignResult> {
    const status = await this.checkAvailable(options);
    if (!status.available || !options.endpointUrl) {
      throw new Error(`[aligner:${this.id}] ${status.reason ?? 'Unavailable'}`);
    }
    const aligned = await callHttpAlign(options.endpointUrl, audioWavPath, segments, options);
    return {
      pluginId: this.id,
      segments: aligned,
      applied: true,
      note: `已通过 Qwen3-ForcedAligner 侧车完成强制精对齐（${aligned.length} 句）。`,
    };
  }
}

/**
 * Optional external plugin: nyra-forced-aligner (non-commercial weights).
 * Strictly excluded from the main Electron bundle to keep installer small and
 * maintain commercial-safe open-source distribution.
 */
export class NyraForcedAlignerExternalPlugin implements ForcedAlignerPlugin {
  readonly id = 'nyra';
  readonly displayName = 'nyra-forced-aligner（可选外部插件）';
  readonly license = '外部扩展';
  readonly isExternalPlugin = true;
  readonly supportedLanguages: LanguageMode[] = ['en', 'ja'];
  readonly description =
    '独立扩展对齐引擎，适合英语口语与细微发声精修；自行安装后可通过本地路径或 HTTP 地址接入。';

  async checkAvailable(
    options: Pick<AlignOptions, 'modelDir' | 'endpointUrl' | 'pluginPath'>,
  ): Promise<AlignerAvailability> {
    if (options.endpointUrl && options.endpointUrl.trim()) {
      return probeHealthEndpoint(options.endpointUrl);
    }
    if (options.pluginPath && options.pluginPath.trim()) {
      const p = options.pluginPath.trim();
      if (existsSync(p)) {
        return { available: true, location: p };
      }
      return {
        available: false,
        reason: `外部插件路径不存在：${p}`,
        location: p,
      };
    }
    return {
      available: false,
      reason: '未挂载外部插件。请先自行安装 nyra-forced-aligner，再在「高级与插件」中填写插件路径或 HTTP 地址。',
    };
  }

  async align(
    audioWavPath: string,
    segments: SubtitleSegment[],
    options: AlignOptions,
  ): Promise<AlignResult> {
    const status = await this.checkAvailable(options);
    if (!status.available) {
      throw new Error(`[aligner:${this.id}] ${status.reason ?? 'Unavailable'}`);
    }
    const aligned = options.endpointUrl?.trim()
      ? await callHttpAlign(options.endpointUrl, audioWavPath, segments, options)
      : await callSubprocessAlign(options.pluginPath!.trim(), audioWavPath, segments, options);
    return {
      pluginId: this.id,
      segments: aligned,
      applied: true,
      note: `已通过外部插件 nyra-forced-aligner 完成对齐（${aligned.length} 句）。`,
    };
  }
}

export class AlignerRegistry {
  private readonly plugins = new Map<string, ForcedAlignerPlugin>();

  register(plugin: ForcedAlignerPlugin): this {
    this.plugins.set(plugin.id, plugin);
    return this;
  }

  get(id: string): ForcedAlignerPlugin | undefined {
    return this.plugins.get(id);
  }

  require(id: string): ForcedAlignerPlugin {
    const plugin = this.plugins.get(id);
    if (!plugin) {
      const known = [...this.plugins.keys()].join(', ');
      throw new Error(`Unknown aligner plugin "${id}". Available: ${known}`);
    }
    return plugin;
  }

  list(): ForcedAlignerPlugin[] {
    return [...this.plugins.values()];
  }
}

export function createDefaultAlignerRegistry(): AlignerRegistry {
  return new AlignerRegistry()
    .register(new PassthroughAligner())
    .register(new Qwen3ForcedAlignerPlugin())
    .register(new NyraForcedAlignerExternalPlugin());
}
