import { spawn } from 'node:child_process';
import { existsSync, mkdirSync, rmSync } from 'node:fs';
import { readFile } from 'node:fs/promises';
import path from 'node:path';
import { isAnnotationLine } from './cross-lingual-aligner';
import type {
  AsrResult,
  CloudAsrSettings,
  LanguageMode,
  LlmSettings,
  LlmTargetLang,
  LlmTaskProgress,
  LlmTaskResult,
  ProgressEvent,
  StorageConfig,
  SubtitleSegment,
} from './types';
import { chunkWavAtEnergyValleys } from './wav-chunker';

function normalizeBaseUrl(raw: string): string {
  return raw.trim().replace(/\/+$/, '');
}

const TARGET_LANG_LABELS: Record<LlmTargetLang, string> = {
  'zh-CN': '简体中文',
  'zh-TW': '繁体中文',
  en: 'English',
  ja: '日本語',
};

function formatFetchError(err: unknown): string {
  if (!(err instanceof Error)) return String(err);
  const cause = (err as { cause?: { code?: string; message?: string } }).cause;
  const detail = cause?.code || cause?.message;
  if (detail) {
    return `网络请求中断（${detail}）`;
  }
  if (/fetch failed/i.test(err.message)) {
    return '网络请求中断（连接被中转站断开或超时）';
  }
  return err.message;
}

function isRetryableHttpStatus(status: number): boolean {
  return status === 408 || status === 429 || (status >= 500 && status <= 504);
}

function sleepWithAbort(ms: number, signal?: AbortSignal): Promise<void> {
  return new Promise((resolve, reject) => {
    if (signal?.aborted) {
      reject(new Error('已取消任务'));
      return;
    }
    const timer = setTimeout(() => {
      signal?.removeEventListener('abort', onAbort);
      resolve();
    }, ms);
    const onAbort = () => {
      clearTimeout(timer);
      reject(new Error('已取消任务'));
    };
    signal?.addEventListener('abort', onAbort, { once: true });
  });
}

function createLinkedTimeoutSignal(timeoutMs: number, parentSignal?: AbortSignal) {
  const ctrl = new AbortController();
  let timedOut = false;
  const timer = setTimeout(() => {
    timedOut = true;
    ctrl.abort(new Error('请求超时'));
  }, timeoutMs);
  const onParentAbort = () => {
    clearTimeout(timer);
    ctrl.abort(new Error('已取消任务'));
  };
  if (parentSignal?.aborted) {
    onParentAbort();
  } else {
    parentSignal?.addEventListener('abort', onParentAbort, { once: true });
  }
  return {
    signal: ctrl.signal,
    isTimedOut: () => timedOut,
    cleanup: () => {
      clearTimeout(timer);
      parentSignal?.removeEventListener('abort', onParentAbort);
    },
  };
}

function transcodeToMp3(
  ffmpegPath: string,
  inputWav: string,
  outputMp3: string,
  signal?: AbortSignal,
): Promise<void> {
  return new Promise((resolve, reject) => {
    if (signal?.aborted) {
      reject(new Error('任务已取消'));
      return;
    }
    const args = [
      '-y',
      '-hide_banner',
      '-loglevel',
      'error',
      '-i',
      inputWav,
      '-ac',
      '1',
      '-ar',
      '16000',
      '-c:a',
      'libmp3lame',
      '-b:a',
      '48k',
      outputMp3,
    ];
    const child = spawn(ffmpegPath, args, { windowsHide: true, stdio: ['ignore', 'ignore', 'pipe'] });
    const errChunks: Buffer[] = [];
    let settled = false;

    const cleanup = () => signal?.removeEventListener('abort', onAbort);
    const onAbort = () => {
      if (settled) return;
      settled = true;
      cleanup();
      try {
        child.kill();
      } catch {}
      reject(new Error('任务已取消'));
    };
    signal?.addEventListener('abort', onAbort, { once: true });

    child.stderr.on('data', (c: Buffer) => errChunks.push(c));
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
      if (code === 0) resolve();
      else reject(new Error(`音频压缩为 MP3 失败 (exit ${code}): ${Buffer.concat(errChunks).toString('utf8').trim()}`));
    });
  });
}

interface CloudTranscriptionJson {
  text?: string;
  language?: string;
  segments?: Array<{ start?: number; end?: number; text?: string }>;
}

async function uploadAudioChunk(
  baseUrl: string,
  apiKey: string,
  model: string,
  mp3Bytes: Uint8Array,
  fileName: string,
  language: LanguageMode,
  prompt: string | undefined,
  signal?: AbortSignal,
): Promise<CloudTranscriptionJson> {
  const maxAttempts = 3;
  let lastErr: Error | null = null;

  for (let attempt = 1; attempt <= maxAttempts; attempt++) {
    if (signal?.aborted) throw new Error('任务已取消');
    const linked = createLinkedTimeoutSignal(120_000, signal);
    try {
      const sendRequest = async (useVerbose: boolean): Promise<Response> => {
        const form = new FormData();
        const copy = new Uint8Array(mp3Bytes.byteLength);
        copy.set(mp3Bytes);
        form.append('file', new Blob([copy], { type: 'audio/mpeg' }), fileName);
        form.append('model', model);
        form.append('response_format', useVerbose ? 'verbose_json' : 'json');
        if (useVerbose) {
          form.append('timestamp_granularities[]', 'segment');
        }
        if (language !== 'auto') {
          form.append('language', language);
        }
        if (prompt && prompt.trim()) {
          form.append('prompt', prompt.trim());
        }
        return fetch(`${baseUrl}/audio/transcriptions`, {
          method: 'POST',
          headers: { Authorization: `Bearer ${apiKey}` },
          body: form,
          signal: linked.signal,
        });
      };

      let res = await sendRequest(true);
      if (res.status === 400 || res.status === 422) {
        // Some OpenAI-compatible relays only support response_format=json
        res = await sendRequest(false);
      }
      if (!res.ok) {
        const bodyText = await res.text().catch(() => '');
        const err = new Error(`云端听写 API 错误 HTTP ${res.status}: ${bodyText.slice(0, 300)}`);
        if (attempt < maxAttempts && isRetryableHttpStatus(res.status)) {
          lastErr = err;
          await sleepWithAbort(attempt * 1500, signal);
          continue;
        }
        throw err;
      }
      return (await res.json()) as CloudTranscriptionJson;
    } catch (err) {
      if (signal?.aborted) throw new Error('任务已取消');
      lastErr = new Error(
        linked.isTimedOut()
          ? '云端听写请求超时（120s）'
          : formatFetchError(err),
      );
      if (attempt < maxAttempts && !(err instanceof Error && /HTTP 40[13]|HTTP 400|HTTP 422/.test(err.message))) {
        await sleepWithAbort(attempt * 1500, signal);
        continue;
      }
      throw lastErr;
    } finally {
      linked.cleanup();
    }
  }
  throw lastErr ?? new Error('云端听写请求失败');
}

/**
 * Cloud OpenAI-compatible speech-to-text (`/audio/transcriptions`).
 * Splits long audio into ~10-minute energy-valley chunks compressed to 48kbps mono MP3
 * so every upload stays safely under the typical 25 MB API limit.
 */
export async function runCloudAsr(options: {
  wavPath: string;
  language: LanguageMode;
  cloudAsr: CloudAsrSettings;
  storage: StorageConfig;
  prompt?: string;
  signal?: AbortSignal;
  onProgress?: (ev: ProgressEvent) => void;
}): Promise<AsrResult> {
  const baseUrl = normalizeBaseUrl(options.cloudAsr.baseUrl);
  const apiKey = options.cloudAsr.apiKey.trim();
  const model = options.cloudAsr.model.trim();
  if (!baseUrl || !apiKey || !model) {
    throw new Error('请先在「设置 → 云端 AI 接口」中填写完整的云端听写 Base URL、API Key 与模型名。');
  }

  const baseName = path.basename(options.wavPath, path.extname(options.wavPath));
  const tempDir = path.join(options.storage.cacheDir, `cloud_asr_${baseName}_${Date.now()}`);
  mkdirSync(tempDir, { recursive: true });

  const startMs = performance.now();
  try {
    options.onProgress?.({
      stage: 'chunk',
      percent: 25,
      message: '正在按停顿点切片并压缩为轻量 MP3（适配云端上传限制）…',
    });

    const { chunks, totalDurationSec } = await chunkWavAtEnergyValleys({
      wavPath: options.wavPath,
      outputDir: tempDir,
      targetChunkSec: 600,
      searchRadiusSec: 20,
    });

    const mergedSegments: SubtitleSegment[] = [];
    const texts: string[] = [];
    const languages: string[] = [];
    const rawChunks: unknown[] = [];

    for (let i = 0; i < chunks.length; i++) {
      if (options.signal?.aborted) throw new Error('任务已取消');
      const chunk = chunks[i];
      const mp3Path = path.join(tempDir, `chunk_${String(i).padStart(3, '0')}.mp3`);
      await transcodeToMp3(options.storage.ffmpegPath, chunk.filePath, mp3Path, options.signal);
      const mp3Bytes = await readFile(mp3Path);

      const pct = Math.min(82, Math.round(30 + ((i + 0.5) / Math.max(1, chunks.length)) * 52));
      options.onProgress?.({
        stage: 'asr',
        percent: pct,
        message: `云端听写中（${i + 1} / ${chunks.length} 段 · ${model}）…`,
        chunkIndex: i + 1,
        chunkTotal: chunks.length,
      });

      const parsed = await uploadAudioChunk(
        baseUrl,
        apiKey,
        model,
        mp3Bytes,
        path.basename(mp3Path),
        options.language,
        options.prompt,
        options.signal,
      );
      rawChunks.push({
        chunk: chunk.fileName,
        offsetSec: Number(chunk.startSec.toFixed(3)),
        durationSec: Number(chunk.durationSec.toFixed(3)),
        ...parsed,
      });

      const chunkText = (parsed.text ?? '').trim();
      if (chunkText) texts.push(chunkText);
      if (parsed.language && !languages.includes(parsed.language)) {
        languages.push(parsed.language);
      }

      const segs = Array.isArray(parsed.segments) ? parsed.segments : [];
      if (segs.length > 0) {
        for (const s of segs) {
          const t = (s.text ?? '').trim();
          if (!t) continue;
          const st = Math.max(0, Number(s.start ?? 0) + chunk.startSec);
          const ed = Math.max(st + 0.05, Number(s.end ?? s.start ?? 0) + chunk.startSec);
          mergedSegments.push({
            start: Number(st.toFixed(3)),
            end: Number(ed.toFixed(3)),
            text: t,
          });
        }
      } else if (chunkText) {
        mergedSegments.push({
          start: Number(chunk.startSec.toFixed(3)),
          end: Number((chunk.startSec + chunk.durationSec).toFixed(3)),
          text: chunkText,
        });
      }
    }

    const procMs = Math.max(1, Math.round(performance.now() - startMs));
    return {
      file: options.wavPath,
      text: texts.join(options.language === 'en' ? ' ' : ''),
      language: options.language,
      model: `cloud:${model}`,
      segments: mergedSegments,
      tokens: [],
      languages: languages.length > 0 ? languages : undefined,
      stats: {
        audioDurationSec: Number(totalDurationSec.toFixed(2)),
        processTimeMs: procMs,
        rtfx: Number((totalDurationSec / (procMs / 1000)).toFixed(1)),
        rawStderr: '',
      },
      raw: {
        mode: 'cloud-asr',
        provider: baseUrl,
        model,
        chunkCount: chunks.length,
        chunks: rawChunks,
      },
    };
  } finally {
    if (existsSync(tempDir)) {
      rmSync(tempDir, { recursive: true, force: true });
    }
  }
}

function createStreamAbortController(
  idleTimeoutMs: number,
  hardTimeoutMs: number,
  parentSignal?: AbortSignal,
) {
  const ctrl = new AbortController();
  let timedOutReason: string | null = null;
  let idleTimer: ReturnType<typeof setTimeout> | null = null;

  const armIdle = () => {
    if (idleTimer) clearTimeout(idleTimer);
    idleTimer = setTimeout(() => {
      timedOutReason = `空闲超时（${Math.round(idleTimeoutMs / 1000)}s 未收到数据）`;
      ctrl.abort(new Error(timedOutReason));
    }, idleTimeoutMs);
  };

  const hardTimer = setTimeout(() => {
    timedOutReason = `请求超时（${Math.round(hardTimeoutMs / 1000)}s）`;
    ctrl.abort(new Error(timedOutReason));
  }, hardTimeoutMs);

  const cleanup = () => {
    if (idleTimer) {
      clearTimeout(idleTimer);
      idleTimer = null;
    }
    clearTimeout(hardTimer);
    parentSignal?.removeEventListener('abort', onParentAbort);
  };

  const onParentAbort = () => {
    cleanup();
    ctrl.abort(new Error('已取消任务'));
  };

  if (parentSignal?.aborted) {
    onParentAbort();
  } else {
    parentSignal?.addEventListener('abort', onParentAbort, { once: true });
    armIdle();
  }

  return {
    signal: ctrl.signal,
    touch: () => {
      if (!ctrl.signal.aborted) armIdle();
    },
    getTimeoutReason: () => timedOutReason,
    cleanup,
  };
}

async function readChatCompletionContent(
  res: Response,
  guard: ReturnType<typeof createStreamAbortController>,
): Promise<string> {
  const contentType = (res.headers.get('content-type') ?? '').toLowerCase();
  if (contentType.includes('application/json') || !res.body) {
    const data = (await res.json()) as {
      choices?: Array<{ message?: { content?: string } }>;
    };
    return data.choices?.[0]?.message?.content ?? '';
  }

  const reader = res.body.getReader();
  const decoder = new TextDecoder('utf-8');
  let buffer = '';
  let sawSseData = false;
  let sawDone = false;
  const contentParts: string[] = [];
  const rawParts: string[] = [];

  const handleLine = (rawLine: string) => {
    const line = rawLine.trim();
    if (!line || line.startsWith(':')) return;
    if (!line.startsWith('data:')) return;
    sawSseData = true;
    const payload = line.slice(5).trim();
    if (!payload) return;
    if (payload === '[DONE]') {
      sawDone = true;
      return;
    }
    try {
      const parsed = JSON.parse(payload) as {
        choices?: Array<{
          delta?: { content?: string | null };
          message?: { content?: string | null };
        }>;
      };
      const piece =
        parsed.choices?.[0]?.delta?.content ?? parsed.choices?.[0]?.message?.content;
      if (typeof piece === 'string' && piece.length > 0) {
        contentParts.push(piece);
      }
    } catch {
      // ignore malformed keepalive/partial SSE JSON frames
    }
  };

  try {
    while (!sawDone) {
      const { value, done } = await reader.read();
      if (done) break;
      guard.touch();
      const chunk = decoder.decode(value, { stream: true });
      if (!sawSseData) rawParts.push(chunk);
      buffer += chunk;
      const lines = buffer.split(/\r?\n/);
      buffer = lines.pop() ?? '';
      for (const line of lines) {
        handleLine(line);
        if (sawDone) break;
      }
    }
    const tail = decoder.decode();
    if (tail) {
      if (!sawSseData) rawParts.push(tail);
      buffer += tail;
    }
    if (buffer.trim()) {
      handleLine(buffer);
    }
  } finally {
    if (sawDone || guard.signal.aborted) {
      void reader.cancel().catch(() => {});
    }
  }

  if (sawSseData) {
    return contentParts.join('');
  }
  const rawText = rawParts.join('').trim();
  if (!rawText) return '';
  const data = JSON.parse(rawText) as {
    choices?: Array<{ message?: { content?: string } }>;
  };
  return data.choices?.[0]?.message?.content ?? '';
}

class NonRetryableLlmError extends Error {}

function parseJsonArrayResponse(content: string): Array<{ id: number; text: string }> {
  let cleaned = content
    .replace(/<think>[\s\S]*?<\/think>/gi, '')
    .replace(/<think>[\s\S]*$/gi, '')
    .trim();
  const fenceMatch = cleaned.match(/```(?:json)?\s*([\s\S]*?)```/i);
  if (fenceMatch) {
    cleaned = fenceMatch[1].trim();
  }

  let parsed: unknown;
  try {
    parsed = JSON.parse(cleaned);
  } catch {
    const startIdx = cleaned.indexOf('[');
    const endIdx = cleaned.lastIndexOf(']');
    if (startIdx >= 0 && endIdx > startIdx) {
      parsed = JSON.parse(cleaned.slice(startIdx, endIdx + 1));
    } else {
      throw new Error('模型返回内容不是合法的 JSON 数组。');
    }
  }

  if (Array.isArray(parsed)) {
    return parsed
      .filter(
        (x): x is { id: number; text: string } =>
          typeof x === 'object' &&
          x !== null &&
          typeof (x as { id?: unknown }).id === 'number' &&
          typeof (x as { text?: unknown }).text === 'string',
      )
      .map((x) => ({ id: x.id, text: x.text.trim() }));
  }

  if (parsed && typeof parsed === 'object') {
    for (const v of Object.values(parsed as Record<string, unknown>)) {
      if (Array.isArray(v)) {
        return v
          .filter(
            (x): x is { id: number; text: string } =>
              typeof x === 'object' &&
              x !== null &&
              typeof (x as { id?: unknown }).id === 'number' &&
              typeof (x as { text?: unknown }).text === 'string',
          )
          .map((x) => ({ id: x.id, text: x.text.trim() }));
      }
    }
  }

  throw new Error('模型返回 JSON 中未找到字幕数组。');
}

function buildLlmPrompts(
  mode: 'proofread' | 'translate',
  language: LanguageMode,
  targetLang: LlmTargetLang,
  customPrompt: string,
  prevContext: string[],
  items: Array<{ id: number; text: string }>,
  nextContext: string[],
): { system: string; user: string } {
  const customNote = customPrompt.trim() ? `\n术语/专有名词/风格要求：${customPrompt.trim()}` : '';
  const langHint =
    language === 'ja' ? '日语' : language === 'en' ? '英语' : language === 'zh' ? '中文' : '多语混说';

  const system =
    mode === 'proofread'
      ? [
          '你是资深影视字幕校对编辑。任务：结合上下文修正语音识别结果中的明显同音错字、误听、专有名词拼写与标点错误。',
          '严格规则：',
          '1. 只能修改待处理列表（items）中的 text，绝不能合并、拆分、增删条目，保留每个 id 原样返回。',
          '2. 如果某句没有明显错误，保持原文不变。',
          '3. 不要翻译，保持原语言（' + langHint + '）。',
          '4. 只输出严格的 JSON 数组：[{"id": 数字, "text": "校对后文本"}]，不要输出任何解释或多余文字。',
          customNote,
        ].join('\n')
      : [
          `你是资深影视字幕译制编辑。任务：结合上下文将待处理字幕（${langHint}）自然、口语化、忠实地翻译成${TARGET_LANG_LABELS[targetLang]}。`,
          '严格规则：',
          '1. 逐条对应待处理列表（items），绝不能合并、拆分、增删条目，保留每个 id 原样返回。',
          '2. 译文简练自然，符合影视对白阅读节奏。',
          '3. 只输出严格的 JSON 数组：[{"id": 数字, "text": "译文"}]，不要输出任何解释或多余文字。',
          customNote,
        ].join('\n');

  const user = JSON.stringify({
    prevContext,
    items,
    nextContext,
  });

  return { system, user };
}

/**
 * Batch subtitle proofreading or context-aware bilingual translation using any
 * OpenAI-compatible `/chat/completions` API. Never alters line count or timestamps.
 */
export async function runLlmSubtitleTask(options: {
  mode: 'proofread' | 'translate';
  segments: SubtitleSegment[];
  language: LanguageMode;
  llm: LlmSettings;
  signal?: AbortSignal;
  onProgress?: (ev: LlmTaskProgress) => void;
}): Promise<LlmTaskResult> {
  const baseUrl = normalizeBaseUrl(options.llm.baseUrl);
  const apiKey = options.llm.apiKey.trim();
  const model = options.llm.model.trim();
  if (!baseUrl || !apiKey || !model) {
    throw new Error('请先在「设置 → 云端 AI 接口」中填写完整的 LLM Base URL、API Key 与模型名。');
  }
  if (options.segments.length === 0) {
    return { segments: [], changedCount: 0, skippedLines: 0 };
  }

  const BATCH_SIZE = 20;
  const CONTEXT_LINES = 3;
  const MIN_SPLIT_SIZE = 5;
  const MAX_ATTEMPTS = 2;
  const IDLE_TIMEOUT_MS = 45_000;
  const HARD_TIMEOUT_MS = 120_000;

  const original = options.segments.map((s) => ({ ...s }));
  const updated = options.segments.map((s) => ({ ...s }));
  const totalBatches = Math.ceil(updated.length / BATCH_SIZE);
  const modeLabel = options.mode === 'proofread' ? 'AI 校对' : 'AI 翻译';

  let succeededSlices = 0;
  let skippedLines = 0;
  let lastAnyError: Error | null = null;

  const requestSlice = async (
    startIdx: number,
    endIdx: number,
    batchNum: number,
    pct: number,
    isSplit: boolean,
  ): Promise<Array<{ id: number; text: string }>> => {
    const prevContext = updated
      .slice(Math.max(0, startIdx - CONTEXT_LINES), startIdx)
      .map((s) => s.text);
    const nextContext = updated
      .slice(endIdx, Math.min(updated.length, endIdx + CONTEXT_LINES))
      .map((s) => s.text);
    const items = updated.slice(startIdx, endIdx).map((s, offset) => ({
      id: startIdx + offset,
      text: s.text,
    }));

    const { system, user } = buildLlmPrompts(
      options.mode,
      options.language,
      options.llm.targetLang,
      options.llm.customPrompt,
      prevContext,
      items,
      nextContext,
    );

    const maxTokens = Math.min(8192, Math.max(2048, items.length * 180));
    let lastError: Error | null = null;

    for (let attempt = 1; attempt <= MAX_ATTEMPTS; attempt++) {
      if (options.signal?.aborted) throw new Error('已取消任务');
      options.onProgress?.({
        mode: options.mode,
        percent: pct,
        message:
          attempt === 1
            ? isSplit
              ? `${modeLabel}中（第 ${batchNum}/${totalBatches} 批 · 小批 ${startIdx + 1}-${endIdx} 行）…`
              : `${modeLabel}中（第 ${batchNum} / ${totalBatches} 批 · ${startIdx + 1}-${endIdx} 行）…`
            : `网络波动，正在自动重试第 ${batchNum}/${totalBatches} 批（${startIdx + 1}-${endIdx} 行，第 ${attempt}/${MAX_ATTEMPTS} 次）…`,
      });

      const guard = createStreamAbortController(IDLE_TIMEOUT_MS, HARD_TIMEOUT_MS, options.signal);
      try {
        const res = await fetch(`${baseUrl}/chat/completions`, {
          method: 'POST',
          headers: {
            'Content-Type': 'application/json',
            Authorization: `Bearer ${apiKey}`,
          },
          signal: guard.signal,
          body: JSON.stringify({
            model,
            temperature: 0.2,
            stream: true,
            max_tokens: maxTokens,
            messages: [
              { role: 'system', content: system },
              { role: 'user', content: user },
            ],
          }),
        });

        if (!res.ok) {
          const errText = await res.text().catch(() => '');
          const msg = `${modeLabel} API 错误 HTTP ${res.status}: ${errText.slice(0, 300)}`;
          if (!isRetryableHttpStatus(res.status)) {
            throw new NonRetryableLlmError(msg);
          }
          throw new Error(msg);
        }

        guard.touch();
        const content = await readChatCompletionContent(res, guard);
        return parseJsonArrayResponse(content);
      } catch (err) {
        if (options.signal?.aborted) throw new Error('已取消任务');
        if (err instanceof NonRetryableLlmError) throw err;
        const timeoutReason = guard.getTimeoutReason();
        lastError = new Error(
          timeoutReason
            ? `${modeLabel}第 ${batchNum}/${totalBatches} 批${timeoutReason}`
            : `${modeLabel}第 ${batchNum}/${totalBatches} 批失败：${formatFetchError(err)}`,
        );
        lastAnyError = lastError;
        if (attempt >= MAX_ATTEMPTS) {
          throw lastError;
        }
        await sleepWithAbort(1200, options.signal);
      } finally {
        guard.cleanup();
      }
    }

    throw lastError ?? new Error(`${modeLabel}第 ${batchNum}/${totalBatches} 批未返回有效结果`);
  };

  const processSlice = async (
    startIdx: number,
    endIdx: number,
    batchNum: number,
    pct: number,
    isSplit = false,
  ): Promise<void> => {
    try {
      const mapped = await requestSlice(startIdx, endIdx, batchNum, pct, isSplit);
      const mapById = new Map<number, string>();
      for (const row of mapped) {
        if (row.id >= startIdx && row.id < endIdx && row.text) {
          mapById.set(row.id, row.text);
        }
      }
      for (let i = startIdx; i < endIdx; i++) {
        const val = mapById.get(i);
        if (!val) continue;
        if (options.mode === 'proofread') {
          updated[i].text = val;
        } else {
          updated[i].translation = val;
        }
      }
      succeededSlices++;
    } catch (err) {
      if (options.signal?.aborted || err instanceof NonRetryableLlmError) {
        throw err;
      }
      lastAnyError = err instanceof Error ? err : new Error(String(err));
      const sliceLen = endIdx - startIdx;
      if (sliceLen > MIN_SPLIT_SIZE) {
        const mid = Math.floor((startIdx + endIdx) / 2);
        options.onProgress?.({
          mode: options.mode,
          percent: pct,
          message: `第 ${batchNum}/${totalBatches} 批较慢或波动，自动拆小为 ${mid - startIdx} 行重试…`,
        });
        await processSlice(startIdx, mid, batchNum, pct, true);
        await processSlice(mid, endIdx, batchNum, pct, true);
      } else {
        skippedLines += sliceLen;
      }
    }
  };

  for (let b = 0; b < totalBatches; b++) {
    if (options.signal?.aborted) throw new Error('已取消任务');
    const startIdx = b * BATCH_SIZE;
    const endIdx = Math.min(updated.length, startIdx + BATCH_SIZE);
    const pct = Math.min(95, Math.round((b / totalBatches) * 90 + 5));
    await processSlice(startIdx, endIdx, b + 1, pct, false);
  }

  if (succeededSlices === 0) {
    throw lastAnyError ?? new Error(`${modeLabel}失败，请检查接口配置与网络连接`);
  }

  let changedCount = 0;
  for (let i = 0; i < updated.length; i++) {
    if (options.mode === 'proofread') {
      if (updated[i].text !== original[i].text) changedCount++;
    } else if ((updated[i].translation ?? '') !== (original[i].translation ?? '')) {
      changedCount++;
    }
  }

  options.onProgress?.({
    mode: options.mode,
    percent: 100,
    message:
      skippedLines > 0
        ? `${modeLabel}完成（跳过 ${skippedLines} 行超时片段）`
        : `${modeLabel}完成（共 ${updated.length} 行）`,
  });
  return { segments: updated, changedCount, skippedLines };
}

function parseCrossLingualMappingJson(
  content: string,
  validRefIds: Set<number>,
): Array<{ id: number; range: [number, number] }> {
  let cleaned = content
    .replace(/<think>[\s\S]*?<\/think>/gi, '')
    .replace(/<think>[\s\S]*$/gi, '')
    .trim();
  const fenceMatch = cleaned.match(/```(?:json)?\s*([\s\S]*?)```/i);
  if (fenceMatch) cleaned = fenceMatch[1].trim();

  let parsed: unknown;
  try {
    parsed = JSON.parse(cleaned);
  } catch {
    const s = cleaned.indexOf('[');
    const e = cleaned.lastIndexOf(']');
    if (s >= 0 && e > s) parsed = JSON.parse(cleaned.slice(s, e + 1));
    else throw new Error('语义挂轴返回内容不是合法 JSON 数组。');
  }

  let rows: unknown[] | null = Array.isArray(parsed) ? parsed : null;
  if (!rows && parsed && typeof parsed === 'object') {
    for (const v of Object.values(parsed as Record<string, unknown>)) {
      if (Array.isArray(v)) {
        rows = v;
        break;
      }
    }
  }
  if (!rows) throw new Error('语义挂轴返回 JSON 中未找到映射数组。');

  const out: Array<{ id: number; range: [number, number] }> = [];
  for (const item of rows) {
    if (!item || typeof item !== 'object') continue;
    const rec = item as { id?: unknown; r?: unknown };
    if (typeof rec.id !== 'number') continue;
    if (rec.r === null || rec.r === undefined) continue;
    if (typeof rec.r === 'number' && validRefIds.has(rec.r)) {
      out.push({ id: rec.id, range: [rec.r, rec.r] });
    } else if (Array.isArray(rec.r) && rec.r.length >= 1) {
      const a = Number(rec.r[0]);
      const b = Number(rec.r[rec.r.length - 1]);
      if (
        Number.isInteger(a) &&
        Number.isInteger(b) &&
        a <= b &&
        validRefIds.has(a) &&
        validRefIds.has(b)
      ) {
        out.push({ id: rec.id, range: [a, b] });
      }
    }
  }
  return out;
}

/**
 * Semantic cross-lingual mapping: uses a configured OpenAI-compatible LLM (SSE streaming
 * + adaptive batch splitting) to match translated subtitle lines onto exact local ASR/Qwen3
 * reference utterance indices. Never alters subtitle text.
 */
export async function runLlmCrossLingualMap(options: {
  shiftedSegments: SubtitleSegment[];
  refSegments: Array<{ start: number; end: number; text: string }>;
  audioLanguage: LanguageMode;
  llm: LlmSettings;
  signal?: AbortSignal;
  onProgress?: (ev: ProgressEvent) => void;
}): Promise<{ mapping: Map<number, [number, number]>; mappedCount: number; skippedLines: number }> {
  const baseUrl = normalizeBaseUrl(options.llm.baseUrl);
  const apiKey = options.llm.apiKey.trim();
  const model = options.llm.model.trim();
  if (!baseUrl || !apiKey || !model) {
    throw new Error('缺少 LLM API 配置');
  }

  const totalSubs = options.shiftedSegments.length;
  const totalRefs = options.refSegments.length;
  if (totalSubs === 0 || totalRefs === 0) {
    return { mapping: new Map(), mappedCount: 0, skippedLines: 0 };
  }

  const BATCH_SIZE = 25;
  const MIN_SPLIT_SIZE = 6;
  const MAX_ATTEMPTS = 2;
  const IDLE_TIMEOUT_MS = 45_000;
  const HARD_TIMEOUT_MS = 120_000;
  const langLabel =
    options.audioLanguage === 'ja'
      ? '日语'
      : options.audioLanguage === 'en'
        ? '英语'
        : options.audioLanguage === 'zh'
          ? '中文'
          : '原声';

  const mapping = new Map<number, [number, number]>();
  let succeededSlices = 0;
  let skippedLines = 0;
  let lastAnyError: Error | null = null;
  const totalBatches = Math.ceil(totalSubs / BATCH_SIZE);

  const systemPrompt = [
    `你是专业影视字幕跨语种对轴助手。你将收到两份列表：`,
    `- refs：视频里本地听写出来的${langLabel}台词（带索引 r 和参考时间 [start, end]）`,
    `- subs：待挂轴的翻译字幕（带索引 id 和大致参考时间 [start, end]）`,
    '任务：按语义对应关系，为每一条 subs 找到它对应的 refs 索引区间 [rStart, rEnd]。',
    '规则：',
    '1. 一对一时写 [r, r]；一句中文合并了多句原声时写 [rStart, rEnd]；多句中文拆分自同一句原声时，这几条 subs 都指向同一个 [r, r]。',
    '2. 屏幕注释或找不到对应语音的句子写 null。',
    '3. 保持时间顺序大致单调，只使用 refs 中实际存在的索引值。',
    '4. 只输出严格 JSON 数组：[{"id": 数字, "r": [rStart, rEnd] 或 null}]，不要输出任何解释或多余文字。',
  ].join('\n');

  const requestSlice = async (
    startIdx: number,
    endIdx: number,
    batchNum: number,
    pct: number,
  ): Promise<void> => {
    const subItems = [];
    let winMin = Infinity;
    let winMax = -Infinity;
    for (let i = startIdx; i < endIdx; i++) {
      const s = options.shiftedSegments[i];
      if (!s.text.trim() || isAnnotationLine(s.text)) continue;
      winMin = Math.min(winMin, s.start);
      winMax = Math.max(winMax, s.end);
      subItems.push({
        id: i,
        t: [Number(s.start.toFixed(2)), Number(s.end.toFixed(2))],
        text: s.text,
      });
    }
    if (subItems.length === 0) {
      succeededSlices++;
      return;
    }

    let candRefs: Array<{ r: number; t: [number, number]; text: string }> = [];
    for (const pad of [4.0, 9.0]) {
      candRefs = [];
      for (let r = 0; r < totalRefs; r++) {
        const ref = options.refSegments[r];
        if (!ref.text.trim()) continue;
        if (ref.end >= winMin - pad && ref.start <= winMax + pad) {
          candRefs.push({
            r,
            t: [Number(ref.start.toFixed(2)), Number(ref.end.toFixed(2))],
            text: ref.text,
          });
        }
      }
      if (candRefs.length >= 3) break;
    }
    if (candRefs.length === 0) {
      succeededSlices++;
      return;
    }
    if (candRefs.length > 65) {
      const center = (winMin + winMax) / 2;
      candRefs.sort(
        (a, b) =>
          Math.abs((a.t[0] + a.t[1]) / 2 - center) - Math.abs((b.t[0] + b.t[1]) / 2 - center),
      );
      candRefs = candRefs.slice(0, 65).sort((a, b) => a.r - b.r);
    }

    const validRefIds = new Set(candRefs.map((x) => x.r));
    const userPayload = JSON.stringify({ refs: candRefs, subs: subItems });
    const maxTokens = Math.min(4096, Math.max(1024, subItems.length * 60));

    let lastErr: Error | null = null;
    for (let attempt = 1; attempt <= MAX_ATTEMPTS; attempt++) {
      if (options.signal?.aborted) throw new Error('已取消任务');
      options.onProgress?.({
        stage: 'align',
        percent: pct,
        message:
          attempt === 1
            ? `AI 语义挂轴中（第 ${batchNum}/${totalBatches} 批 · ${startIdx + 1}-${endIdx} 行）…`
            : `网络波动，正在重试语义挂轴第 ${batchNum}/${totalBatches} 批…`,
      });

      const guard = createStreamAbortController(IDLE_TIMEOUT_MS, HARD_TIMEOUT_MS, options.signal);
      try {
        const res = await fetch(`${baseUrl}/chat/completions`, {
          method: 'POST',
          headers: {
            'Content-Type': 'application/json',
            Authorization: `Bearer ${apiKey}`,
          },
          signal: guard.signal,
          body: JSON.stringify({
            model,
            temperature: 0.1,
            stream: true,
            max_tokens: maxTokens,
            messages: [
              { role: 'system', content: systemPrompt },
              { role: 'user', content: userPayload },
            ],
          }),
        });
        if (!res.ok) {
          const errText = await res.text().catch(() => '');
          const msg = `语义挂轴 API 错误 HTTP ${res.status}: ${errText.slice(0, 240)}`;
          if (!isRetryableHttpStatus(res.status)) {
            throw new NonRetryableLlmError(msg);
          }
          throw new Error(msg);
        }
        guard.touch();
        const content = await readChatCompletionContent(res, guard);
        const rows = parseCrossLingualMappingJson(content, validRefIds);
        for (const row of rows) {
          if (row.id >= startIdx && row.id < endIdx) {
            mapping.set(row.id, row.range);
          }
        }
        succeededSlices++;
        return;
      } catch (err) {
        if (options.signal?.aborted) throw new Error('已取消任务');
        if (err instanceof NonRetryableLlmError) throw err;
        const timeoutReason = guard.getTimeoutReason();
        lastErr = new Error(
          timeoutReason
            ? `语义挂轴第 ${batchNum}/${totalBatches} 批${timeoutReason}`
            : `语义挂轴第 ${batchNum}/${totalBatches} 批失败：${formatFetchError(err)}`,
        );
        lastAnyError = lastErr;
        if (attempt >= MAX_ATTEMPTS) throw lastErr;
        await sleepWithAbort(1000, options.signal);
      } finally {
        guard.cleanup();
      }
    }
    throw lastErr ?? new Error('语义挂轴请求失败');
  };

  const processSlice = async (
    startIdx: number,
    endIdx: number,
    batchNum: number,
    pct: number,
  ): Promise<void> => {
    try {
      await requestSlice(startIdx, endIdx, batchNum, pct);
    } catch (err) {
      if (options.signal?.aborted || err instanceof NonRetryableLlmError) throw err;
      lastAnyError = err instanceof Error ? err : new Error(String(err));
      const len = endIdx - startIdx;
      if (len > MIN_SPLIT_SIZE) {
        const mid = Math.floor((startIdx + endIdx) / 2);
        await processSlice(startIdx, mid, batchNum, pct);
        await processSlice(mid, endIdx, batchNum, pct);
      } else {
        skippedLines += len;
      }
    }
  };

  for (let b = 0; b < totalBatches; b++) {
    if (options.signal?.aborted) throw new Error('已取消任务');
    const startIdx = b * BATCH_SIZE;
    const endIdx = Math.min(totalSubs, startIdx + BATCH_SIZE);
    const pct = Math.min(93, Math.round(86 + (b / totalBatches) * 7));
    await processSlice(startIdx, endIdx, b + 1, pct);
  }

  if (succeededSlices === 0 && lastAnyError) {
    throw lastAnyError;
  }

  return { mapping, mappedCount: mapping.size, skippedLines };
}

export async function testLlmConnection(
  llm: LlmSettings,
): Promise<{ ok: boolean; message: string }> {
  const baseUrl = normalizeBaseUrl(llm.baseUrl);
  const apiKey = llm.apiKey.trim();
  const model = llm.model.trim();
  if (!baseUrl || !apiKey || !model) {
    return { ok: false, message: '请填写 Base URL、API Key 与模型名' };
  }
  const ctrl = new AbortController();
  const timer = setTimeout(() => ctrl.abort(), 10000);
  try {
    const res = await fetch(`${baseUrl}/chat/completions`, {
      method: 'POST',
      headers: {
        'Content-Type': 'application/json',
        Authorization: `Bearer ${apiKey}`,
      },
      signal: ctrl.signal,
      body: JSON.stringify({
        model,
        max_tokens: 8,
        temperature: 0,
        messages: [{ role: 'user', content: 'Reply OK' }],
      }),
    });
    if (!res.ok) {
      const errText = await res.text().catch(() => '');
      return { ok: false, message: `HTTP ${res.status}：${errText.slice(0, 120)}` };
    }
    return { ok: true, message: `连接成功（${model}）` };
  } catch (err) {
    return {
      ok: false,
      message: err instanceof Error ? err.message : String(err),
    };
  } finally {
    clearTimeout(timer);
  }
}

export async function testCloudAsrConnection(
  cloudAsr: CloudAsrSettings,
): Promise<{ ok: boolean; message: string }> {
  const baseUrl = normalizeBaseUrl(cloudAsr.baseUrl);
  const apiKey = cloudAsr.apiKey.trim();
  const model = cloudAsr.model.trim();
  if (!baseUrl || !apiKey || !model) {
    return { ok: false, message: '请填写 Base URL、API Key 与模型名' };
  }
  const ctrl = new AbortController();
  const timer = setTimeout(() => ctrl.abort(), 10000);
  try {
    const res = await fetch(`${baseUrl}/models`, {
      method: 'GET',
      headers: { Authorization: `Bearer ${apiKey}` },
      signal: ctrl.signal,
    });
    if (res.ok) {
      return { ok: true, message: `连接与鉴权成功（${model}）` };
    }
    if (res.status === 401 || res.status === 403) {
      return { ok: false, message: `鉴权失败 HTTP ${res.status}，请检查 API Key` };
    }
    return { ok: false, message: `接口返回 HTTP ${res.status}（部分中转站不支持 /models，可直接实测）` };
  } catch (err) {
    return {
      ok: false,
      message: err instanceof Error ? err.message : String(err),
    };
  } finally {
    clearTimeout(timer);
  }
}
