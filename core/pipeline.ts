import { existsSync, mkdirSync } from 'node:fs';
import { readFile, stat, writeFile } from 'node:fs/promises';
import path from 'node:path';
import { createDefaultAlignerRegistry } from './aligner/interface';
import {
  buildAssContent,
  buildSrtContent,
  postProcessSegments,
  splitSegmentsByTokens,
} from './ass-exporter';
import { runCloudAsr, runLlmCrossLingualMap } from './cloud-ai';
import {
  alignCrossLingualSegments,
  applySemanticCrossLingualMapping,
  computePiecewiseShifts,
  isCrossLingualSubtitle,
  type CrossLingualAlignStats,
  type RefSpeechSegment,
} from './cross-lingual-aligner';
import { detectSceneChanges, snapSegmentsToScenes, type SceneSnapStats } from './scene-snap';
import { extractAudioWav, probeVideoResolution, runSpeechCppAsr } from './speech-engine';
import { isStandard16kMonoPcmWav } from './wav-chunker';
import type { ChunkingMode, LanguageMode, PipelineConfig, ProgressEvent, SubtitleSegment } from './types';
import {
  DEFAULT_POST_PROCESS_OPTIONS,
  DEFAULT_STORAGE_CONFIG,
  DEFAULT_VAD_OPTIONS,
  MODEL_PASSTHROUGH_TIMING,
} from './types';

function parseArgs(argv: string[]): Record<string, string | boolean> {
  const args: Record<string, string | boolean> = {};
  for (let i = 0; i < argv.length; i++) {
    const token = argv[i];
    if (!token.startsWith('--')) continue;
    const eqIdx = token.indexOf('=');
    if (eqIdx !== -1) {
      args[token.slice(2, eqIdx)] = token.slice(eqIdx + 1);
      continue;
    }
    const key = token.slice(2);
    const next = argv[i + 1];
    if (next && !next.startsWith('--')) {
      args[key] = next;
      i++;
    } else {
      args[key] = true;
    }
  }
  return args;
}

function ensureParentDir(filePath: string): void {
  const dir = path.dirname(filePath);
  if (!existsSync(dir)) {
    mkdirSync(dir, { recursive: true });
  }
}

export interface PipelineSummary {
  inputPath: string;
  wavPath: string;
  outputAssPath: string;
  outputSrtPath: string;
  outputRawJsonPath: string;
  model: string;
  alignerId: string;
  alignerApplied: boolean;
  rawSegmentCount: number;
  finalLineCount: number;
  audioDurationSec?: number;
  processTimeMs?: number;
  rtfx?: number;
  loadTimeMs?: number;
  videoWidth?: number;
  videoHeight?: number;
  crossLingualStats?: CrossLingualAlignStats;
  sceneSnapStats?: SceneSnapStats;
  totalElapsedMs: number;
}

export interface PipelineRunOutput {
  summary: PipelineSummary;
  segments: SubtitleSegment[];
}

export interface PipelineHooks {
  onProgress?: (event: ProgressEvent) => void;
  /** Optional hook run right before forced alignment (e.g. stagger GPU VRAM startup) */
  beforeAlign?: (alignerId: string) => Promise<{ endpointUrl?: string } | void>;
  signal?: AbortSignal;
}

export async function runPipeline(
  config: PipelineConfig,
  hooks: PipelineHooks = {},
): Promise<PipelineRunOutput> {
  const totalStart = performance.now();
  const emit = (event: ProgressEvent) => hooks.onProgress?.(event);

  if (!existsSync(config.inputPath)) {
    throw new Error(`找不到输入文件：${config.inputPath}`);
  }
  const useCloudAsr = Boolean(config.cloudAsr?.enabled && config.cloudAsr.apiKey.trim());
  const hasScript = Boolean(config.referenceText && config.referenceText.trim().length > 0);
  const hasExistingSegments = Boolean(config.existingSegments && config.existingSegments.length > 0);
  const resolvedCrossLingual =
    hasExistingSegments &&
    (config.alignMode === 'cross-lingual' ||
      (config.alignMode !== 'phonetic' &&
        isCrossLingualSubtitle(config.existingSegments!, config.language)));
  const skipAsrForAlign =
    !resolvedCrossLingual && (hasScript || hasExistingSegments) && config.alignerId !== 'passthrough';
  if (!useCloudAsr && !skipAsrForAlign && /[\\/]/.test(config.storage.speechBinPath) && !existsSync(config.storage.speechBinPath)) {
    throw new Error(`找不到 speech.exe：${config.storage.speechBinPath}`);
  }
  if (!existsSync(config.storage.cacheDir)) {
    mkdirSync(config.storage.cacheDir, { recursive: true });
  }

  emit({ stage: 'prepare', percent: 5, message: '正在检查对齐插件与运行环境…' });

  // Validate aligner plugin up front unless caller defers startup via beforeAlign
  const registry = createDefaultAlignerRegistry();
  const aligner = registry.require(config.alignerId);
  if (!aligner.supportedLanguages.includes(config.language)) {
    throw new Error(`对齐插件 "${aligner.id}" 不支持语言 "${config.language}"。`);
  }
  if (!hooks.beforeAlign) {
    const availability = await aligner.checkAvailable({
      modelDir: config.storage.modelDir,
      endpointUrl: config.alignerEndpointUrl,
      pluginPath: config.alignerPluginPath,
    });
    if (!availability.available) {
      throw new Error(`对齐插件 "${aligner.id}" 暂不可用：${availability.reason ?? '未配置'}`);
    }
  }

  // 1. Extract 16kHz mono 16-bit PCM WAV (skip FFmpeg only when input WAV already matches)
  const audioStreamIndex = Math.max(0, Math.floor(config.audioStreamIndex ?? 0));
  const baseName = path.basename(config.inputPath, path.extname(config.inputPath));
  const isWav = path.extname(config.inputPath).toLowerCase() === '.wav';
  const canUseWavDirectly = isWav && (await isStandard16kMonoPcmWav(config.inputPath));
  const wavPath = canUseWavDirectly
    ? config.inputPath
    : audioStreamIndex > 0
      ? path.join(config.storage.cacheDir, `${baseName}.a${audioStreamIndex}.wav`)
      : path.join(config.storage.cacheDir, isWav ? `${baseName}.16k.wav` : `${baseName}.wav`);

  if (!canUseWavDirectly) {
    if (config.reuseWav && existsSync(wavPath)) {
      emit({ stage: 'extract', percent: 20, message: '复用已提取的音频缓存…' });
    } else {
      emit({
        stage: 'extract',
        percent: 12,
        message: isWav
          ? '正在将非标准 WAV 转换为 16kHz 单声道 16-bit PCM…'
          : '正在通过 FFmpeg 提取 16kHz 单声道人声轨…',
      });
      await extractAudioWav(
        config.inputPath,
        wavPath,
        config.storage.ffmpegPath,
        hooks.signal,
        audioStreamIndex,
      );
      emit({ stage: 'extract', percent: 22, message: '音频提取完成' });
    }
  } else {
    emit({ stage: 'extract', percent: 22, message: '输入已为 16kHz 单声道 WAV，跳过转换' });
  }

  // Start video scene-change detection in parallel with ASR/alignment when enabled
  const scenePromise = config.sceneSnapEnabled
    ? detectSceneChanges(
        config.inputPath,
        config.storage.ffmpegPath,
        config.storage.cacheDir,
        hooks.signal,
      ).catch(() => ({ scenes: [] as number[], source: 'none' as const }))
    : null;

  // 2. Check cached speech spans when in cross-lingual mode
  let asrModelName = config.asrModelOverride ?? 'script-align';
  let asrSegments = [] as SubtitleSegment[];
  let asrStats: { audioDurationSec?: number; processTimeMs?: number; rtfx?: number; loadTimeMs?: number } = {};
  const outputRawJsonPath =
    config.outputRawJsonPath ?? path.join(config.storage.cacheDir, `${baseName}.asr.json`);

  let finalSegments: SubtitleSegment[];
  let alignerApplied = false;
  let rawSegmentCount = 0;
  let crossLingualStats: CrossLingualAlignStats | undefined;

  if (resolvedCrossLingual) {
    const spanCachePath = path.join(
      config.storage.cacheDir,
      `${baseName}.a${audioStreamIndex}.${config.language}.${aligner.id}.spans.json`,
    );
    const wavStat = await stat(wavPath);
    let refSegments: RefSpeechSegment[] | null = null;
    let spansHaveLeadApplied = false;
    if (existsSync(spanCachePath)) {
      try {
        const cached = JSON.parse(await readFile(spanCachePath, 'utf8')) as {
          wavSize?: number;
          wavMtimeMs?: number;
          model?: string;
          hasLeadApplied?: boolean;
          segments?: RefSpeechSegment[];
          spans?: RefSpeechSegment[];
        };
        const loadedList =
          Array.isArray(cached.segments) && cached.segments.length > 0
            ? cached.segments
            : Array.isArray(cached.spans) && cached.spans.length > 0
              ? cached.spans
              : null;
        if (
          cached.wavSize === wavStat.size &&
          Math.abs((cached.wavMtimeMs ?? 0) - wavStat.mtimeMs) < 1000 &&
          loadedList
        ) {
          refSegments = loadedList;
          spansHaveLeadApplied = Boolean(cached.hasLeadApplied);
          asrModelName = cached.model || asrModelName;
          alignerApplied = aligner.id !== 'passthrough';
          emit({
            stage: 'align',
            percent: 75,
            message: '复用已缓存的人声基准区间，正在执行跨语种精调轴…',
          });
        }
      } catch {
        refSegments = null;
      }
    }

    if (!refSegments) {
      const asrResult = useCloudAsr
        ? await runCloudAsr({
            wavPath,
            language: config.language,
            cloudAsr: config.cloudAsr!,
            storage: config.storage,
            prompt: config.prompt,
            signal: hooks.signal,
            onProgress: emit,
          })
        : await runSpeechCppAsr({
            wavPath,
            language: config.language,
            storage: config.storage,
            vad: config.vad,
            chunkingMode: config.chunkingMode,
            targetChunkSec: config.targetChunkSec,
            modelOverride: config.asrModelOverride,
            device: config.device,
            threads: config.threads,
            prompt: config.prompt,
            signal: hooks.signal,
            onStderrLine: (line) => console.log(`      [speech.cpp] ${line}`),
            onProgress: emit,
          });
      asrModelName = asrResult.model;
      asrSegments = asrResult.segments;
      asrStats = asrResult.stats;
      rawSegmentCount = asrSegments.length;

      ensureParentDir(outputRawJsonPath);
      await writeFile(outputRawJsonPath, JSON.stringify(asrResult.raw ?? asrResult, null, 2), 'utf8');

      let alignerEndpointUrl = config.alignerEndpointUrl;
      if (hooks.beforeAlign && aligner.id !== 'passthrough') {
        const hookRes = await hooks.beforeAlign(aligner.id);
        if (hookRes && hookRes.endpointUrl) {
          alignerEndpointUrl = hookRes.endpointUrl;
        }
        const availability = await aligner.checkAvailable({
          modelDir: config.storage.modelDir,
          endpointUrl: alignerEndpointUrl,
          pluginPath: config.alignerPluginPath,
        });
        if (!availability.available) {
          throw new Error(`对齐插件 "${aligner.id}" 暂不可用：${availability.reason ?? '未配置'}`);
        }
      }

      const splitForRef =
        aligner.id !== 'passthrough'
          ? splitSegmentsByTokens(asrSegments, config.language, config.postProcess)
          : asrSegments;
      emit({
        stage: 'align',
        percent: 82,
        message: `正在生成跨语种人声基准区间（${aligner.displayName}）…`,
      });
      const refAlignResult = await aligner.align(wavPath, splitForRef, {
        language: config.language,
        modelDir: config.storage.modelDir,
        cacheDir: config.storage.cacheDir,
        device: config.device,
        endpointUrl: alignerEndpointUrl,
        pluginPath: config.alignerPluginPath,
        signal: hooks.signal,
      });
      alignerApplied = refAlignResult.applied;

      if (refAlignResult.applied) {
        refSegments = refAlignResult.segments.map((s) => ({
          start: s.start,
          end: s.end,
          text: s.text,
        }));
        spansHaveLeadApplied = false;
      } else {
        const cal = MODEL_PASSTHROUGH_TIMING[asrModelName];
        const calLeadIn = (cal?.leadInMs ?? 0) / 1000;
        const calLeadOut = (cal?.leadOutMs ?? 0) / 1000;
        spansHaveLeadApplied = Boolean(cal);
        refSegments = splitSegmentsByTokens(refAlignResult.segments, config.language, config.postProcess).map(
          (s) => {
            const st = Math.max(0, s.start - calLeadIn);
            return { start: st, end: Math.max(st + 0.04, s.end + calLeadOut), text: s.text };
          },
        );
      }

      ensureParentDir(spanCachePath);
      await writeFile(
        spanCachePath,
        JSON.stringify(
          {
            wavSize: wavStat.size,
            wavMtimeMs: wavStat.mtimeMs,
            model: asrModelName,
            alignerId: aligner.id,
            hasLeadApplied: spansHaveLeadApplied,
            segments: refSegments,
            spans: refSegments.map(({ start, end }) => ({ start, end })),
          },
          null,
          2,
        ),
        'utf8',
      );
    }

    const crossPostProcess = spansHaveLeadApplied
      ? { ...config.postProcess, leadInMs: 0, leadOutMs: 0 }
      : config.postProcess;
    const refWithText = refSegments.filter((r): r is { start: number; end: number; text: string } =>
      Boolean(r.text && r.text.trim().length > 0),
    );
    const useSemanticLlm = Boolean(
      config.crossLingualUseLlm &&
        config.llm?.baseUrl.trim() &&
        config.llm?.apiKey.trim() &&
        config.llm?.model.trim() &&
        refWithText.length > 0,
    );

    if (useSemanticLlm) {
      const dpRes = computePiecewiseShifts(config.existingSegments!, refWithText);
      const shiftedSegments = config.existingSegments!.map((s, i) => {
        const st = Math.max(0, s.start + dpRes.shifts[i]);
        return { ...s, start: st, end: Math.max(st + 0.05, s.end + dpRes.shifts[i]) };
      });
      try {
        const mapRes = await runLlmCrossLingualMap({
          shiftedSegments,
          refSegments: refWithText,
          audioLanguage: config.language,
          llm: config.llm!,
          signal: hooks.signal,
          onProgress: emit,
        });
        const applied = applySemanticCrossLingualMapping(
          shiftedSegments,
          refWithText,
          mapRes.mapping,
          crossPostProcess,
          dpRes,
        );
        finalSegments = applied.segments;
        crossLingualStats = applied.stats;
      } catch (err) {
        if (hooks.signal?.aborted) throw err;
        emit({
          stage: 'align',
          percent: 90,
          message: '语义挂轴接口暂不可用，已自动回退为离线人声基准精调轴…',
        });
        const crossRes = alignCrossLingualSegments(
          config.existingSegments!,
          refSegments,
          crossPostProcess,
        );
        finalSegments = crossRes.segments;
        crossLingualStats = crossRes.stats;
      }
    } else {
      emit({
        stage: 'align',
        percent: 90,
        message: '正在按人声基准执行跨语种分段拉齐与逐句精修（保留原字幕文字）…',
      });
      const crossRes = alignCrossLingualSegments(
        config.existingSegments!,
        refSegments,
        crossPostProcess,
      );
      finalSegments = crossRes.segments;
      crossLingualStats = crossRes.stats;
    }
    if (rawSegmentCount === 0) rawSegmentCount = refSegments.length;
  } else {
    if (skipAsrForAlign) {
      if (hasExistingSegments) {
        asrModelName = 'subtitle-realign';
        asrSegments = config.existingSegments!.map((s) => ({ ...s }));
        emit({
          stage: 'asr',
          percent: 45,
          message: '跳过重新听写，直接按当前字幕精准重对齐…',
        });
      } else {
        asrModelName = 'script-align';
        emit({
          stage: 'asr',
          percent: 45,
          message: '已导入字幕，跳过语音听写，直接进入强制精对齐…',
        });
      }
    } else {
      const asrResult = useCloudAsr
        ? await runCloudAsr({
            wavPath,
            language: config.language,
            cloudAsr: config.cloudAsr!,
            storage: config.storage,
            prompt: config.prompt,
            signal: hooks.signal,
            onProgress: emit,
          })
        : await runSpeechCppAsr({
            wavPath,
            language: config.language,
            storage: config.storage,
            vad: config.vad,
            chunkingMode: config.chunkingMode,
            targetChunkSec: config.targetChunkSec,
            modelOverride: config.asrModelOverride,
            device: config.device,
            threads: config.threads,
            prompt: config.prompt,
            signal: hooks.signal,
            onStderrLine: (line) => console.log(`      [speech.cpp] ${line}`),
            onProgress: emit,
          });
      asrModelName = asrResult.model;
      asrSegments = asrResult.segments;
      asrStats = asrResult.stats;

      ensureParentDir(outputRawJsonPath);
      await writeFile(outputRawJsonPath, JSON.stringify(asrResult.raw ?? asrResult, null, 2), 'utf8');
    }
    rawSegmentCount = asrSegments.length;

    // 3. Run pluggable forced alignment (starting managed sidecar only AFTER ASR frees VRAM)
    let alignerEndpointUrl = config.alignerEndpointUrl;
    if (hooks.beforeAlign) {
      const hookRes = await hooks.beforeAlign(aligner.id);
      if (hookRes && hookRes.endpointUrl) {
        alignerEndpointUrl = hookRes.endpointUrl;
      }
      const availability = await aligner.checkAvailable({
        modelDir: config.storage.modelDir,
        endpointUrl: alignerEndpointUrl,
        pluginPath: config.alignerPluginPath,
      });
      if (!availability.available) {
        throw new Error(`对齐插件 "${aligner.id}" 暂不可用：${availability.reason ?? '未配置'}`);
      }
    }

    const segmentsForAlign =
      !skipAsrForAlign && aligner.id !== 'passthrough'
        ? splitSegmentsByTokens(asrSegments, config.language, config.postProcess)
        : asrSegments;
    emit({
      stage: 'align',
      percent: skipAsrForAlign ? 60 : 88,
      message: skipAsrForAlign
        ? `正在使用 ${aligner.displayName} 强制对齐字幕…`
        : `正在执行对齐模块：${aligner.displayName}`,
    });
    const alignResult = await aligner.align(wavPath, segmentsForAlign, {
      language: config.language,
      modelDir: config.storage.modelDir,
      cacheDir: config.storage.cacheDir,
      device: config.device,
      endpointUrl: alignerEndpointUrl,
      pluginPath: config.alignerPluginPath,
      referenceText: hasExistingSegments ? undefined : config.referenceText,
      preserveLineCount: Boolean(config.preserveLineCount),
      signal: hooks.signal,
    });
    alignerApplied = alignResult.applied;

    let alignedSegments = alignResult.segments;
    if (hasExistingSegments && alignedSegments.length === config.existingSegments!.length) {
      alignedSegments = alignedSegments.map((seg, idx) => {
        const orig = config.existingSegments![idx];
        return !seg.translation && orig?.translation
          ? { ...seg, translation: orig.translation }
          : seg;
      });
    }

    // 4. Post-process and export .ass / .srt
    emit({ stage: 'export', percent: 94, message: '正在优化断句、防重叠并生成 ASS / SRT…' });
    const effectivePostProcess = alignResult.applied
      ? config.postProcess
      : {
          ...config.postProcess,
          ...MODEL_PASSTHROUGH_TIMING[asrModelName],
        };
    finalSegments = postProcessSegments(
      alignedSegments,
      config.language,
      effectivePostProcess,
      Boolean(config.preserveLineCount),
    );
  }

  let sceneSnapStats: SceneSnapStats | undefined;
  if (scenePromise) {
    emit({ stage: 'export', percent: 95, message: '正在执行画面切镜吸附…' });
    const sceneRes = await scenePromise;
    if (sceneRes.scenes.length > 0) {
      const snapped = snapSegmentsToScenes(finalSegments, sceneRes.scenes);
      finalSegments = snapped.segments;
      sceneSnapStats = {
        sceneCount: sceneRes.scenes.length,
        source: sceneRes.source,
        snappedStarts: snapped.snappedStarts,
        snappedEnds: snapped.snappedEnds,
      };
    }
  }

  emit({ stage: 'export', percent: 97, message: '正在生成并导出 ASS / SRT…' });

  const outputAssPath = config.outputAssPath;
  const outputSrtPath =
    config.outputSrtPath ?? outputAssPath.replace(/\.ass$/i, '') + '.srt';

  const videoRes = await probeVideoResolution(config.inputPath, config.storage.ffmpegPath);
  const assContent = buildAssContent(finalSegments, {
    title: baseName,
    playResX: videoRes?.width,
    playResY: videoRes?.height,
    modelName: asrModelName,
    alignerId: aligner.id,
    emptyText: config.exportEmptyText,
  });
  const srtContent = buildSrtContent(finalSegments, {
    emptyText: config.exportEmptyText,
  });

  ensureParentDir(outputAssPath);
  ensureParentDir(outputSrtPath);
  await Promise.all([
    writeFile(outputAssPath, assContent, 'utf8'),
    writeFile(outputSrtPath, srtContent, 'utf8'),
  ]);

  const totalElapsedMs = Math.round(performance.now() - totalStart);
  const summary: PipelineSummary = {
    inputPath: config.inputPath,
    wavPath,
    outputAssPath,
    outputSrtPath,
    outputRawJsonPath,
    model: asrModelName,
    alignerId: aligner.id,
    alignerApplied,
    rawSegmentCount,
    finalLineCount: finalSegments.length,
    audioDurationSec: asrStats.audioDurationSec,
    processTimeMs: asrStats.processTimeMs,
    rtfx: asrStats.rtfx,
    loadTimeMs: asrStats.loadTimeMs,
    videoWidth: videoRes?.width,
    videoHeight: videoRes?.height,
    crossLingualStats,
    sceneSnapStats,
    totalElapsedMs,
  };

  const sceneNote = sceneSnapStats
    ? `，切镜吸附 ${sceneSnapStats.snappedStarts + sceneSnapStats.snappedEnds} 处`
    : '';
  emit({
    stage: 'done',
    percent: 100,
    message: crossLingualStats
      ? `跨语种精调轴完成！共 ${finalSegments.length} 行（${crossLingualStats.semanticMappedCount ? `语义匹配 ${crossLingualStats.semanticMappedCount} 行，` : ''}分段 ${crossLingualStats.splits} 处，精修 ${crossLingualStats.snappedCount} 行${sceneNote}，耗时 ${(totalElapsedMs / 1000).toFixed(1)} s）`
      : `打轴完成！共 ${finalSegments.length} 行（耗时 ${(totalElapsedMs / 1000).toFixed(1)} s${sceneNote}）`,
  });

  return { summary, segments: finalSegments };
}

// CLI entrypoint (works in both Bun and Node/tsx)
const isDirectRun =
  typeof process !== 'undefined' &&
  Array.isArray(process.argv) &&
  process.argv[1] &&
  path.resolve(process.argv[1]).endsWith(path.join('core', 'pipeline.ts'));

if (isDirectRun) {
  (async () => {
    const args = parseArgs(process.argv.slice(2));
    if (args.help || !args.input || !args.out) {
      console.log(
        [
          'Usage:',
          '  bun run core/pipeline.ts --input <video_or_wav> --out <out.ass> [options]',
          '',
          'Options:',
          '  --lang ja|en|zh|auto     Language routing mode (default: ja)',
          '  --model <name>           Override ASR model name (e.g. haas-ja-v1.5, reazonspeech-v2)',
          '  --chunking adaptive|vad  Chunking mode: adaptive (anime/BGM, default) or vad (clean speech)',
          '  --chunk-sec <N>          Target chunk duration in seconds for adaptive mode (default: 28)',
          '  --aligner <id>           passthrough | qwen3 | nyra (default: passthrough)',
          '  --model-dir <dir>        Model storage directory (default: ./models)',
          '  --cache-dir <dir>        Temp audio/cache directory (default: ./work)',
          '  --raw-json <path>        Where to save raw speech.cpp JSON',
          '  --srt <path>             Where to save companion .srt file',
          '  --reuse-wav              Reuse existing WAV in cacheDir',
          '  --device <name>          Override speech.cpp device (e.g. Vulkan0, CPU)',
          '  --list-aligners          List registered aligner plugins and exit',
        ].join('\n'),
      );
      if (args['list-aligners']) {
        const reg = createDefaultAlignerRegistry();
        for (const p of reg.list()) {
          console.log(`- ${p.id}: ${p.displayName} [${p.license}] external=${p.isExternalPlugin}`);
        }
        process.exit(0);
      }
      process.exit(args.help ? 0 : 1);
    }

    const language = String(args.lang ?? 'ja') as LanguageMode;
    if (!['ja', 'en', 'zh', 'auto'].includes(language)) {
      throw new Error(`Invalid --lang value "${language}". Expected ja, en, zh, or auto.`);
    }
    const chunkingMode = String(args.chunking ?? 'adaptive') as ChunkingMode;
    if (!['adaptive', 'vad'].includes(chunkingMode)) {
      throw new Error(`Invalid --chunking value "${chunkingMode}". Expected adaptive or vad.`);
    }
    const targetChunkSec = args['chunk-sec'] ? Number(args['chunk-sec']) : 28;
    if (!Number.isFinite(targetChunkSec) || targetChunkSec < 10) {
      throw new Error(`Invalid --chunk-sec value "${args['chunk-sec']}". Expected a number >= 10.`);
    }

    const config: PipelineConfig = {
      inputPath: String(args.input),
      language,
      chunkingMode,
      targetChunkSec,
      asrModelOverride: typeof args.model === 'string' ? args.model : undefined,
      outputAssPath: String(args.out),
      outputSrtPath: typeof args.srt === 'string' ? args.srt : undefined,
      outputRawJsonPath: typeof args['raw-json'] === 'string' ? args['raw-json'] : undefined,
      alignerId: String(args.aligner ?? 'passthrough'),
      device: typeof args.device === 'string' ? args.device : undefined,
      reuseWav: Boolean(args['reuse-wav']),
      storage: {
        ...DEFAULT_STORAGE_CONFIG,
        modelDir:
          typeof args['model-dir'] === 'string'
            ? args['model-dir']
            : DEFAULT_STORAGE_CONFIG.modelDir,
        cacheDir:
          typeof args['cache-dir'] === 'string'
            ? args['cache-dir']
            : DEFAULT_STORAGE_CONFIG.cacheDir,
      },
      vad: { ...DEFAULT_VAD_OPTIONS },
      postProcess: { ...DEFAULT_POST_PROCESS_OPTIONS },
    };

    const result = await runPipeline(config, {
      onProgress: (ev) => console.log(`[${ev.percent}%] ${ev.message}`),
    });
    console.log('=== PIPELINE SUMMARY ===');
    console.log(JSON.stringify(result.summary, null, 2));
  })().catch((err) => {
    console.error(err);
    process.exit(1);
  });
}
