import {
  AlertCircle,
  CheckCircle2,
  Clock,
  Download,
  FileAudio,
  FileText,
  FolderOpen,
  HardDrive,
  Loader2,
  Play,
  Settings,
  SlidersHorizontal,
  Upload,
  Volume2,
  X,
} from 'lucide-react';
import { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import type { PipelineRunOutput } from '../core/pipeline';
import type {
  AppSettings,
  AudioTrackInfo,
  ChunkingMode,
  DeviceInfo,
  EngineInstallProgress,
  FunAsrStatus,
  LanguageMode,
  ManagedEngineId,
  ModelPullProgress,
  ProgressEvent,
  Qwen3SidecarStatus,
  SubtitleSegment,
} from '../core/types';
import { DEFAULT_APP_SETTINGS } from '../core/types';
import type { AlignerInfo } from '../electron/preload';
import ModelManagerDialog from './components/ModelManagerDialog';
import SettingsDialog from './components/SettingsDialog';
import SubtitleList from './components/SubtitleList';
import WaveformPlayer from './components/WaveformPlayer';
import { getBaseName } from './utils/time';

const MODEL_SHORT_LABELS: Record<string, string> = {
  'haas-ja-v1.5': 'Haas-ja v1.5',
  'haas-ja-v1.0-dialogue': 'Haas-ja v1.0-dialogue',
  'parakeet-tdt-0.6b-v3': 'Parakeet-TDT v3',
  'paraformer-zh': 'Paraformer-zh',
  'qwen3-asr-0.6b': 'Qwen3-ASR 0.6B',
};

const LANG_CODE_LABELS: Record<string, string> = {
  eng: '英语',
  en: '英语',
  jpn: '日语',
  ja: '日语',
  zho: '中文',
  chi: '中文',
  zh: '中文',
  cmn: '国语',
  yue: '粤语',
  kor: '韩语',
  ko: '韩语',
  fra: '法语',
  fre: '法语',
  fr: '法语',
  deu: '德语',
  ger: '德语',
  de: '德语',
  spa: '西班牙语',
  es: '西班牙语',
  rus: '俄语',
  ru: '俄语',
  ita: '意大利语',
  it: '意大利语',
  por: '葡萄牙语',
  pt: '葡萄牙语',
  und: '未知语言',
};

interface QueueItem {
  id: string;
  filePath: string;
  status: 'pending' | 'running' | 'done' | 'error';
  errorMsg?: string;
  audioTracks: AudioTrackInfo[];
  selectedAudioIndex: number;
  result?: PipelineRunOutput;
}

function findActiveSegmentIndex(segments: SubtitleSegment[], currentTime: number): number {
  let lo = 0;
  let hi = segments.length - 1;
  while (lo <= hi) {
    const mid = (lo + hi) >>> 1;
    if (segments[mid].start <= currentTime) {
      lo = mid + 1;
    } else {
      hi = mid - 1;
    }
  }
  if (hi >= 0 && currentTime <= segments[hi].end) return hi;
  if (hi - 1 >= 0 && currentTime >= segments[hi - 1].start && currentTime <= segments[hi - 1].end) {
    return hi - 1;
  }
  return -1;
}

function formatAudioTrackLabel(track: AudioTrackInfo): string {
  const langKey = (track.language ?? '').toLowerCase();
  const langLabel = langKey ? (LANG_CODE_LABELS[langKey] ?? track.language) : '';
  const chLabel =
    track.channels >= 8
      ? '7.1'
      : track.channels >= 6
        ? '5.1'
        : track.channels === 2
          ? '2.0'
          : track.channels === 1
            ? '1.0'
            : `${track.channels}ch`;
  const parts = [`轨 ${track.audioIndex + 1}`];
  if (langLabel) parts.push(langLabel);
  parts.push(`${chLabel} (${track.codec})`);
  if (track.title && track.title.trim()) parts.push(track.title.trim());
  return parts.join(' · ') + (track.isDefault ? ' [默认]' : '');
}

function VoxCueLogo({ size = 24 }: { size?: number }) {
  const id = size > 32 ? 'vc-grad-lg' : 'vc-grad-sm';
  return (
    <svg
      width={size}
      height={size}
      viewBox="0 0 40 40"
      fill="none"
      xmlns="http://www.w3.org/2000/svg"
      aria-hidden="true"
    >
      <defs>
        <linearGradient id={id} x1="4" y1="4" x2="36" y2="36" gradientUnits="userSpaceOnUse">
          <stop offset="0%" stopColor="#38bdf8" />
          <stop offset="100%" stopColor="#3b82f6" />
        </linearGradient>
      </defs>
      <rect width="40" height="40" rx="11" fill="#131926" stroke="rgba(56,189,248,0.28)" strokeWidth="1.2" />
      <rect x="8.5" y="15" width="3" height="10" rx="1.5" fill={`url(#${id})`} opacity="0.65" />
      <rect x="13.5" y="10" width="3" height="18" rx="1.5" fill={`url(#${id})`} />
      <rect x="18.5" y="13" width="3" height="12" rx="1.5" fill={`url(#${id})`} opacity="0.9" />
      <rect x="23.5" y="8" width="3" height="20" rx="1.5" fill={`url(#${id})`} />
      <rect x="28.5" y="15" width="3" height="10" rx="1.5" fill={`url(#${id})`} opacity="0.65" />
      <rect x="10" y="30" width="12" height="2.4" rx="1.2" fill="#f1f5f9" opacity="0.92" />
      <rect x="24" y="30" width="6" height="2.4" rx="1.2" fill="#38bdf8" opacity="0.85" />
    </svg>
  );
}

export default function App() {
  const [settings, setSettings] = useState<AppSettings>(DEFAULT_APP_SETTINGS);
  const [devices, setDevices] = useState<DeviceInfo[]>([]);
  const [aligners, setAligners] = useState<AlignerInfo[]>([]);
  const [qwen3Status, setQwen3Status] = useState<Qwen3SidecarStatus | null>(null);
  const [funasrStatus, setFunasrStatus] = useState<FunAsrStatus | null>(null);

  const [queue, setQueue] = useState<QueueItem[]>([]);
  const [activeQueueId, setActiveQueueId] = useState<string | null>(null);
  const [loadedQueueId, setLoadedQueueId] = useState<string | null>(null);
  const stageLoadSeqRef = useRef(0);
  const [batchProgressLabel, setBatchProgressLabel] = useState<string>('');
  const [scriptInfo, setScriptInfo] = useState<{
    filePath: string;
    text: string;
    lineCount: number;
  } | null>(null);
  const [language, setLanguage] = useState<LanguageMode>('ja');
  const [chunkingMode, setChunkingMode] = useState<ChunkingMode>('adaptive');
  const [dragging, setDragging] = useState(false);

  const [running, setRunning] = useState(false);
  const [progress, setProgress] = useState<ProgressEvent | null>(null);
  const [pullProgress, setPullProgress] = useState<Record<string, ModelPullProgress>>({});
  const [engineInstallProgress, setEngineInstallProgress] = useState<
    Partial<Record<ManagedEngineId, EngineInstallProgress>>
  >({});
  const [notice, setNotice] = useState<{ type: 'ok' | 'err'; text: string } | null>(null);

  const [wavPath, setWavPath] = useState<string>('');
  const [peaks, setPeaks] = useState<number[]>([]);
  const [durationSec, setDurationSec] = useState<number>(0);
  const [segments, setSegments] = useState<SubtitleSegment[]>([]);
  const [lastAssPath, setLastAssPath] = useState<string>('');
  const [lastModel, setLastModel] = useState<string>('');
  const [lastAlignerId, setLastAlignerId] = useState<string>('passthrough');
  const [lastVideoRes, setLastVideoRes] = useState<{ width?: number; height?: number }>({});

  const [modelsOpen, setModelsOpen] = useState(false);
  const [settingsOpen, setSettingsOpen] = useState(false);

  const audioRef = useRef<HTMLAudioElement | null>(null);
  const batchCancelRef = useRef(false);
  const [currentTime, setCurrentTime] = useState(0);
  const [isPlaying, setIsPlaying] = useState(false);

  const activeItem = useMemo(
    () => queue.find((item) => item.id === activeQueueId) ?? queue[0] ?? null,
    [queue, activeQueueId],
  );
  const inputPath = activeItem?.filePath ?? '';
  const doneCount = useMemo(
    () => queue.filter((item) => item.status === 'done').length,
    [queue],
  );

  const refreshAligners = useCallback(async () => {
    try {
      const [list, q3, fa] = await Promise.all([
        window.autosub.listAligners(),
        window.autosub.getQwen3Status(),
        window.autosub.getFunAsrStatus(),
      ]);
      setAligners(list);
      setQwen3Status(q3);
      setFunasrStatus(fa);
    } catch {
      // ignore on early load
    }
  }, []);

  useEffect(() => {
    (async () => {
      try {
        const [loadedSettings, devList] = await Promise.all([
          window.autosub.getSettings(),
          window.autosub.listDevices(),
        ]);
        setSettings(loadedSettings);
        setChunkingMode(loadedSettings.defaultChunking);
        setDevices(devList);
        await refreshAligners();
      } catch (err) {
        setNotice({ type: 'err', text: String(err instanceof Error ? err.message : err) });
      }
    })();

    const offPipe = window.autosub.onPipelineProgress((ev) => {
      setProgress(ev);
    });
    const offPull = window.autosub.onModelPullProgress((ev) => {
      setPullProgress((prev) => ({ ...prev, [ev.model]: ev }));
    });
    const offEngine = window.autosub.onEngineInstallProgress((ev) => {
      setEngineInstallProgress((prev) => ({ ...prev, [ev.engine]: ev }));
    });
    return () => {
      offPipe();
      offPull();
      offEngine();
    };
  }, [refreshAligners]);

  useEffect(() => {
    const audio = audioRef.current;
    if (!audio) return;
    const onTime = () => setCurrentTime(audio.currentTime);
    const onPlay = () => setIsPlaying(true);
    const onPause = () => setIsPlaying(false);
    const onEnded = () => setIsPlaying(false);
    const onMeta = () => {
      if (Number.isFinite(audio.duration) && audio.duration > 0) {
        setDurationSec(audio.duration);
      }
    };
    audio.addEventListener('timeupdate', onTime);
    audio.addEventListener('play', onPlay);
    audio.addEventListener('pause', onPause);
    audio.addEventListener('ended', onEnded);
    audio.addEventListener('loadedmetadata', onMeta);
    return () => {
      audio.removeEventListener('timeupdate', onTime);
      audio.removeEventListener('play', onPlay);
      audio.removeEventListener('pause', onPause);
      audio.removeEventListener('ended', onEnded);
      audio.removeEventListener('loadedmetadata', onMeta);
    };
  }, [wavPath]);

  useEffect(() => {
    const onKey = (e: KeyboardEvent) => {
      if (e.code !== 'Space') return;
      const tag = (e.target as HTMLElement | null)?.tagName;
      if (tag === 'INPUT' || tag === 'TEXTAREA' || tag === 'SELECT' || tag === 'BUTTON') return;
      if (!wavPath) return;
      e.preventDefault();
      const audio = audioRef.current;
      if (!audio) return;
      if (audio.paused) void audio.play();
      else audio.pause();
    };
    window.addEventListener('keydown', onKey);
    return () => window.removeEventListener('keydown', onKey);
  }, [wavPath]);

  const activeIndex = useMemo(
    () => findActiveSegmentIndex(segments, currentTime),
    [segments, currentTime],
  );

  const gpuDevice = useMemo(
    () =>
      devices.find((d) => d.type === 'gpu') ??
      devices.find((d) => d.type === 'igpu') ??
      devices[0],
    [devices],
  );

  const qwen3Ready = Boolean(qwen3Status?.installed || qwen3Status?.running);

  const activeComboText = useMemo(() => {
    const manualModel = settings.asrModelOverride?.trim() || '';
    const effectiveAligner =
      scriptInfo && settings.alignerId === 'passthrough' && qwen3Ready
        ? 'qwen3'
        : settings.alignerId;
    const asrId =
      manualModel ||
      (language === 'ja'
        ? 'haas-ja-v1.5'
        : language === 'en'
          ? 'parakeet-tdt-0.6b-v3'
          : 'qwen3-asr-0.6b');
    const asrLabel = MODEL_SHORT_LABELS[asrId] ?? asrId;

    if (scriptInfo && effectiveAligner === 'qwen3') {
      return '当前组合：已导入台本 + Qwen3 强制精对齐';
    }
    if (scriptInfo && effectiveAligner === 'nyra') {
      return '当前组合：已导入台本 + nyra 强制精对齐';
    }
    const prefix = manualModel ? `（手动指定）` : '';
    if (effectiveAligner === 'qwen3') {
      return `当前组合：${asrLabel} 听写${prefix} + Qwen3 精对齐`;
    }
    if (effectiveAligner === 'nyra') {
      return `当前组合：${asrLabel} 听写${prefix} + nyra 精对齐`;
    }
    return `当前组合：${asrLabel} 听写${prefix}（极速直通）`;
  }, [language, qwen3Ready, scriptInfo, settings.alignerId, settings.asrModelOverride]);

  const clearStage = () => {
    stageLoadSeqRef.current += 1;
    setLoadedQueueId(null);
    setSegments([]);
    setWavPath('');
    setPeaks([]);
    setDurationSec(0);
    setCurrentTime(0);
    setIsPlaying(false);
    setLastAssPath('');
    setLastModel('');
    setLastAlignerId('passthrough');
    setLastVideoRes({});
  };

  const applyResultToStage = async (result: PipelineRunOutput, queueItemId?: string) => {
    const seq = ++stageLoadSeqRef.current;
    setLoadedQueueId(queueItemId ?? null);
    setSegments(result.segments);
    setWavPath(result.summary.wavPath);
    setLastAssPath(result.summary.outputAssPath);
    setLastModel(result.summary.model);
    setLastAlignerId(result.summary.alignerId);
    setLastVideoRes({
      width: result.summary.videoWidth,
      height: result.summary.videoHeight,
    });
    setCurrentTime(0);
    const res = await window.autosub.getAudioPeaks(result.summary.wavPath, 1600);
    if (stageLoadSeqRef.current === seq) {
      setPeaks(res.peaks);
      setDurationSec(res.durationSec);
    }
  };

  const handleSaveSettings = async (next: AppSettings) => {
    const saved = await window.autosub.saveSettings(next);
    setSettings(saved);
    await refreshAligners();
  };

  const addMediaFiles = async (rawPaths: string[]) => {
    if (rawPaths.length === 0) return;
    const expanded = await window.autosub.expandMediaPaths(rawPaths);
    if (expanded.length === 0) {
      setNotice({ type: 'err', text: '未找到受支持的音视频文件。' });
      return;
    }

    const existingKeys = new Set(queue.map((item) => item.filePath.toLowerCase()));
    const newItems: QueueItem[] = [];
    for (const filePath of expanded) {
      const key = filePath.toLowerCase();
      if (existingKeys.has(key)) continue;
      existingKeys.add(key);
      newItems.push({
        id: `${Date.now()}_${Math.random().toString(36).slice(2, 8)}`,
        filePath,
        status: 'pending',
        audioTracks: [],
        selectedAudioIndex: 0,
      });
    }

    if (newItems.length === 0) {
      setNotice({ type: 'ok', text: '所选文件已在队列中。' });
      return;
    }

    const totalAfter = queue.length + newItems.length;
    setQueue((prev) => [...prev, ...newItems]);
    if (!activeQueueId || queue.length === 0) {
      setActiveQueueId(newItems[0].id);
      setLastVideoRes({});
    }
    if (totalAfter >= 2 && scriptInfo) {
      setScriptInfo(null);
      setNotice({ type: 'ok', text: '批量模式下已自动移除单集台本。' });
    } else {
      setNotice(null);
    }

    // Probe audio tracks asynchronously for each newly added file
    for (const item of newItems) {
      void window.autosub
        .probeAudioTracks(item.filePath)
        .then((tracks) => {
          const defTrack = tracks.find((t) => t.isDefault) ?? tracks[0];
          const defaultIdx = defTrack ? defTrack.audioIndex : 0;
          setQueue((prev) =>
            prev.map((q) =>
              q.id === item.id
                ? { ...q, audioTracks: tracks, selectedAudioIndex: defaultIdx }
                : q,
            ),
          );
        })
        .catch(() => {
          // ignore probe errors; fall back to track 0
        });
    }
  };

  const handlePickMedia = async () => {
    const picked = await window.autosub.pickMediaBatch();
    if (picked.length > 0) {
      await addMediaFiles(picked);
    }
  };

  const handlePickMediaFolder = async () => {
    const picked = await window.autosub.pickMediaFolder();
    if (picked.length > 0) {
      await addMediaFiles(picked);
    }
  };

  const handleRemoveQueueItem = (id: string) => {
    const remaining = queue.filter((item) => item.id !== id);
    setQueue(remaining);
    if (activeQueueId === id) {
      setActiveQueueId(remaining[0]?.id ?? null);
    }
    if (remaining.length === 0) {
      clearStage();
    } else if (loadedQueueId === id) {
      const fallback = remaining.find((item) => Boolean(item.result));
      if (fallback?.result) {
        void applyResultToStage(fallback.result, fallback.id);
      } else {
        clearStage();
      }
    }
  };

  const handleClearQueue = () => {
    if (running) return;
    setQueue([]);
    setActiveQueueId(null);
    setBatchProgressLabel('');
    clearStage();
  };

  const handleSelectQueueItem = (item: QueueItem) => {
    setActiveQueueId(item.id);
    if (item.result) {
      void applyResultToStage(item.result, item.id);
    }
  };

  const handleTrackChange = (id: string, audioIndex: number) => {
    setQueue((prev) =>
      prev.map((item) =>
        item.id === id ? { ...item, selectedAudioIndex: audioIndex } : item,
      ),
    );
  };

  const handlePickScript = async () => {
    if (queue.length >= 2) return;
    const picked = await window.autosub.pickScript();
    if (!picked) return;
    setScriptInfo(picked);
    setNotice(null);
    // Automatically switch to precision aligner when a script is imported
    if (qwen3Ready && settings.alignerId === 'passthrough') {
      await handleSaveSettings({ ...settings, alignerId: 'qwen3' });
    }
  };

  const handleDrop = (e: React.DragEvent) => {
    e.preventDefault();
    setDragging(false);
    const paths = Array.from(e.dataTransfer.files)
      .map((f) => window.autosub.getFilePath(f))
      .filter(Boolean);
    if (paths.length > 0) {
      void addMediaFiles(paths);
    }
  };

  const handleStart = async () => {
    if (queue.length === 0 || running) return;
    const hasPendingOrError = queue.some((i) => i.status === 'pending' || i.status === 'error');
    const targets =
      queue.length === 1
        ? [queue[0]]
        : hasPendingOrError
          ? queue.filter((i) => i.status === 'pending' || i.status === 'error')
          : queue;

    if (targets.length === 0) return;

    batchCancelRef.current = false;
    setRunning(true);
    setNotice(null);
    const isBatch = targets.length > 1;
    let okCount = 0;
    let failCount = 0;
    let cancelled = false;
    let lastErrorText = '';
    const effectiveAlignerId =
      queue.length === 1 && scriptInfo && settings.alignerId === 'passthrough' && qwen3Ready
        ? 'qwen3'
        : settings.alignerId;

    try {
      for (let i = 0; i < targets.length; i++) {
        if (batchCancelRef.current) {
          cancelled = true;
          break;
        }
        const item = targets[i];
        setActiveQueueId(item.id);
        setQueue((prev) =>
          prev.map((q) => (q.id === item.id ? { ...q, status: 'running', errorMsg: undefined } : q)),
        );
        if (isBatch) {
          setBatchProgressLabel(`[${i + 1}/${targets.length}] ${getBaseName(item.filePath)}`);
        } else {
          setBatchProgressLabel('');
        }
        setProgress({ stage: 'prepare', percent: 2, message: '正在启动任务…' });

        try {
          const result = await window.autosub.runPipeline({
            inputPath: item.filePath,
            language,
            chunkingMode,
            alignerId: effectiveAlignerId,
            referenceText: queue.length === 1 ? scriptInfo?.text : undefined,
            audioStreamIndex: item.selectedAudioIndex,
            saveNextToVideo: settings.saveNextToVideo,
            exportEmptyTiming: settings.exportEmptyTiming,
          });
          okCount++;
          setQueue((prev) =>
            prev.map((q) => (q.id === item.id ? { ...q, status: 'done', result } : q)),
          );
          await applyResultToStage(result, item.id);
        } catch (err) {
          const msg = err instanceof Error ? err.message : String(err);
          if (batchCancelRef.current || /已取消/.test(msg)) {
            cancelled = true;
            setQueue((prev) =>
              prev.map((q) => (q.id === item.id ? { ...q, status: 'pending' } : q)),
            );
            break;
          }
          failCount++;
          lastErrorText = msg;
          setQueue((prev) =>
            prev.map((q) => (q.id === item.id ? { ...q, status: 'error', errorMsg: msg } : q)),
          );
        }
      }

      await refreshAligners();
      if (cancelled) {
        setNotice({
          type: 'ok',
          text: isBatch ? `已取消批量任务（已完成 ${okCount} 个）` : '已取消打轴任务',
        });
        setProgress(null);
      } else if (isBatch) {
        const emptySuffix = settings.exportEmptyTiming ? '（纯空轴）' : '';
        setNotice({
          type: failCount > 0 ? 'err' : 'ok',
          text:
            failCount > 0
              ? `批量完成：成功 ${okCount} 个，失败 ${failCount} 个${emptySuffix}`
              : `批量完成！共 ${okCount} 个视频${emptySuffix}`,
        });
      } else if (failCount > 0) {
        setNotice({ type: 'err', text: lastErrorText || '打轴失败' });
        setProgress(null);
      } else {
        const finished = targets[0];
        const emptySuffix = settings.exportEmptyTiming ? ' · 已导出纯空轴' : '';
        setNotice({
          type: 'ok',
          text: `完成！${getBaseName(finished.filePath)}${emptySuffix}`,
        });
      }
    } finally {
      setBatchProgressLabel('');
      setRunning(false);
    }
  };

  const handleCancel = () => {
    batchCancelRef.current = true;
    void window.autosub.cancelPipeline();
  };

  const handleTogglePlay = () => {
    const audio = audioRef.current;
    if (!audio) return;
    if (audio.paused) void audio.play();
    else audio.pause();
  };

  const handleSeek = (timeSec: number) => {
    const audio = audioRef.current;
    if (!audio) return;
    audio.currentTime = Math.max(0, Math.min(durationSec || 999999, timeSec));
    setCurrentTime(audio.currentTime);
  };

  const handlePlaySegment = (index: number) => {
    const seg = segments[index];
    const audio = audioRef.current;
    if (!seg || !audio) return;
    audio.currentTime = seg.start;
    setCurrentTime(seg.start);
    void audio.play();
  };

  const handleJumpPrev = () => {
    if (segments.length === 0) return;
    handlePlaySegment(activeIndex > 0 ? activeIndex - 1 : 0);
  };

  const handleJumpNext = () => {
    if (segments.length === 0) return;
    const nextIdx =
      activeIndex >= 0
        ? Math.min(segments.length - 1, activeIndex + 1)
        : Math.max(0, segments.findIndex((s) => s.start > currentTime));
    handlePlaySegment(nextIdx);
  };

  const mutateSegments = (updater: (prev: SubtitleSegment[]) => SubtitleSegment[]) => {
    setSegments(updater);
    const targetQueueId = loadedQueueId ?? activeQueueId;
    if (targetQueueId) {
      setQueue((prev) =>
        prev.map((item) =>
          item.id === targetQueueId && item.result
            ? { ...item, result: { ...item.result, segments: updater(item.result.segments) } }
            : item,
        ),
      );
    }
  };

  const handleUpdateText = (index: number, text: string) => {
    mutateSegments((prev) => prev.map((s, i) => (i === index ? { ...s, text } : s)));
  };

  const handleNudgeTime = (index: number, field: 'start' | 'end', deltaSec: number) => {
    mutateSegments((prev) =>
      prev.map((s, i) => {
        if (i !== index) return s;
        if (field === 'start') {
          const nextStart = Math.max(
            0,
            Math.min(s.end - 0.05, Number((s.start + deltaSec).toFixed(3))),
          );
          return { ...s, start: nextStart };
        }
        const nextEnd = Math.max(s.start + 0.05, Number((s.end + deltaSec).toFixed(3)));
        return { ...s, end: nextEnd };
      }),
    );
  };

  const handleMergeNext = (index: number) => {
    mutateSegments((prev) => {
      if (index < 0 || index >= prev.length - 1) return prev;
      const cur = prev[index];
      const nxt = prev[index + 1];
      const sep = language === 'en' ? ' ' : '';
      const merged: SubtitleSegment = {
        ...cur,
        end: nxt.end,
        text: `${cur.text}${sep}${nxt.text}`.trim(),
      };
      return [...prev.slice(0, index), merged, ...prev.slice(index + 2)];
    });
  };

  const handleDelete = (index: number) => {
    mutateSegments((prev) => prev.filter((_, i) => i !== index));
  };

  const handleExport = async (ext: 'ass' | 'srt') => {
    if (segments.length === 0) return;
    const loadedItem = loadedQueueId
      ? queue.find((item) => item.id === loadedQueueId) ?? null
      : null;
    const exportSourcePath = loadedItem?.filePath ?? inputPath;
    const base = exportSourcePath
      ? getBaseName(exportSourcePath).replace(/\.[^.]+$/, '')
      : 'subtitle';
    const defaultName = lastAssPath
      ? lastAssPath.replace(/\.(ass|srt)$/i, `.${ext}`)
      : settings.saveNextToVideo && exportSourcePath
        ? exportSourcePath.replace(/\.[^.]+$/, `.${ext}`)
        : `${base}.${ext}`;
    const targetPath = await window.autosub.saveSubtitleDialog({ defaultName, ext });
    if (!targetPath) return;
    await window.autosub.exportSubtitle({
      segments,
      format: ext,
      targetPath,
      title: base,
      modelName: lastModel,
      alignerId: lastAlignerId,
      playResX: lastVideoRes.width,
      playResY: lastVideoRes.height,
      emptyText: settings.exportEmptyTiming,
    });
    if (ext === 'ass') setLastAssPath(targetPath);
    setNotice({
      type: 'ok',
      text: settings.exportEmptyTiming
        ? `已导出空轴：${getBaseName(targetPath)}`
        : `已导出：${getBaseName(targetPath)}`,
    });
  };

  return (
    <div className="app-shell">
      <header className="topbar">
        <div className="brand">
          <VoxCueLogo size={24} />
          <div className="brand-wordmark">
            <span className="brand-title">VoxCue</span>
            <span className="brand-divider" aria-hidden="true" />
            <span className="brand-sub">声轴</span>
          </div>
        </div>

        <div className="topbar-right">
          {gpuDevice && (
            <span
              className={`gpu-badge no-drag ${gpuDevice.type === 'cpu' ? 'cpu' : ''}`}
              title={`计算设备：${gpuDevice.label} (${gpuDevice.id})`}
            >
              <span className="status-dot" aria-hidden="true" />
              {gpuDevice.type === 'cpu'
                ? 'CPU 模式'
                : gpuDevice.label.replace('NVIDIA GeForce ', '')}
            </span>
          )}
          <button type="button" className="topbar-btn" onClick={() => setModelsOpen(true)}>
            <HardDrive size={14} /> 模型
          </button>
          <button type="button" className="topbar-btn" onClick={() => setSettingsOpen(true)}>
            <Settings size={14} /> 设置
          </button>
        </div>
      </header>

      <div className="main-layout">
        <aside className="sidebar scroller">
          <section className="rail-section">
            <div className="rail-head">
              <span className="rail-title">素材与队列</span>
              {queue.length > 0 && (
                <span className="tag" style={{ fontSize: 10.5 }}>
                  {queue.length === 1 ? '单文件' : `${doneCount}/${queue.length}`}
                </span>
              )}
            </div>

            <div
              className={`dropzone ${dragging ? 'dragging' : ''}`}
              role="button"
              tabIndex={0}
              onClick={() => void handlePickMedia()}
              onKeyDown={(e) => {
                if (e.key === 'Enter' || e.key === ' ') void handlePickMedia();
              }}
              onDragOver={(e) => {
                e.preventDefault();
                setDragging(true);
              }}
              onDragLeave={() => setDragging(false)}
              onDrop={handleDrop}
            >
              <Upload size={17} color="#38bdf8" />
              <div className="dropzone-title">添加视频或音频（支持多选）</div>
              <div className="dropzone-sub">MKV · MP4 · WAV · MP3 · FLAC</div>
            </div>

            <div className="step-actions-row">
              <button
                type="button"
                className="btn btn-ghost"
                disabled={running}
                onClick={() => void handlePickMediaFolder()}
              >
                <FolderOpen size={13} /> 整季文件夹
              </button>
              <button
                type="button"
                className="btn btn-ghost"
                disabled={running || queue.length >= 2}
                title={queue.length >= 2 ? '仅单集模式支持导入台本贴轴' : '导入已有台本一字不改贴轴'}
                onClick={() => void handlePickScript()}
              >
                <FileText size={13} /> 导入台本
              </button>
            </div>

            {queue.length === 1 && activeItem && (
              <div className="file-pill" title={activeItem.filePath}>
                <FileAudio size={14} color="#38bdf8" />
                <span className="file-pill-name">{getBaseName(activeItem.filePath)}</span>
                <button
                  type="button"
                  className="btn-icon"
                  title="移除文件"
                  disabled={running}
                  onClick={() => handleRemoveQueueItem(activeItem.id)}
                >
                  <X size={13} />
                </button>
              </div>
            )}

            {queue.length >= 2 && (
              <div className="queue-box">
                <div className="queue-header">
                  <span>
                    队列 {queue.length} 集 · 完成 {doneCount}
                  </span>
                  <button
                    type="button"
                    className="btn-icon"
                    style={{ fontSize: 11.5, padding: '2px 6px' }}
                    disabled={running}
                    onClick={handleClearQueue}
                  >
                    清空
                  </button>
                </div>
                <div className="queue-list scroller">
                  {queue.map((item) => {
                    const isSelected = activeItem?.id === item.id;
                    return (
                      <div
                        key={item.id}
                        className={`queue-item ${isSelected ? 'active' : ''} ${item.status}`}
                        title={item.errorMsg ? `${item.filePath}\n错误：${item.errorMsg}` : item.filePath}
                        onClick={() => handleSelectQueueItem(item)}
                      >
                        <span className={`queue-status ${item.status}`}>
                          {item.status === 'done' && <CheckCircle2 size={13} />}
                          {item.status === 'running' && <Loader2 size={13} className="spin" />}
                          {item.status === 'error' && <AlertCircle size={13} />}
                          {item.status === 'pending' && <Clock size={13} />}
                        </span>
                        <span className="queue-name">{getBaseName(item.filePath)}</span>
                        <button
                          type="button"
                          className="btn-icon"
                          title="移出队列"
                          disabled={running}
                          onClick={(e) => {
                            e.stopPropagation();
                            handleRemoveQueueItem(item.id);
                          }}
                        >
                          <X size={12} />
                        </button>
                      </div>
                    );
                  })}
                </div>
              </div>
            )}

            {activeItem && activeItem.audioTracks.length >= 2 && (
              <div className="field">
                <label className="field-label" htmlFor="audio-track-select">
                  <span style={{ display: 'inline-flex', alignItems: 'center', gap: 5 }}>
                    <Volume2 size={13} color="#38bdf8" />
                    选择音轨（共 {activeItem.audioTracks.length} 条）
                  </span>
                </label>
                <select
                  id="audio-track-select"
                  className="select-input"
                  value={activeItem.selectedAudioIndex}
                  disabled={running}
                  onChange={(e) => handleTrackChange(activeItem.id, Number(e.target.value))}
                >
                  {activeItem.audioTracks.map((track) => (
                    <option key={track.audioIndex} value={track.audioIndex}>
                      {formatAudioTrackLabel(track)}
                    </option>
                  ))}
                </select>
              </div>
            )}

            {scriptInfo && (
              <div className="file-pill" title={scriptInfo.filePath}>
                <FileText size={14} color="#10b981" />
                <span className="file-pill-name">
                  台本：{getBaseName(scriptInfo.filePath)}（{scriptInfo.lineCount} 行）
                </span>
                <button
                  type="button"
                  className="btn-icon"
                  title="移除台本"
                  onClick={() => setScriptInfo(null)}
                >
                  <X size={13} />
                </button>
              </div>
            )}
          </section>

          <section className="rail-section">
            <div className="rail-head">
              <span className="rail-title">识别与精度</span>
              <SlidersHorizontal size={13} color="#64748b" />
            </div>

            <div className="field">
              <span className="field-label">对白语言</span>
              <div className="segmented four">
                {(
                  [
                    ['ja', '日语'],
                    ['en', '英语'],
                    ['zh', '中文'],
                    ['auto', '混说'],
                  ] as const
                ).map(([code, label]) => (
                  <button
                    key={code}
                    type="button"
                    className={`seg-btn ${language === code ? 'active' : ''}`}
                    onClick={() => setLanguage(code)}
                  >
                    {label}
                  </button>
                ))}
              </div>
            </div>

            <div className="field">
              <span className="field-label">音频场景</span>
              <div className="segmented two">
                <button
                  type="button"
                  className={`seg-btn ${chunkingMode === 'adaptive' ? 'active' : ''}`}
                  onClick={() => setChunkingMode('adaptive')}
                >
                  动漫 / 影视
                </button>
                <button
                  type="button"
                  className={`seg-btn ${chunkingMode === 'vad' ? 'active' : ''}`}
                  onClick={() => setChunkingMode('vad')}
                >
                  播客 / 纯人声
                </button>
              </div>
            </div>

            <div className="field">
              <span className="field-label">
                <span>时间轴精度</span>
                {qwen3Ready && <span className="tag ok" style={{ fontSize: 10 }}>精轴就绪</span>}
              </span>
              <div className="segmented two">
                <button
                  type="button"
                  className={`seg-btn ${settings.alignerId === 'passthrough' ? 'active' : ''}`}
                  onClick={() => void handleSaveSettings({ ...settings, alignerId: 'passthrough' })}
                >
                  极速模式
                </button>
                <button
                  type="button"
                  className={`seg-btn ${settings.alignerId === 'qwen3' ? 'active' : ''}`}
                  disabled={!qwen3Ready}
                  title={qwen3Ready ? '使用 Qwen3-ForcedAligner 自动启停精对齐' : '精轴引擎尚未安装'}
                  onClick={() => void handleSaveSettings({ ...settings, alignerId: 'qwen3' })}
                >
                  高精度对齐
                </button>
              </div>
              {settings.alignerId === 'nyra' ? (
                <span className="field-hint warn">{activeComboText}</span>
              ) : (
                <span className={`field-hint ${settings.asrModelOverride ? 'warn' : settings.alignerId === 'qwen3' ? 'ok' : ''}`}>
                  {activeComboText}
                </span>
              )}
            </div>
          </section>

          <section className="rail-section">
            <div className="rail-head">
              <span className="rail-title">输出与执行</span>
            </div>

            <div className="option-checks">
              <label className="check-row">
                <input
                  type="checkbox"
                  checked={settings.saveNextToVideo}
                  onChange={(e) =>
                    void handleSaveSettings({ ...settings, saveNextToVideo: e.target.checked })
                  }
                />
                <span>保存到视频同目录（同名）</span>
              </label>
              <label className="check-row">
                <input
                  type="checkbox"
                  checked={settings.exportEmptyTiming}
                  onChange={(e) =>
                    void handleSaveSettings({ ...settings, exportEmptyTiming: e.target.checked })
                  }
                />
                <span>导出纯空轴（仅时间无文字）</span>
              </label>
            </div>

            <button
              type="button"
              className="btn btn-primary"
              disabled={queue.length === 0 || running}
              onClick={() => void handleStart()}
            >
              {running ? (
                <Loader2 size={15} className="spin" />
              ) : (
                <Play size={14} fill="currentColor" />
              )}
              {running
                ? batchProgressLabel
                  ? '批量打轴中…'
                  : '正在处理…'
                : queue.length >= 2
                  ? `开始批量打轴（${queue.length} 集）`
                  : scriptInfo
                    ? '按台本精对齐'
                    : '开始生成时间轴'}
            </button>

            {running && (
              <div className="progress-box">
                <progress
                  className="app-progress"
                  value={progress && progress.percent > 0 ? progress.percent : undefined}
                  max={100}
                  aria-label="打轴进度"
                />
                <div className="progress-meta" role="status" aria-live="polite">
                  <span className="progress-msg">
                    {batchProgressLabel ? `${batchProgressLabel} · ` : ''}
                    {progress?.message ?? '处理中…'}
                  </span>
                  <button
                    type="button"
                    className="btn-icon"
                    style={{ fontSize: 12, color: 'var(--danger)' }}
                    onClick={handleCancel}
                  >
                    取消
                  </button>
                </div>
              </div>
            )}

            {notice && (
              <div className={`toast-banner ${notice.type === 'err' ? 'error' : 'success'}`}>
                {notice.text}
              </div>
            )}

            <div className="export-grid">
              <button
                type="button"
                className="btn"
                disabled={segments.length === 0}
                onClick={() => void handleExport('ass')}
              >
                <Download size={13} /> {settings.exportEmptyTiming ? '导出空轴 .ass' : '导出 .ass'}
              </button>
              <button
                type="button"
                className="btn"
                disabled={segments.length === 0}
                onClick={() => void handleExport('srt')}
              >
                <Download size={13} /> {settings.exportEmptyTiming ? '导出空轴 .srt' : '导出 .srt'}
              </button>
            </div>

            {lastAssPath && (
              <button
                type="button"
                className="btn btn-ghost"
                onClick={() => void window.autosub.showInFolder(lastAssPath)}
              >
                <FolderOpen size={13} /> 在文件夹中定位字幕
              </button>
            )}
          </section>
        </aside>

        <main className="stage">
          {segments.length === 0 || !wavPath ? (
            <div
              className={`empty-stage ${dragging ? 'dragging' : ''}`}
              onDragOver={(e) => {
                e.preventDefault();
                setDragging(true);
              }}
              onDragLeave={() => setDragging(false)}
              onDrop={handleDrop}
            >
              <VoxCueLogo size={60} />
              <h2 className="empty-title">拖入视频或整季文件夹，开始打轴</h2>
              <p className="empty-desc">
                本地高速识别与精修时间轴 · 支持中 / 英 / 日及导入台本贴轴
              </p>
              <div className="empty-cta-row">
                <button
                  type="button"
                  className="btn btn-primary"
                  style={{ padding: '9px 18px' }}
                  onClick={() => void handlePickMedia()}
                >
                  <Upload size={14} /> 选择视频文件
                </button>
                <button
                  type="button"
                  className="btn"
                  style={{ padding: '9px 16px' }}
                  onClick={() => void handlePickMediaFolder()}
                >
                  <FolderOpen size={14} /> 导入整季文件夹
                </button>
              </div>
              <div className="empty-formats">
                <span className="format-pill">MKV</span>
                <span className="format-pill">MP4</span>
                <span className="format-pill">WAV</span>
                <span className="format-pill">MP3</span>
                <span className="format-pill">FLAC</span>
                <span className="format-pill">ASS / SRT 输出</span>
              </div>
            </div>
          ) : (
            <>
              <WaveformPlayer
                wavPath={wavPath}
                peaks={peaks}
                durationSec={durationSec}
                segments={segments}
                activeIndex={activeIndex}
                audioRef={audioRef}
                currentTime={currentTime}
                isPlaying={isPlaying}
                onSeek={handleSeek}
                onTogglePlay={handleTogglePlay}
                onJumpPrev={handleJumpPrev}
                onJumpNext={handleJumpNext}
              />

              <SubtitleList
                segments={segments}
                activeIndex={activeIndex}
                modelName={lastModel}
                alignerId={lastAlignerId}
                onPlaySegment={handlePlaySegment}
                onUpdateText={handleUpdateText}
                onNudgeTime={handleNudgeTime}
                onMergeNext={handleMergeNext}
                onDelete={handleDelete}
              />
            </>
          )}
        </main>
      </div>

      <ModelManagerDialog
        open={modelsOpen}
        settings={settings}
        qwen3Status={qwen3Status}
        funasrStatus={funasrStatus}
        onClose={() => setModelsOpen(false)}
        onSettingsChange={handleSaveSettings}
        onEnginesChanged={refreshAligners}
        pullProgress={pullProgress}
        engineInstallProgress={engineInstallProgress}
      />

      <SettingsDialog
        open={settingsOpen}
        settings={settings}
        aligners={aligners}
        qwen3Status={qwen3Status}
        funasrStatus={funasrStatus}
        onClose={() => setSettingsOpen(false)}
        onSave={handleSaveSettings}
      />
    </div>
  );
}
