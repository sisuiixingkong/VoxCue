import { Pause, Play, SkipBack, SkipForward, Volume1, Volume2, VolumeX } from 'lucide-react';
import { useEffect, useRef, useState } from 'react';
import type { SubtitleSegment } from '../../core/types';
import { buildMediaUrl, formatDisplayTime } from '../utils/time';

interface WaveformPlayerProps {
  wavPath: string;
  peaks: number[];
  durationSec: number;
  segments: SubtitleSegment[];
  activeIndex: number;
  audioRef: React.RefObject<HTMLAudioElement>;
  currentTime: number;
  isPlaying: boolean;
  resolvedTheme?: 'light' | 'dark';
  onSeek: (timeSec: number) => void;
  onTogglePlay: () => void;
  onJumpPrev: () => void;
  onJumpNext: () => void;
}

const VOLUME_STORAGE_KEY = 'autosub_player_volume';

function loadInitialVolume(): number {
  try {
    const raw = localStorage.getItem(VOLUME_STORAGE_KEY);
    if (raw === null) return 100;
    const parsed = Number(raw);
    if (!Number.isFinite(parsed)) return 100;
    return Math.max(0, Math.min(100, Math.round(parsed)));
  } catch {
    return 100;
  }
}

export default function WaveformPlayer({
  wavPath,
  peaks,
  durationSec,
  segments,
  activeIndex,
  audioRef,
  currentTime,
  isPlaying,
  resolvedTheme = 'dark',
  onSeek,
  onTogglePlay,
  onJumpPrev,
  onJumpNext,
}: WaveformPlayerProps) {
  const canvasRef = useRef<HTMLCanvasElement | null>(null);
  const wrapRef = useRef<HTMLDivElement | null>(null);
  const [rate, setRate] = useState(1);
  const [volume, setVolume] = useState<number>(loadInitialVolume);
  const [muted, setMuted] = useState(false);
  const lastVolumeRef = useRef<number>(volume > 0 ? volume : 80);
  const [dragging, setDragging] = useState(false);
  const [wrapSize, setWrapSize] = useState({ width: 0, height: 0 });

  const effectiveDuration = Math.max(durationSec, 0.01);

  useEffect(() => {
    const wrap = wrapRef.current;
    if (!wrap) return;
    const updateSize = () => {
      const nextW = wrap.clientWidth;
      const nextH = wrap.clientHeight;
      setWrapSize((prev) =>
        prev.width === nextW && prev.height === nextH ? prev : { width: nextW, height: nextH },
      );
    };
    updateSize();
    const ro = new ResizeObserver(updateSize);
    ro.observe(wrap);
    return () => ro.disconnect();
  }, []);

  useEffect(() => {
    if (audioRef.current) {
      audioRef.current.defaultPlaybackRate = rate;
      audioRef.current.playbackRate = rate;
    }
  }, [rate, wavPath, audioRef]);

  useEffect(() => {
    if (audioRef.current) {
      audioRef.current.muted = muted;
      audioRef.current.volume = muted ? 0 : Math.max(0, Math.min(1, volume / 100));
    }
    try {
      localStorage.setItem(VOLUME_STORAGE_KEY, String(volume));
    } catch {
      // ignore storage quota errors
    }
  }, [volume, muted, wavPath, audioRef]);

  const handleToggleMute = () => {
    if (muted || volume === 0) {
      const restore = lastVolumeRef.current > 0 ? lastVolumeRef.current : 80;
      setMuted(false);
      if (volume === 0) setVolume(restore);
    } else {
      lastVolumeRef.current = volume;
      setMuted(true);
    }
  };

  const handleVolumeChange = (next: number) => {
    const clamped = Math.max(0, Math.min(100, Math.round(next)));
    setVolume(clamped);
    if (clamped > 0) {
      lastVolumeRef.current = clamped;
      if (muted) setMuted(false);
    } else {
      setMuted(true);
    }
  };

  useEffect(() => {
    const canvas = canvasRef.current;
    const wrap = wrapRef.current;
    if (!canvas || !wrap) return;

    const dpr = window.devicePixelRatio || 1;
    const width = Math.max(100, wrap.clientWidth);
    const height = Math.max(60, wrap.clientHeight);
    if (canvas.width !== Math.round(width * dpr) || canvas.height !== Math.round(height * dpr)) {
      canvas.width = Math.round(width * dpr);
      canvas.height = Math.round(height * dpr);
    }

    const ctx = canvas.getContext('2d');
    if (!ctx) return;
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.clearRect(0, 0, width, height);

    const isLight = resolvedTheme === 'light';
    const rulerH = 20;
    const waveTop = rulerH;
    const waveH = Math.max(24, height - rulerH);
    const midY = waveTop + waveH / 2;

    // Top time ruler strip
    ctx.fillStyle = isLight ? 'rgba(15, 23, 42, 0.035)' : 'rgba(255, 255, 255, 0.025)';
    ctx.fillRect(0, 0, width, rulerH);
    ctx.fillStyle = isLight ? 'rgba(15, 23, 42, 0.1)' : 'rgba(255, 255, 255, 0.07)';
    ctx.fillRect(0, rulerH - 1, width, 1);

    const tickCandidates = [5, 10, 15, 30, 60, 120, 300, 600, 900];
    const targetTickPx = 92;
    const rawStepSec = (effectiveDuration * targetTickPx) / Math.max(1, width);
    const tickStepSec =
      tickCandidates.find((c) => c >= rawStepSec) ?? Math.ceil(rawStepSec / 600) * 600;

    ctx.font = '10px ui-monospace, "Cascadia Mono", Consolas, monospace';
    ctx.textBaseline = 'middle';
    const tickTextColor = isLight ? 'rgba(71, 85, 105, 0.85)' : 'rgba(148, 163, 184, 0.65)';
    const tickMarkColor = isLight ? 'rgba(15, 23, 42, 0.2)' : 'rgba(255, 255, 255, 0.14)';
    ctx.fillStyle = tickTextColor;
    for (let t = 0; t <= effectiveDuration; t += tickStepSec) {
      const x = (t / effectiveDuration) * width;
      ctx.fillStyle = tickMarkColor;
      ctx.fillRect(x, rulerH - 6, 1, 6);
      if (x < width - 38) {
        const mm = Math.floor(t / 60);
        const ss = Math.floor(t % 60);
        const label =
          mm >= 60
            ? `${Math.floor(mm / 60)}:${String(mm % 60).padStart(2, '0')}:${String(ss).padStart(2, '0')}`
            : `${String(mm).padStart(2, '0')}:${String(ss).padStart(2, '0')}`;
        ctx.fillStyle = tickTextColor;
        ctx.fillText(label, x + 4, rulerH / 2 - 1);
      }
    }

    // Draw subtitle region overlays + bottom cue bar strip
    for (let i = 0; i < segments.length; i++) {
      const s = segments[i];
      const x1 = (s.start / effectiveDuration) * width;
      const x2 = Math.max(x1 + 1.5, (s.end / effectiveDuration) * width);
      if (i === activeIndex) {
        ctx.fillStyle = isLight ? 'rgba(2, 132, 199, 0.16)' : 'rgba(56, 189, 248, 0.22)';
        ctx.fillRect(x1, waveTop, x2 - x1, waveH);
        ctx.fillStyle = isLight ? '#0284c7' : '#38bdf8';
        ctx.fillRect(x1, height - 3, x2 - x1, 3);
      } else {
        ctx.fillStyle = isLight ? 'rgba(37, 99, 235, 0.08)' : 'rgba(59, 130, 246, 0.08)';
        ctx.fillRect(x1, waveTop, x2 - x1, waveH);
        ctx.fillStyle = isLight ? 'rgba(37, 99, 235, 0.45)' : 'rgba(59, 130, 246, 0.45)';
        ctx.fillRect(x1, height - 2, x2 - x1, 2);
      }
    }

    // Center hairline
    ctx.fillStyle = isLight ? 'rgba(15, 23, 42, 0.1)' : 'rgba(255, 255, 255, 0.06)';
    ctx.fillRect(0, midY, width, 1);

    // Waveform bars with cyan-to-indigo gradient for played region
    if (peaks.length > 0) {
      const barCount = Math.min(peaks.length, Math.floor(width / 2.2));
      const step = peaks.length / barCount;
      const barWidth = width / barCount;
      const playX = (currentTime / effectiveDuration) * width;

      const playedGrad = ctx.createLinearGradient(0, waveTop, 0, height);
      if (isLight) {
        playedGrad.addColorStop(0, '#0284c7');
        playedGrad.addColorStop(0.5, '#2563eb');
        playedGrad.addColorStop(1, '#4f46e5');
      } else {
        playedGrad.addColorStop(0, '#38bdf8');
        playedGrad.addColorStop(0.5, '#60a5fa');
        playedGrad.addColorStop(1, '#6366f1');
      }
      const unplayedColor = isLight ? '#cbd5e1' : '#2c3446';

      for (let i = 0; i < barCount; i++) {
        const idx = Math.floor(i * step);
        const amp = peaks[idx] ?? 0;
        const barH = Math.max(2, amp * (waveH - 16));
        const x = i * barWidth;
        const y = midY - barH / 2;
        const w = Math.max(1.2, barWidth - 1);
        ctx.fillStyle = x <= playX ? playedGrad : unplayedColor;
        ctx.beginPath();
        if (typeof ctx.roundRect === 'function') {
          ctx.roundRect(x, y, w, barH, Math.min(1.5, w / 2));
        } else {
          ctx.rect(x, y, w, barH);
        }
        ctx.fill();
      }
    }

    // Playhead line with triangular top cap
    const headX = Math.max(0, Math.min(width, (currentTime / effectiveDuration) * width));
    ctx.fillStyle = '#f43f5e';
    ctx.fillRect(headX - 0.75, 0, 1.5, height);
    ctx.beginPath();
    ctx.moveTo(headX - 5, 0);
    ctx.lineTo(headX + 5, 0);
    ctx.lineTo(headX, 7);
    ctx.closePath();
    ctx.fill();
  }, [peaks, segments, activeIndex, currentTime, effectiveDuration, wrapSize, resolvedTheme]);

  const seekByClientX = (clientX: number) => {
    const wrap = wrapRef.current;
    if (!wrap) return;
    const rect = wrap.getBoundingClientRect();
    const ratio = Math.max(0, Math.min(1, (clientX - rect.left) / rect.width));
    onSeek(ratio * effectiveDuration);
  };

  const activeText = activeIndex >= 0 ? segments[activeIndex]?.text ?? '' : '';

  return (
    <div className="waveform-card">
      <audio
        ref={audioRef}
        src={buildMediaUrl(wavPath)}
        preload="metadata"
        onLoadedMetadata={(e) => {
          const el = e.currentTarget;
          el.defaultPlaybackRate = rate;
          el.playbackRate = rate;
          el.muted = muted;
          el.volume = muted ? 0 : Math.max(0, Math.min(1, volume / 100));
        }}
        style={{ display: 'none' }}
      />

      <div className="waveform-toolbar">
        <div className="transport">
          <button type="button" className="btn-icon" title="上一句" onClick={onJumpPrev}>
            <SkipBack size={16} />
          </button>
          <button
            type="button"
            className="play-btn"
            title={isPlaying ? '暂停（空格）' : '播放（空格）'}
            onClick={onTogglePlay}
          >
            {isPlaying ? <Pause size={16} /> : <Play size={16} style={{ marginLeft: 1 }} />}
          </button>
          <button type="button" className="btn-icon" title="下一句" onClick={onJumpNext}>
            <SkipForward size={16} />
          </button>
          <span className="timecode">
            {formatDisplayTime(currentTime)} / {formatDisplayTime(effectiveDuration)}
          </span>
        </div>

        <div
          style={{
            flex: 1,
            minWidth: 0,
            textAlign: 'center',
            color: activeText ? 'var(--text)' : 'var(--text-subtle)',
            fontSize: 13,
            overflow: 'hidden',
            textOverflow: 'ellipsis',
            whiteSpace: 'nowrap',
            padding: '0 8px',
          }}
          title={activeText}
        >
          {activeText || '点击波形或下方任意一句即可试听校轴'}
        </div>

        <div className="waveform-right-controls">
          <div className="volume-control">
            <button
              type="button"
              className="btn-icon"
              aria-label={muted || volume === 0 ? '取消静音' : '静音'}
              title={muted || volume === 0 ? '取消静音' : '静音'}
              onClick={handleToggleMute}
            >
              {muted || volume === 0 ? (
                <VolumeX size={16} />
              ) : volume < 50 ? (
                <Volume1 size={16} />
              ) : (
                <Volume2 size={16} />
              )}
            </button>
            <input
              type="range"
              className="volume-slider"
              min={0}
              max={100}
              step={1}
              value={muted ? 0 : volume}
              aria-label="试听音量"
              onChange={(e) => handleVolumeChange(Number(e.target.value))}
            />
            <span className="volume-pct">{muted ? 0 : volume}%</span>
          </div>

          <span className="toolbar-divider" aria-hidden="true" />

          <div style={{ display: 'flex', alignItems: 'center', gap: 6 }}>
            {[0.75, 1, 1.25].map((r) => (
              <button
                key={r}
                type="button"
                className={`seg-btn ${rate === r ? 'active' : ''}`}
                style={{ padding: '3px 8px', fontSize: 12 }}
                onClick={() => setRate(r)}
              >
                {r}x
              </button>
            ))}
          </div>
        </div>
      </div>

      <div
        ref={wrapRef}
        className="waveform-canvas-wrap"
        onPointerDown={(e) => {
          setDragging(true);
          (e.currentTarget as HTMLDivElement).setPointerCapture(e.pointerId);
          seekByClientX(e.clientX);
        }}
        onPointerMove={(e) => {
          if (dragging) seekByClientX(e.clientX);
        }}
        onPointerUp={() => setDragging(false)}
        onPointerCancel={() => setDragging(false)}
      >
        <canvas ref={canvasRef} />
      </div>
    </div>
  );
}
