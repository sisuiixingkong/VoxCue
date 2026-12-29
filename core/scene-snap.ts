import { spawn, spawnSync } from 'node:child_process';
import { existsSync, mkdirSync } from 'node:fs';
import { readFile, stat, writeFile } from 'node:fs/promises';
import path from 'node:path';
import { isAnnotationLine } from './cross-lingual-aligner';
import type { SubtitleSegment } from './types';

export interface SceneSnapOptions {
  /** Snap start forward to a scene cut occurring slightly after start (sec) */
  startBeforeSec: number;
  /** Snap start back to a scene cut occurring slightly before start (sec) */
  startAfterSec: number;
  /** Snap end forward to a scene cut occurring slightly after end (sec) */
  endBeforeSec: number;
  /** Snap end back to a scene cut occurring slightly before end (sec) */
  endAfterSec: number;
}

export const DEFAULT_SCENE_SNAP_OPTIONS: SceneSnapOptions = {
  startBeforeSec: 0.16,
  startAfterSec: 0.22,
  endBeforeSec: 0.28,
  endAfterSec: 0.22,
};

export interface SceneSnapStats {
  sceneCount: number;
  source: 'keyframes' | 'scdet' | 'cache' | 'none';
  snappedStarts: number;
  snappedEnds: number;
}

const AUDIO_ONLY_EXTS = new Set(['.wav', '.mp3', '.flac', '.m4a', '.ogg', '.aac', '.opus']);

function resolveFfprobePath(ffmpegPath: string): string {
  const dir = path.dirname(ffmpegPath);
  const base = path.basename(ffmpegPath);
  if (/ffmpeg/i.test(base)) {
    const candidate = path.join(dir, base.replace(/ffmpeg/i, 'ffprobe'));
    if (existsSync(candidate)) return candidate;
  }
  return 'ffprobe';
}

function killChildTree(pid?: number): void {
  if (!pid) return;
  if (process.platform === 'win32') {
    try {
      spawnSync('taskkill', ['/PID', String(pid), '/T', '/F'], {
        windowsHide: true,
        stdio: 'ignore',
      });
      return;
    } catch {
      // ignore
    }
  }
  try {
    process.kill(pid);
  } catch {
    // ignore
  }
}

function dedupeSortedTimes(rawTimes: number[], minGapSec = 0.15): number[] {
  const sorted = rawTimes
    .filter((t) => Number.isFinite(t) && t > 0.1)
    .sort((a, b) => a - b);
  const out: number[] = [];
  for (const t of sorted) {
    if (out.length === 0 || t - out[out.length - 1] >= minGapSec) {
      out.push(Number(t.toFixed(3)));
    }
  }
  return out;
}

function isSceneAdaptiveKeyframes(keyframes: number[]): boolean {
  if (keyframes.length < 20) return false;
  const buckets = new Map<number, number>();
  let totalIntervals = 0;
  for (let i = 0; i < keyframes.length - 1; i++) {
    const dt = keyframes[i + 1] - keyframes[i];
    if (dt <= 0) continue;
    const b = Math.round(dt * 20); // 50ms bucket
    buckets.set(b, (buckets.get(b) ?? 0) + 1);
    totalIntervals++;
  }
  if (totalIntervals === 0) return false;
  let maxCount = 0;
  for (const cnt of buckets.values()) {
    if (cnt > maxCount) maxCount = cnt;
  }
  return maxCount / totalIntervals < 0.45;
}

function probeKeyframes(
  ffprobePath: string,
  videoPath: string,
  signal?: AbortSignal,
): Promise<number[]> {
  return new Promise((resolve) => {
    if (signal?.aborted) {
      resolve([]);
      return;
    }
    const child = spawn(
      ffprobePath,
      ['-v', 'error', '-select_streams', 'v:0', '-show_entries', 'packet=pts_time,flags', '-of', 'csv=p=0', videoPath],
      { windowsHide: true, stdio: ['ignore', 'pipe', 'ignore'] },
    );
    const chunks: Buffer[] = [];
    let settled = false;
    const finish = (times: number[]) => {
      if (settled) return;
      settled = true;
      signal?.removeEventListener('abort', onAbort);
      resolve(times);
    };
    const onAbort = () => {
      killChildTree(child.pid);
      finish([]);
    };
    signal?.addEventListener('abort', onAbort, { once: true });
    child.stdout.on('data', (c: Buffer) => chunks.push(c));
    child.on('error', () => finish([]));
    child.on('close', (code) => {
      if (code !== 0 || signal?.aborted) {
        finish([]);
        return;
      }
      const text = Buffer.concat(chunks).toString('utf8');
      const times: number[] = [];
      for (const line of text.split(/\r?\n/)) {
        if (!line.includes(',K')) continue;
        const comma = line.indexOf(',');
        const pts = Number(comma >= 0 ? line.slice(0, comma) : line);
        if (Number.isFinite(pts) && pts > 0.1) times.push(pts);
      }
      finish(dedupeSortedTimes(times));
    });
  });
}

function runFfmpegScdet(
  ffmpegPath: string,
  videoPath: string,
  signal?: AbortSignal,
): Promise<number[]> {
  return new Promise((resolve) => {
    if (signal?.aborted) {
      resolve([]);
      return;
    }
    const child = spawn(
      ffmpegPath,
      [
        '-hide_banner',
        '-threads',
        '0',
        '-skip_frame',
        'noref',
        '-i',
        videoPath,
        '-an',
        '-sn',
        '-dn',
        '-vf',
        'scale=160:-2:flags=fast_bilinear,scdet=t=12',
        '-f',
        'null',
        '-',
      ],
      { windowsHide: true, stdio: ['ignore', 'ignore', 'pipe'] },
    );
    const times: number[] = [];
    let tail = '';
    let settled = false;
    const finish = (res: number[]) => {
      if (settled) return;
      settled = true;
      signal?.removeEventListener('abort', onAbort);
      resolve(res);
    };
    const onAbort = () => {
      killChildTree(child.pid);
      finish([]);
    };
    signal?.addEventListener('abort', onAbort, { once: true });

    const re = /lavfi\.scd\.time:\s*([0-9.]+)/g;
    child.stderr.on('data', (c: Buffer) => {
      const chunk = tail + c.toString('utf8');
      let m: RegExpExecArray | null;
      re.lastIndex = 0;
      while ((m = re.exec(chunk)) !== null) {
        const val = Number(m[1]);
        if (Number.isFinite(val) && val > 0.1) times.push(val);
      }
      const lastNl = Math.max(chunk.lastIndexOf('\n'), chunk.lastIndexOf('\r'));
      tail = lastNl >= 0 ? chunk.slice(lastNl + 1) : chunk.slice(-128);
    });
    child.on('error', () => finish([]));
    child.on('close', (code) => {
      if (code !== 0 || signal?.aborted) {
        finish([]);
        return;
      }
      finish(dedupeSortedTimes(times));
    });
  });
}

/**
 * Hybrid video scene-change detector:
 * 1. Instant container keyframe scan (~0.4s) for scene-adaptive encodes (BluRay / x264 / x265).
 * 2. Fast CPU `-skip_frame noref` scdet fallback (~20s / 24min) for fixed-GOP WEB-DL encodes.
 * Results are cached in `cacheDir/<basename>.scenes.json` keyed by size + mtime.
 */
export async function detectSceneChanges(
  videoPath: string,
  ffmpegPath: string,
  cacheDir: string,
  signal?: AbortSignal,
): Promise<{ scenes: number[]; source: 'keyframes' | 'scdet' | 'cache' | 'none' }> {
  const ext = path.extname(videoPath).toLowerCase();
  if (AUDIO_ONLY_EXTS.has(ext) || !existsSync(videoPath)) {
    return { scenes: [], source: 'none' };
  }

  const baseName = path.basename(videoPath, ext);
  const cachePath = path.join(cacheDir, `${baseName}.scenes.json`);
  const st = await stat(videoPath);

  if (existsSync(cachePath)) {
    try {
      const cached = JSON.parse(await readFile(cachePath, 'utf8')) as {
        videoSize?: number;
        videoMtimeMs?: number;
        scenes?: number[];
      };
      if (
        cached.videoSize === st.size &&
        Math.abs((cached.videoMtimeMs ?? 0) - st.mtimeMs) < 1000 &&
        Array.isArray(cached.scenes) &&
        cached.scenes.length > 0
      ) {
        return { scenes: cached.scenes, source: 'cache' };
      }
    } catch {
      // fall through and recompute
    }
  }

  const ffprobePath = resolveFfprobePath(ffmpegPath);
  const keyframes = await probeKeyframes(ffprobePath, videoPath, signal);
  if (signal?.aborted) return { scenes: [], source: 'none' };

  let scenes: number[];
  let source: 'keyframes' | 'scdet' | 'none';
  if (isSceneAdaptiveKeyframes(keyframes)) {
    scenes = keyframes;
    source = 'keyframes';
  } else {
    scenes = await runFfmpegScdet(ffmpegPath, videoPath, signal);
    source = scenes.length > 0 ? 'scdet' : 'none';
  }

  if (scenes.length > 0 && !signal?.aborted) {
    try {
      if (!existsSync(cacheDir)) mkdirSync(cacheDir, { recursive: true });
      await writeFile(
        cachePath,
        JSON.stringify(
          {
            videoSize: st.size,
            videoMtimeMs: st.mtimeMs,
            source,
            scenes,
          },
          null,
          2,
        ),
        'utf8',
      );
    } catch {
      // ignore cache write failure
    }
  }

  return { scenes, source };
}

function findNearestScene(scenes: number[], target: number): number | null {
  if (scenes.length === 0) return null;
  let lo = 0;
  let hi = scenes.length - 1;
  while (lo < hi) {
    const mid = (lo + hi) >>> 1;
    if (scenes[mid] < target) lo = mid + 1;
    else hi = mid;
  }
  const cand1 = scenes[lo];
  const cand2 = lo > 0 ? scenes[lo - 1] : null;
  if (cand2 === null) return cand1;
  return Math.abs(cand1 - target) <= Math.abs(target - cand2) ? cand1 : cand2;
}

/**
 * Snap subtitle start/end boundaries to nearby video scene cuts using asymmetric
 * Aegisub TPP-style tolerances while guarding against overlaps, squished lines,
 * and standalone bracketed screen-text annotations.
 */
export function snapSegmentsToScenes(
  segments: SubtitleSegment[],
  scenes: number[],
  opts: SceneSnapOptions = DEFAULT_SCENE_SNAP_OPTIONS,
): { segments: SubtitleSegment[]; snappedStarts: number; snappedEnds: number } {
  if (segments.length === 0 || scenes.length === 0) {
    return {
      segments: segments.map((s) => ({ ...s })),
      snappedStarts: 0,
      snappedEnds: 0,
    };
  }

  const out = segments.map((s) => ({ ...s }));
  const isAnn = out.map((s) => isAnnotationLine(s.text));
  let snappedStarts = 0;
  let snappedEnds = 0;

  for (let i = 0; i < out.length; i++) {
    if (isAnn[i]) continue;
    const seg = out[i];
    const origStart = seg.start;
    const origEnd = seg.end;
    const origDur = Math.max(0.04, origEnd - origStart);

    let prevEnd = 0;
    for (let p = i - 1; p >= 0; p--) {
      if (!isAnn[p]) {
        prevEnd = out[p].end;
        break;
      }
    }
    let nextStart = Infinity;
    for (let nx = i + 1; nx < out.length; nx++) {
      if (!isAnn[nx]) {
        nextStart = out[nx].start;
        break;
      }
    }

    let newStart = origStart;
    let newEnd = origEnd;

    const nearStart = findNearestScene(scenes, origStart);
    if (nearStart !== null) {
      const diff = nearStart - origStart;
      if (
        (diff >= 0 && diff <= opts.startBeforeSec) ||
        (diff < 0 && -diff <= opts.startAfterSec)
      ) {
        if (nearStart >= prevEnd && Math.abs(nearStart - origStart) >= 0.015) {
          newStart = nearStart;
        }
      }
    }

    const nearEnd = findNearestScene(scenes, origEnd);
    if (nearEnd !== null) {
      const diff = nearEnd - origEnd;
      if (
        (diff >= 0 && diff <= opts.endBeforeSec) ||
        (diff < 0 && -diff <= opts.endAfterSec)
      ) {
        if (nearEnd <= nextStart && Math.abs(nearEnd - origEnd) >= 0.015) {
          newEnd = nearEnd;
        }
      }
    }

    const minDur = Math.max(0.2, origDur * 0.55);
    if (newEnd - newStart < minDur) {
      // Revert end first if possible, otherwise revert both
      if (origEnd - newStart >= minDur && origEnd <= nextStart) {
        newEnd = origEnd;
      } else if (newEnd - origStart >= minDur && origStart >= prevEnd) {
        newStart = origStart;
      } else {
        newStart = origStart;
        newEnd = origEnd;
      }
    }

    if (newStart !== origStart) snappedStarts++;
    if (newEnd !== origEnd) snappedEnds++;

    seg.start = Math.max(0, Number(newStart.toFixed(3)));
    seg.end = Math.max(seg.start + 0.04, Number(newEnd.toFixed(3)));
  }

  // Final anti-overlap safety pass for non-annotation lines
  let lastNonAnnIdx = -1;
  for (let i = 0; i < out.length; i++) {
    if (isAnn[i]) continue;
    if (lastNonAnnIdx >= 0 && out[i].start < out[lastNonAnnIdx].end) {
      const prev = out[lastNonAnnIdx];
      const cur = out[i];
      prev.end = Math.max(prev.start + 0.04, cur.start);
    }
    lastNonAnnIdx = i;
  }

  return { segments: out, snappedStarts, snappedEnds };
}
