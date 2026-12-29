import type { LanguageMode, PostProcessOptions, SubtitleSegment } from './types';

export interface SpeechSpan {
  start: number;
  end: number;
}

export interface RefSpeechSegment extends SpeechSpan {
  text?: string;
}

export interface CrossLingualAlignStats {
  splits: number;
  snappedCount: number;
  semanticMappedCount?: number;
  uniqueShiftsSec: number[];
  medianShiftMs: number;
}

const OPEN_BRACKETS = new Set(['(', '（', '[', '【']);
const CLOSE_BRACKETS = new Set([')', '）', ']', '】']);
const KANA_RE = /[\u3040-\u30ff]/;
const HANZI_RE = /[\u4e00-\u9fff]/;

/**
 * Detect standalone screen-text annotations composed entirely of one or more
 * (possibly nested) bracketed groups, such as `(余额：3811600日元)` or
 * `(本作品純屬虛構) (FX(外匯保證金交易) ...)`, which have no spoken audio.
 */
export function isAnnotationLine(text: string): boolean {
  const t = text.trim();
  if (!t) return false;
  let depth = 0;
  let sawBracket = false;
  for (const ch of t) {
    if (OPEN_BRACKETS.has(ch)) {
      depth++;
      sawBracket = true;
    } else if (CLOSE_BRACKETS.has(ch)) {
      depth--;
      if (depth < 0) return false;
    } else if (depth === 0 && !/\s/.test(ch)) {
      return false;
    }
  }
  return sawBracket && depth === 0;
}

/**
 * Heuristic check for whether loaded subtitle text is written in a different
 * language from the audio track (e.g. pure Chinese official subtitle for a
 * Japanese anime), where phonetic forced alignment cannot match speech sounds.
 */
export function isCrossLingualSubtitle(
  segments: SubtitleSegment[],
  audioLang: LanguageMode,
): boolean {
  if (segments.length === 0 || audioLang === 'auto') return false;

  const sample: string[] = [];
  const step = Math.max(1, Math.floor(segments.length / 60));
  for (let i = 0; i < segments.length && sample.length < 60; i += step) {
    const t = segments[i].text.trim();
    if (!t || isAnnotationLine(t)) continue;
    sample.push(t);
  }
  if (sample.length < 3) return false;

  let kanaLines = 0;
  let hanziLines = 0;
  let latinLines = 0;

  for (const line of sample) {
    if (KANA_RE.test(line)) kanaLines++;
    if (HANZI_RE.test(line)) hanziLines++;
    const compact = line.replace(/[\s\u3000、。！？!?…，,.;:：；「」『』（）()\[\]"'“”‘’\-—~・·]/g, '');
    if (compact.length > 0) {
      const latinMatches = compact.match(/[A-Za-z]/g);
      const latinCount = latinMatches ? latinMatches.length : 0;
      if (latinCount / compact.length >= 0.5) latinLines++;
    }
  }

  const n = sample.length;
  const kanaRatio = kanaLines / n;
  const hanziRatio = hanziLines / n;
  const latinRatio = latinLines / n;

  if (audioLang === 'ja') {
    return kanaRatio < 0.12 && (hanziRatio >= 0.45 || latinRatio >= 0.5);
  }
  if (audioLang === 'en') {
    return latinRatio < 0.2 && (hanziRatio >= 0.45 || kanaRatio >= 0.25);
  }
  if (audioLang === 'zh') {
    return hanziRatio < 0.2 && (latinRatio >= 0.5 || kanaRatio >= 0.25);
  }
  return false;
}

function mergeRefSpans(rawRefSpans: SpeechSpan[]): SpeechSpan[] {
  const sorted = rawRefSpans
    .filter((r) => Number.isFinite(r.start) && Number.isFinite(r.end) && r.end > r.start)
    .map((r) => ({ start: Math.max(0, r.start), end: Math.max(r.start, r.end) }))
    .sort((a, b) => a.start - b.start || a.end - b.end);

  const merged: SpeechSpan[] = [];
  for (const r of sorted) {
    if (merged.length > 0 && r.start - merged[merged.length - 1].end < 0.12) {
      merged[merged.length - 1].end = Math.max(merged[merged.length - 1].end, r.end);
    } else {
      merged.push({ start: r.start, end: r.end });
    }
  }
  return merged;
}

/**
 * Pure offline cross-lingual timing aligner ("official subtitle fixer").
 * Stage 1: Build a 50ms binary speech mask + prefix sum from acoustic reference spans.
 * Stage 2: alass-style piecewise Viterbi DP with split penalty to fix global and mid-episode offsets.
 * Stage 3: Per-line boundary snapping to real speech onset/offset with safe guards for annotations
 *          and merged/unmatched lines. Never modifies a single character of subtitle text.
 */
export interface PiecewiseShiftResult {
  shifts: Float64Array;
  splits: number;
  uniqueShiftsSec: number[];
  medianShiftMs: number;
  refs: SpeechSpan[];
}

/**
 * Stage 1 + Stage 2: Build a 50ms binary speech mask + prefix sum and solve
 * alass-style piecewise Viterbi DP with uniform split penalty.
 */
export function computePiecewiseShifts(
  inputSegments: SubtitleSegment[],
  rawRefSpans: SpeechSpan[],
): PiecewiseShiftResult {
  const n = inputSegments.length;
  const refs = mergeRefSpans(rawRefSpans);
  if (n === 0 || refs.length === 0) {
    return {
      shifts: new Float64Array(n),
      splits: 0,
      uniqueShiftsSec: [0],
      medianShiftMs: 0,
      refs,
    };
  }

  // Stage 1: 50ms binary speech mask + prefix sum
  const maxRefEnd = refs[refs.length - 1].end;
  const maxSubEnd = inputSegments.reduce((m, s) => Math.max(m, s.end), 0);
  const maxTime = Math.max(maxRefEnd, maxSubEnd) + 70;
  const DT = 0.05;
  const nBins = Math.ceil(maxTime / DT) + 2;
  const refMask = new Uint8Array(nBins);
  for (const r of refs) {
    const a = Math.max(0, Math.floor((r.start - 0.05) / DT));
    const b = Math.min(nBins - 1, Math.ceil((r.end + 0.05) / DT));
    for (let t = a; t <= b; t++) refMask[t] = 1;
  }
  const refPrefix = new Int32Array(nBins + 1);
  for (let t = 0; t < nBins; t++) refPrefix[t + 1] = refPrefix[t] + refMask[t];

  const isAnn = inputSegments.map((s) => isAnnotationLine(s.text));

  const scoreWindow = (items: SubtitleSegment[], annFlags: boolean[], delta: number): number => {
    let score = 0;
    for (let i = 0; i < items.length; i++) {
      if (annFlags[i]) continue;
      const s = items[i];
      const a = Math.max(0, Math.min(nBins, Math.round((s.start + delta) / DT)));
      const b = Math.max(a, Math.min(nBins, Math.round((s.end + delta) / DT)));
      const len = Math.min(80, b - a);
      const ov = Math.min(len, refPrefix[b] - refPrefix[a]);
      score += 2.0 * ov - 0.85 * len;
    }
    return score - 0.05 * Math.abs(delta);
  };

  // Stage 2: Candidate offset discovery (whole episode + 4 quarters)
  const windows: Array<{ items: SubtitleSegment[]; annFlags: boolean[] }> = [
    { items: inputSegments, annFlags: isAnn },
  ];
  const qSize = Math.max(10, Math.floor(n / 4));
  for (let q = 0; q < 4; q++) {
    const start = q * qSize;
    const end = q === 3 ? n : Math.min(n, (q + 1) * qSize);
    if (end - start >= 5) {
      windows.push({
        items: inputSegments.slice(start, end),
        annFlags: isAnn.slice(start, end),
      });
    }
  }

  const candSet: number[] = [0.0];
  for (const win of windows) {
    const scored: Array<{ d: number; sc: number }> = [];
    for (let d = -60; d <= 60; d = Number((d + 0.15).toFixed(2))) {
      scored.push({ d, sc: scoreWindow(win.items, win.annFlags, d) });
    }
    scored.sort((a, b) => b.sc - a.sc);
    let added = 0;
    for (const item of scored) {
      if (added >= 4) break;
      if (candSet.every((c) => Math.abs(c - item.d) > 0.35)) {
        let bestD = item.d;
        let bestSc = item.sc;
        for (let dd = -0.15; dd <= 0.15; dd = Number((dd + 0.05).toFixed(2))) {
          const td = Number((item.d + dd).toFixed(2));
          const tsc = scoreWindow(win.items, win.annFlags, td);
          if (tsc > bestSc) {
            bestSc = tsc;
            bestD = td;
          }
        }
        candSet.push(bestD);
        added++;
      }
    }
  }

  // O(N * K) Viterbi DP with uniform split penalty
  const K = candSet.length;
  const SPLIT_PENALTY = 180;
  const dp = Array.from({ length: n }, () => new Float64Array(K));
  const parent = Array.from({ length: n }, () => new Int32Array(K));

  const lineEmission = (i: number, delta: number): number => {
    if (isAnn[i]) return -0.02 * Math.abs(delta);
    const s = inputSegments[i];
    const a = Math.max(0, Math.min(nBins, Math.round((s.start + delta) / DT)));
    const b = Math.max(a, Math.min(nBins, Math.round((s.end + delta) / DT)));
    const len = Math.min(80, b - a);
    const ov = Math.min(len, refPrefix[b] - refPrefix[a]);
    return 2.0 * ov - 0.85 * len - 0.02 * Math.abs(delta);
  };

  for (let k = 0; k < K; k++) {
    dp[0][k] = lineEmission(0, candSet[k]);
  }
  for (let i = 1; i < n; i++) {
    let bestPrevVal = -Infinity;
    let bestPrevIdx = 0;
    for (let k = 0; k < K; k++) {
      if (dp[i - 1][k] > bestPrevVal) {
        bestPrevVal = dp[i - 1][k];
        bestPrevIdx = k;
      }
    }
    for (let k = 0; k < K; k++) {
      const stay = dp[i - 1][k];
      const sw = bestPrevVal - SPLIT_PENALTY;
      if (stay >= sw) {
        dp[i][k] = stay + lineEmission(i, candSet[k]);
        parent[i][k] = k;
      } else {
        dp[i][k] = sw + lineEmission(i, candSet[k]);
        parent[i][k] = bestPrevIdx;
      }
    }
  }

  let bestEndK = 0;
  for (let k = 1; k < K; k++) {
    if (dp[n - 1][k] > dp[n - 1][bestEndK]) bestEndK = k;
  }
  const chosenK = new Int32Array(n);
  chosenK[n - 1] = bestEndK;
  for (let i = n - 2; i >= 0; i--) {
    chosenK[i] = parent[i + 1][chosenK[i + 1]];
  }

  // Fine-tune each contiguous block within +-0.20s at 0.02s step against continuous refs
  const shifts = new Float64Array(n);
  let splits = 0;
  let bStart = 0;
  while (bStart < n) {
    let bEnd = bStart + 1;
    while (bEnd < n && chosenK[bEnd] === chosenK[bStart]) bEnd++;
    if (bStart > 0) splits++;
    const baseD = candSet[chosenK[bStart]];
    let bestD = baseD;
    let bestSc = -Infinity;

    for (let dd = -0.2; dd <= 0.2001; dd += 0.02) {
      const td = Number((baseD + dd).toFixed(3));
      let sc = 0;
      for (let i = bStart; i < bEnd; i++) {
        if (isAnn[i]) continue;
        const st = inputSegments[i].start + td;
        const ed = inputSegments[i].end + td;
        let ov = 0;
        for (const r of refs) {
          if (r.end <= st) continue;
          if (r.start >= ed) break;
          ov += Math.min(ed, r.end) - Math.max(st, r.start);
        }
        sc += 2 * ov - 0.85 * Math.min(4, Math.max(0, ed - st));
      }
      sc -= 0.005 * Math.abs(td);
      if (sc > bestSc) {
        bestSc = sc;
        bestD = td;
      }
    }
    for (let i = bStart; i < bEnd; i++) shifts[i] = bestD;
    bStart = bEnd;
  }

  const uniqueShiftsSec = [...new Set(Array.from(shifts).map((v) => Number(v.toFixed(2))))];
  const sortedShifts = Array.from(shifts).sort((a, b) => a - b);
  const medianShiftMs = Math.round(sortedShifts[Math.floor(sortedShifts.length / 2)] * 1000);

  return { shifts, splits, uniqueShiftsSec, medianShiftMs, refs };
}

function snapSingleLineToRefs(
  s0: number,
  e0: number,
  prevEnd: number,
  nextStart: number,
  refs: SpeechSpan[],
  shiftedPrev: { start: number; end: number } | null,
  shiftedNext: { start: number; end: number } | null,
  leadInSec: number,
  leadOutSec: number,
): { start: number; end: number; snapped: boolean } {
  const dur = e0 - s0;
  const matched: SpeechSpan[] = [];
  for (const r of refs) {
    if (r.end < s0 - 0.75) continue;
    if (r.start > e0 + 0.75) break;
    const ovCur = Math.min(e0, r.end) - Math.max(s0, r.start);
    const ovPrev = shiftedPrev
      ? Math.min(shiftedPrev.end, r.end) - Math.max(shiftedPrev.start, r.start)
      : -99;
    const ovNext = shiftedNext
      ? Math.min(shiftedNext.end, r.end) - Math.max(shiftedNext.start, r.start)
      : -99;
    const rMid = (r.start + r.end) / 2;
    const inside = rMid >= s0 - 0.25 && rMid <= e0 + 0.25;
    if ((ovCur > 0.08 || inside) && ovCur >= ovPrev && ovCur >= ovNext) {
      matched.push(r);
    }
  }
  if (matched.length === 0) {
    return { start: s0, end: e0, snapped: false };
  }

  const START_DEAD_ZONE = 0.22;
  const END_DEAD_ZONE = 0.28;
  let newStart = s0;
  let newEnd = e0;
  const firstRef = matched[0];
  const lastRef = matched[matched.length - 1];
  const diffStart = Math.abs(firstRef.start - s0);
  const diffEnd = Math.abs(lastRef.end - e0);
  if (diffStart > START_DEAD_ZONE && diffStart <= 0.75) {
    newStart = Math.max(0, firstRef.start - leadInSec);
  }
  if (diffEnd > END_DEAD_ZONE && diffEnd <= 0.85) {
    newEnd = lastRef.end + leadOutSec;
  }

  if (newEnd <= newStart + Math.max(0.25, dur * 0.35)) {
    return { start: s0, end: e0, snapped: false };
  }
  if (newStart < prevEnd - 0.3) {
    newStart = Math.max(newStart, prevEnd - 0.15);
  }
  if (newEnd > nextStart + 0.3) {
    newEnd = Math.min(newEnd, nextStart + 0.15);
  }
  if (newEnd <= newStart + 0.1) {
    return { start: s0, end: e0, snapped: false };
  }
  const snapped = Math.abs(newStart - s0) > 0.02 || Math.abs(newEnd - e0) > 0.02;
  return { start: newStart, end: newEnd, snapped };
}

function finalizeCrossLingualTiming(
  out: Array<SubtitleSegment & { ann: boolean }>,
  mergeGapSec: number,
): SubtitleSegment[] {
  for (let i = 0; i < out.length - 1; i++) {
    if (out[i].ann || out[i + 1].ann) continue;
    const gap = out[i + 1].start - out[i].end;
    if (gap < 0) {
      const mid =
        (Math.max(out[i].start + 0.05, out[i + 1].start) +
          Math.min(out[i].end, out[i + 1].end - 0.05)) /
        2;
      if (mid > out[i].start + 0.04 && mid < out[i + 1].end - 0.04) {
        out[i].end = mid;
        out[i + 1].start = mid;
      } else {
        out[i].end = Math.max(out[i].start + 0.04, out[i + 1].start);
      }
    } else if (gap < mergeGapSec) {
      out[i].end = out[i + 1].start;
    }
  }

  return out.map(({ ann: _ann, ...rest }) => {
    const start = Math.max(0, Number(rest.start.toFixed(3)));
    const end = Math.max(start + 0.04, Number(rest.end.toFixed(3)));
    return { ...rest, start, end };
  });
}

function cleanTextWeight(text: string): number {
  const cleaned = text.replace(/[\s\u3000、。！？!?…，,.;:：；「」『』（）()\[\]"'“”‘’\-—~・·]/g, '');
  return Math.max(1, cleaned.length);
}

/**
 * Pure offline cross-lingual timing aligner ("official subtitle fixer").
 * Stage 1: Build a 50ms binary speech mask + prefix sum from acoustic reference spans.
 * Stage 2: alass-style piecewise Viterbi DP with split penalty to fix global and mid-episode offsets.
 * Stage 3: Per-line boundary snapping to real speech onset/offset with safe guards for annotations
 *          and merged/unmatched lines. Never modifies a single character of subtitle text.
 */
export function alignCrossLingualSegments(
  inputSegments: SubtitleSegment[],
  rawRefSpans: SpeechSpan[],
  postProcess: PostProcessOptions,
): { segments: SubtitleSegment[]; stats: CrossLingualAlignStats } {
  const n = inputSegments.length;
  if (n === 0) {
    return {
      segments: [],
      stats: { splits: 0, snappedCount: 0, uniqueShiftsSec: [], medianShiftMs: 0 },
    };
  }

  const dpRes = computePiecewiseShifts(inputSegments, rawRefSpans);
  if (dpRes.refs.length === 0) {
    return {
      segments: inputSegments.map((s) => ({ ...s })),
      stats: { splits: 0, snappedCount: 0, uniqueShiftsSec: [0], medianShiftMs: 0 },
    };
  }

  const leadInSec = Math.max(0, postProcess.leadInMs / 1000);
  const leadOutSec = Math.max(0, postProcess.leadOutMs / 1000);
  const mergeGapSec = Math.max(0, postProcess.mergeGapMs / 1000);
  const isAnn = inputSegments.map((s) => isAnnotationLine(s.text));

  const shifted = inputSegments.map((s, i) => {
    const start = Math.max(0, s.start + dpRes.shifts[i]);
    const end = Math.max(start + 0.05, s.end + dpRes.shifts[i]);
    return { orig: s, start, end, ann: isAnn[i] };
  });

  let snappedCount = 0;
  const out = shifted.map((s, i) => {
    if (s.ann) return { ...s.orig, start: s.start, end: s.end, ann: true };
    const prevEnd = i > 0 && !shifted[i - 1].ann ? shifted[i - 1].end : 0;
    const nextStart = i < n - 1 && !shifted[i + 1].ann ? shifted[i + 1].start : Infinity;
    const snapped = snapSingleLineToRefs(
      s.start,
      s.end,
      prevEnd,
      nextStart,
      dpRes.refs,
      i > 0 ? shifted[i - 1] : null,
      i < n - 1 ? shifted[i + 1] : null,
      leadInSec,
      leadOutSec,
    );
    if (snapped.snapped) snappedCount++;
    return { ...s.orig, start: snapped.start, end: snapped.end, ann: false };
  });

  return {
    segments: finalizeCrossLingualTiming(out, mergeGapSec),
    stats: {
      splits: dpRes.splits,
      snappedCount,
      uniqueShiftsSec: dpRes.uniqueShiftsSec,
      medianShiftMs: dpRes.medianShiftMs,
    },
  };
}

/**
 * Apply semantic cross-lingual line-to-utterance mapping produced by an LLM.
 * Supports 1-to-1, 1-to-many (spans r0..r1), and many-to-1 (proportional split by
 * text length). Rejects extreme outlier jumps and falls back to offline acoustic
 * boundary snapping for unmapped non-annotation lines. Never modifies text.
 */
export function applySemanticCrossLingualMapping(
  shiftedSegments: SubtitleSegment[],
  refSegments: RefSpeechSegment[],
  mapping: Map<number, [number, number]>,
  postProcess: PostProcessOptions,
  shiftMeta?: Pick<PiecewiseShiftResult, 'splits' | 'uniqueShiftsSec' | 'medianShiftMs'>,
): { segments: SubtitleSegment[]; stats: CrossLingualAlignStats } {
  const n = shiftedSegments.length;
  if (n === 0) {
    return {
      segments: [],
      stats: {
        splits: 0,
        snappedCount: 0,
        semanticMappedCount: 0,
        uniqueShiftsSec: [],
        medianShiftMs: 0,
      },
    };
  }

  const leadInSec = Math.max(0, postProcess.leadInMs / 1000);
  const leadOutSec = Math.max(0, postProcess.leadOutMs / 1000);
  const mergeGapSec = Math.max(0, postProcess.mergeGapMs / 1000);
  const refs = mergeRefSpans(refSegments);
  const isAnn = shiftedSegments.map((s) => isAnnotationLine(s.text));

  const out: Array<SubtitleSegment & { ann: boolean }> = shiftedSegments.map((s, i) => ({
    ...s,
    ann: isAnn[i],
  }));

  let semanticMappedCount = 0;
  let snappedCount = 0;
  const semanticApplied = new Uint8Array(n);

  // Group consecutive target indices sharing the exact same [r0, r1] mapping (many-to-1 split)
  let idx = 0;
  while (idx < n) {
    if (isAnn[idx] || !mapping.has(idx)) {
      idx++;
      continue;
    }
    const [r0, r1] = mapping.get(idx)!;
    if (r0 < 0 || r1 < r0 || r1 >= refSegments.length) {
      idx++;
      continue;
    }
    let endGroup = idx + 1;
    while (endGroup < n && !isAnn[endGroup] && mapping.has(endGroup)) {
      const nxt = mapping.get(endGroup)!;
      if (nxt[0] === r0 && nxt[1] === r1) {
        endGroup++;
      } else {
        break;
      }
    }

    const spanStart = Math.max(0, refSegments[r0].start - leadInSec);
    const spanEnd = Math.max(spanStart + 0.1, refSegments[r1].end + leadOutSec);
    const groupSize = endGroup - idx;

    if (groupSize === 1) {
      const orig = shiftedSegments[idx];
      const outlier = Math.abs(spanStart - orig.start) > 6.0 && Math.abs(spanEnd - orig.end) > 6.0;
      if (!outlier) {
        out[idx].start = spanStart;
        out[idx].end = spanEnd;
        semanticApplied[idx] = 1;
        semanticMappedCount++;
        snappedCount++;
      }
    } else {
      const groupFirst = shiftedSegments[idx];
      const groupLast = shiftedSegments[endGroup - 1];
      const outlier =
        Math.abs(spanStart - groupFirst.start) > 6.0 && Math.abs(spanEnd - groupLast.end) > 6.0;
      if (!outlier) {
        const origGroupStart = groupFirst.start;
        const origGroupSpan = groupLast.end - groupFirst.start;
        const totalSpan = Math.max(0.25 * groupSize, spanEnd - spanStart);

        if (origGroupSpan > 0.15) {
          let prevPieceEnd = spanStart;
          for (let k = 0; k < groupSize; k++) {
            const targetIdx = idx + k;
            const origSeg = shiftedSegments[targetIdx];
            const relS = Math.max(0, Math.min(1, (origSeg.start - origGroupStart) / origGroupSpan));
            const relE = Math.max(relS, Math.min(1, (origSeg.end - origGroupStart) / origGroupSpan));
            const rawStart = spanStart + totalSpan * relS;
            const pStart = k === 0 ? spanStart : Math.max(prevPieceEnd, rawStart);
            const pEnd =
              k === groupSize - 1
                ? Math.max(pStart + 0.08, spanEnd)
                : Math.max(pStart + 0.12, spanStart + totalSpan * relE);
            out[targetIdx].start = pStart;
            out[targetIdx].end = pEnd;
            prevPieceEnd = pEnd;
            semanticApplied[targetIdx] = 1;
            semanticMappedCount++;
            snappedCount++;
          }
        } else {
          const weights = shiftedSegments
            .slice(idx, endGroup)
            .map((s) => cleanTextWeight(s.text));
          const totalWeight = weights.reduce((a, b) => a + b, 0);
          let cursor = spanStart;
          for (let k = 0; k < groupSize; k++) {
            const pieceDur = Math.max(0.25, totalSpan * (weights[k] / totalWeight));
            const targetIdx = idx + k;
            out[targetIdx].start = cursor;
            out[targetIdx].end =
              k === groupSize - 1 ? Math.max(cursor + 0.08, spanEnd) : cursor + pieceDur;
            cursor = out[targetIdx].end;
            semanticApplied[targetIdx] = 1;
            semanticMappedCount++;
            snappedCount++;
          }
        }
      }
    }

    idx = endGroup;
  }

  // Fallback to Stage-3 offline acoustic snap for unmapped or outlier-rejected non-annotations
  for (let i = 0; i < n; i++) {
    if (isAnn[i] || semanticApplied[i]) continue;
    const s = shiftedSegments[i];
    const prevEnd = i > 0 && !isAnn[i - 1] ? out[i - 1].end : 0;
    const nextStart = i < n - 1 && !isAnn[i + 1] ? out[i + 1].start : Infinity;
    const snapped = snapSingleLineToRefs(
      s.start,
      s.end,
      prevEnd,
      nextStart,
      refs,
      i > 0 ? shiftedSegments[i - 1] : null,
      i < n - 1 ? shiftedSegments[i + 1] : null,
      leadInSec,
      leadOutSec,
    );
    out[i].start = snapped.start;
    out[i].end = snapped.end;
    if (snapped.snapped) snappedCount++;
  }

  return {
    segments: finalizeCrossLingualTiming(out, mergeGapSec),
    stats: {
      splits: shiftMeta?.splits ?? 0,
      snappedCount,
      semanticMappedCount,
      uniqueShiftsSec: shiftMeta?.uniqueShiftsSec ?? [0],
      medianShiftMs: shiftMeta?.medianShiftMs ?? 0,
    },
  };
}
