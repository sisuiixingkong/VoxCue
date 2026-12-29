import type { LanguageMode, PostProcessOptions, SubtitleSegment, WordTimestamp } from './types';

const JA_STRONG_PUNCT = /[。！？!?…]/;
const EN_STRONG_PUNCT = /[.!?]/;
const JA_SOFT_PUNCT = /[、，,]/;
const EN_SOFT_PUNCT = /[,;:]/;

function isSubstantiveText(text: string): boolean {
  const cleaned = text.replace(/[\s\u3000、。！？!?…，,.;:：；「」『』（）()\-—~・]/g, '');
  return cleaned.length > 0;
}

function normalizeSubtitleText(text: string): string {
  return text.replace(/\r?\n/g, ' ').replace(/\s+/g, ' ').trim();
}

function escapeAssText(text: string): string {
  return text.replace(/\{/g, '｛').replace(/\}/g, '｝');
}

function getSubstantiveTokens(tokens: WordTimestamp[] | undefined): WordTimestamp[] {
  return (tokens ?? [])
    .filter((t) => t.text.trim().length > 0 && Number.isFinite(t.start) && Number.isFinite(t.end))
    .map((t) => ({
      ...t,
      start: Math.max(0, t.start),
      end: Math.max(t.start, t.end),
    }));
}

/**
 * Tighten a segment's start/end to its first/last non-whitespace token and
 * clamp isolated early-anchor anomalies (e.g. a single leading kana emitted
 * seconds before the actual utterance begins after a silence).
 */
export function trimSegmentBoundariesByTokens(seg: SubtitleSegment): SubtitleSegment {
  const text = normalizeSubtitleText(seg.text);
  const tokens = getSubstantiveTokens(seg.tokens);
  if (tokens.length === 0) {
    return { ...seg, text };
  }

  let firstStart = tokens[0].start;
  const lastEnd = tokens[tokens.length - 1].end;

  if (tokens.length >= 2) {
    const firstText = tokens[0].text.trim();
    const gapToSecond = tokens[1].start - tokens[0].end;
    const isSentenceFinal = JA_STRONG_PUNCT.test(firstText) || EN_STRONG_PUNCT.test(firstText);
    if (firstText.length <= 2 && !isSentenceFinal && gapToSecond > 1.2) {
      firstStart = Math.max(tokens[0].start, tokens[1].start - 0.35);
      tokens[0] = {
        ...tokens[0],
        start: firstStart,
        end: Math.min(Math.max(firstStart + 0.04, tokens[0].end), tokens[1].start),
      };
    }
  }

  return {
    ...seg,
    text,
    start: firstStart,
    end: Math.max(firstStart + 0.04, lastEnd),
    tokens,
  };
}

/**
 * Split multi-sentence or overly long segments using token timestamps.
 * Always runs when tokens exist so multi-sentence chunks split cleanly on
 * sentence-ending punctuation instead of merging or cutting mid-word.
 */
function splitSegmentByTokens(
  seg: SubtitleSegment,
  language: LanguageMode,
  opts: PostProcessOptions,
): SubtitleSegment[] {
  const text = normalizeSubtitleText(seg.text);
  const tokens = getSubstantiveTokens(seg.tokens);
  if (tokens.length < 2) {
    return [trimSegmentBoundariesByTokens({ ...seg, text })];
  }

  const maxChars = language === 'en' ? opts.maxCharsEn : opts.maxCharsJa;
  const strongPunctRe = language === 'en' ? EN_STRONG_PUNCT : JA_STRONG_PUNCT;
  const softPunctRe = language === 'en' ? EN_SOFT_PUNCT : JA_SOFT_PUNCT;
  const minOrphanRemain = language === 'en' ? 6 : 2;

  const longPauseThresholdSec = language === 'en' ? 0.95 : 0.6;
  const hasStrongPunctInside = tokens
    .slice(0, -1)
    .some((t) => strongPunctRe.test(t.text.trim().slice(-1)));
  const hasLongPauseInside = tokens
    .slice(0, -1)
    .some((t, idx) => tokens[idx + 1].start - t.end >= longPauseThresholdSec);
  const duration = seg.end - seg.start;
  if (
    !hasStrongPunctInside &&
    !hasLongPauseInside &&
    text.length <= maxChars &&
    duration <= opts.maxDurationSec
  ) {
    return [trimSegmentBoundariesByTokens({ ...seg, text, tokens })];
  }

  const pieces: SubtitleSegment[] = [];
  let bucket: WordTimestamp[] = [];
  let bucketText = '';

  const appendTokenText = (acc: string, tokText: string): string => {
    if (language === 'en' && acc.length > 0 && !/[\s(\["'“‘]$/.test(acc) && !/^[\s.,!?;:)\]"'”’]/.test(tokText)) {
      return `${acc} ${tokText}`;
    }
    return acc + tokText;
  };

  const flush = () => {
    if (bucket.length === 0) return;
    const rawPieceText = normalizeSubtitleText(bucketText);
    if (rawPieceText.length > 0) {
      pieces.push(
        trimSegmentBoundariesByTokens({
          text: rawPieceText,
          start: bucket[0].start,
          end: bucket[bucket.length - 1].end,
          tokens: [...bucket],
          speaker: seg.speaker,
          language: seg.language,
        }),
      );
    }
    bucket = [];
    bucketText = '';
  };

  for (let i = 0; i < tokens.length; i++) {
    const tok = tokens[i];
    const next = tokens[i + 1];

    bucket.push(tok);
    // Preserve exact spacing when tokens carry leading whitespace (common in SentencePiece)
    if (language === 'en') {
      bucketText = appendTokenText(bucketText, tok.text.trim());
    } else {
      bucketText += tok.text.trim();
    }

    if (!next) break;

    const gap = Math.max(0, next.start - tok.end);
    const curText = normalizeSubtitleText(bucketText);
    const curLen = curText.length;
    const curDur = tok.end - bucket[0].start;
    const lastChar = tok.text.trim().slice(-1);
    const endsWithStrongPunct = strongPunctRe.test(lastChar);
    const endsWithSoftPunct = softPunctRe.test(lastChar);
    const remainingTextLen = tokens
      .slice(i + 1)
      .reduce((sum, x) => sum + x.text.trim().length, 0);
    const remainingText = tokens
      .slice(i + 1)
      .map((x) => x.text.trim())
      .join('');

    // Priority 1: Always break cleanly after sentence-ending punctuation
    if (endsWithStrongPunct && remainingTextLen >= minOrphanRemain) {
      flush();
      continue;
    }

    const enoughLeft = remainingTextLen >= (language === 'en' ? 6 : 3);
    const minPauseLen = language === 'en' ? 10 : 5;
    // Split on clear silences: shorter threshold for Japanese anime interjections,
    // longer threshold for English so phrases like "One more bite" stay intact.
    // For very large silences (>= 1.2s) in non-English, even 1-char exclamations split cleanly.
    const breakOnLongPause =
      language === 'en'
        ? gap >= longPauseThresholdSec && curLen >= 12 && remainingTextLen >= 6
        : (gap >= longPauseThresholdSec && curLen >= 2 && remainingTextLen >= 2) ||
          (gap >= 1.2 && curLen >= 1 && isSubstantiveText(curText) && isSubstantiveText(remainingText));
    const breakOnPause = gap >= opts.splitPauseSec && curLen >= minPauseLen && enoughLeft;
    const breakOnSoftPunct =
      endsWithSoftPunct && curLen >= Math.floor(maxChars * 0.55) && enoughLeft;

    // Priority 2: Break on natural pause or soft punctuation once line has reasonable length
    if (breakOnLongPause || breakOnPause || breakOnSoftPunct) {
      flush();
      continue;
    }

    // Priority 3: Fallback hard limit (avoid cutting right before a soft/strong punctuation token)
    const nextLastChar = next.text.trim().slice(-1);
    const nextIsPunctOnly =
      next.text.trim().length === 1 &&
      (strongPunctRe.test(nextLastChar) || softPunctRe.test(nextLastChar));
    if (
      !nextIsPunctOnly &&
      (curLen >= maxChars || curDur >= opts.maxDurationSec) &&
      enoughLeft
    ) {
      // Wait 1-2 tokens if a strong/soft punctuation mark is imminent
      const lookAhead = tokens.slice(i + 1, i + 3);
      const punctSoon = lookAhead.some((la) => {
        const lc = la.text.trim().slice(-1);
        return strongPunctRe.test(lc) || softPunctRe.test(lc);
      });
      if (!punctSoon || curLen >= maxChars + 6 || curDur >= opts.maxDurationSec + 1.5) {
        flush();
      }
    }
  }

  flush();
  return pieces.length > 0 ? pieces : [trimSegmentBoundariesByTokens({ ...seg, text, tokens })];
}

/**
 * Pre-split tokenized ASR segments into sentence/pause-aligned sub-segments
 * BEFORE calling an external forced aligner so internal silence gaps never
 * collapse multiple utterances together. Untimed coarse chunks pass through.
 */
export function splitSegmentsByTokens(
  inputSegments: SubtitleSegment[],
  language: LanguageMode,
  opts: PostProcessOptions,
): SubtitleSegment[] {
  const expanded: SubtitleSegment[] = [];
  for (const seg of inputSegments) {
    const text = normalizeSubtitleText(seg.text);
    if (!text || !isSubstantiveText(text)) continue;
    const tokens = getSubstantiveTokens(seg.tokens);
    if (tokens.length >= 2) {
      expanded.push(...splitSegmentByTokens({ ...seg, text, tokens }, language, opts));
    } else {
      expanded.push({ ...seg, text });
    }
  }
  return expanded;
}

export function postProcessSegments(
  inputSegments: SubtitleSegment[],
  language: LanguageMode,
  opts: PostProcessOptions,
  preserveLineCount = false,
): SubtitleSegment[] {
  const leadInSec = opts.leadInMs / 1000;
  const leadOutSec = opts.leadOutMs / 1000;
  const mergeGapSec = opts.mergeGapMs / 1000;
  const minDurSec = opts.minDurationMs / 1000;

  // 1. Clean, split multi-sentence/overlong segments using token timestamps, and trim boundaries
  const expanded: SubtitleSegment[] = [];
  for (const seg of inputSegments) {
    const text = normalizeSubtitleText(seg.text);
    if (!text || !isSubstantiveText(text)) continue;
    const rawDur = seg.end - seg.start;
    if (rawDur < 0.02) continue;

    if (preserveLineCount) {
      expanded.push(trimSegmentBoundariesByTokens({ ...seg, text }));
    } else {
      expanded.push(...splitSegmentByTokens({ ...seg, text }, language, opts));
    }
  }

  expanded.sort((a, b) => a.start - b.start || a.end - b.end);

  // 2. Apply Lead-in / Lead-out and drop ultra-short blank fragments
  const shifted: SubtitleSegment[] = expanded
    .map((seg) => {
      const start = Math.max(0, seg.start - leadInSec);
      const end = Math.max(start + 0.04, seg.end + leadOutSec);
      return {
        ...seg,
        start,
        end,
      };
    })
    .filter((seg) => seg.end - seg.start >= minDurSec || isSubstantiveText(seg.text));

  // 3. Eliminate overlaps & bridge tiny flicker gaps
  for (let i = 0; i < shifted.length - 1; i++) {
    const cur = shifted[i];
    const next = shifted[i + 1];
    const gap = next.start - cur.end;

    if (gap < 0) {
      // Overlap: split right at the midpoint, never inverting start/end
      const mid = (Math.max(cur.start + 0.04, next.start) + Math.min(cur.end, next.end - 0.04)) / 2;
      if (mid > cur.start + 0.02 && mid < next.end - 0.02) {
        cur.end = mid;
        next.start = mid;
      } else {
        cur.end = Math.max(cur.start + 0.02, next.start);
      }
    } else if (gap < mergeGapSec) {
      // Tiny gap: snap end to next.start so subtitles transition cleanly without blinking
      cur.end = next.start;
    }
  }

  // Final safety pass to guarantee monotonic non-zero positive durations
  return shifted
    .map((seg) => ({
      ...seg,
      start: Math.max(0, Number(seg.start.toFixed(3))),
      end: Math.max(0, Number(seg.end.toFixed(3))),
    }))
    .filter((seg) => seg.end > seg.start && seg.text.length > 0);
}

export function formatAssTime(sec: number): string {
  const totalCs = Math.max(0, Math.round(sec * 100));
  const cs = totalCs % 100;
  const totalSec = Math.floor(totalCs / 100);
  const s = totalSec % 60;
  const totalMin = Math.floor(totalSec / 60);
  const m = totalMin % 60;
  const h = Math.floor(totalMin / 60);
  return `${h}:${String(m).padStart(2, '0')}:${String(s).padStart(2, '0')}.${String(cs).padStart(2, '0')}`;
}

export function formatSrtTime(sec: number): string {
  const totalMs = Math.max(0, Math.round(sec * 1000));
  const ms = totalMs % 1000;
  const totalSec = Math.floor(totalMs / 1000);
  const s = totalSec % 60;
  const totalMin = Math.floor(totalSec / 60);
  const m = totalMin % 60;
  const h = Math.floor(totalMin / 60);
  return `${String(h).padStart(2, '0')}:${String(m).padStart(2, '0')}:${String(s).padStart(2, '0')},${String(ms).padStart(3, '0')}`;
}

export interface ExportAssOptions {
  title: string;
  playResX?: number;
  playResY?: number;
  fontName?: string;
  fontSize?: number;
  styleName?: string;
  modelName?: string;
  alignerId?: string;
  emptyText?: boolean;
}

export function buildAssContent(
  segments: SubtitleSegment[],
  options: ExportAssOptions,
): string {
  const playResX = options.playResX ?? 1920;
  const playResY = options.playResY ?? 1080;
  const scaleY = playResY / 1080;
  const scaleX = playResX / 1920;
  const fontName = options.fontName ?? 'Microsoft YaHei UI';
  const fontSize = options.fontSize ?? Math.max(24, Math.round(54 * scaleY));
  const outline = Number(Math.max(1.5, 3.2 * scaleY).toFixed(1));
  const shadow = Number(Math.max(0.5, 1.2 * scaleY).toFixed(1));
  const marginLR = Math.max(20, Math.round(40 * scaleX));
  const marginV = Math.max(18, Math.round(36 * scaleY));
  const styleName = options.styleName ?? 'Default';
  const hasBilingual =
    !options.emptyText && segments.some((s) => Boolean(s.translation && s.translation.trim()));
  const secondaryFontSize = Math.max(18, Math.round(fontSize * 0.76));
  const secondaryOutline = Number(Math.max(1.2, outline * 0.8).toFixed(1));
  const secondaryShadow = Number(Math.max(0.4, shadow * 0.8).toFixed(1));

  const styles = [
    // White text, crisp dark outline, subtle drop shadow — scaled proportionally to video resolution
    `Style: ${styleName},${fontName},${fontSize},&H00FFFFFF,&H000000FF,&H00141414,&H80000000,0,0,0,0,100,100,0.5,0,1,${outline},${shadow},2,${marginLR},${marginLR},${marginV},1`,
  ];
  if (hasBilingual) {
    styles.push(
      `Style: Secondary,${fontName},${secondaryFontSize},&H00D8E2F0,&H000000FF,&H00141414,&H80000000,0,0,0,0,100,100,0.3,0,1,${secondaryOutline},${secondaryShadow},2,${marginLR},${marginLR},${marginV},1`,
    );
  }

  const header = [
    '[Script Info]',
    `; Script generated by VoxCue (${options.modelName ?? 'speech.cpp'} | aligner: ${options.alignerId ?? 'passthrough'})`,
    `Title: ${options.title}`,
    'ScriptType: v4.00+',
    'WrapStyle: 0',
    'ScaledBorderAndShadow: yes',
    'YCbCr Matrix: TV.709',
    `PlayResX: ${playResX}`,
    `PlayResY: ${playResY}`,
    '',
    '[V4+ Styles]',
    'Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, Alignment, MarginL, MarginR, MarginV, Encoding',
    ...styles,
    '',
    '[Events]',
    'Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text',
  ];

  const events = segments.map((seg) => {
    const startStr = formatAssTime(seg.start);
    const endStr = formatAssTime(seg.end);
    const actor = seg.speaker !== undefined ? `S${seg.speaker}` : '';
    const trans = seg.translation?.trim();
    const text = options.emptyText
      ? ''
      : trans
        ? `${escapeAssText(trans)}\\N{\\rSecondary}${escapeAssText(seg.text)}`
        : escapeAssText(seg.text);
    return `Dialogue: 0,${startStr},${endStr},${styleName},${actor},0,0,0,,${text}`;
  });

  // Prefix UTF-8 BOM for maximum compatibility with Aegisub and Windows media players
  return '\uFEFF' + [...header, ...events, ''].join('\r\n');
}

export function buildSrtContent(
  segments: SubtitleSegment[],
  options?: { emptyText?: boolean },
): string {
  const blocks = segments.map((seg, idx) => {
    const trans = seg.translation?.trim();
    const text = options?.emptyText ? ' ' : trans ? `${trans}\r\n${seg.text}` : seg.text;
    return `${idx + 1}\r\n${formatSrtTime(seg.start)} --> ${formatSrtTime(seg.end)}\r\n${text}\r\n`;
  });
  return '\uFEFF' + blocks.join('\r\n');
}

function parseAssTimeSec(t: string): number {
  const m = t.trim().match(/^(\d+):(\d{2}):(\d{2})\.(\d{2})$/);
  if (!m) return NaN;
  return Number(m[1]) * 3600 + Number(m[2]) * 60 + Number(m[3]) + Number(m[4]) / 100;
}

export function parseAssSegments(assText: string): SubtitleSegment[] {
  const clean = assText.replace(/^\uFEFF/, '');
  const segments: SubtitleSegment[] = [];
  for (const line of clean.split(/\r?\n/)) {
    if (!line.startsWith('Dialogue:')) continue;
    const parts = line.slice('Dialogue:'.length).trim().split(',');
    if (parts.length < 10) continue;
    const start = parseAssTimeSec(parts[1]);
    const end = parseAssTimeSec(parts[2]);
    if (!Number.isFinite(start) || !Number.isFinite(end) || end <= start) continue;
    const actor = parts[4].trim();
    const speakerMatch = actor.match(/^S(\d+)$/i);
    const rawText = parts.slice(9).join(',');
    const stripTags = (s: string) =>
      s
        .replace(/\{[^}]*\}/g, '')
        .replace(/\\N/g, ' ')
        .replace(/\\n/g, ' ')
        .replace(/\\h/g, ' ')
        .trim();

    // Restore bilingual VoxCue lines (`translation\N{\rSecondary}text`)
    const biMatch = rawText.match(/^([\s\S]*?)\\N\{\\rSecondary\}([\s\S]*)$/);
    if (biMatch) {
      const translation = stripTags(biMatch[1]);
      const text = stripTags(biMatch[2]);
      if (!text && !translation) continue;
      segments.push({
        start,
        end,
        text: text || translation,
        translation: text && translation ? translation : undefined,
        speaker: speakerMatch ? Number(speakerMatch[1]) : undefined,
      });
      continue;
    }

    const text = stripTags(rawText);
    if (!text) continue;
    segments.push({
      start,
      end,
      text,
      speaker: speakerMatch ? Number(speakerMatch[1]) : undefined,
    });
  }
  return segments;
}

function parseSrtTimeSec(t: string): number {
  const m = t.trim().match(/^(\d{1,2}):(\d{2}):(\d{2})[,.](\d{3})$/);
  if (!m) return NaN;
  return Number(m[1]) * 3600 + Number(m[2]) * 60 + Number(m[3]) + Number(m[4]) / 1000;
}

export function parseSrtSegments(srtText: string): SubtitleSegment[] {
  const clean = srtText.replace(/^\uFEFF/, '');
  const blocks = clean.split(/\r?\n\s*\r?\n/);
  const segments: SubtitleSegment[] = [];
  for (const block of blocks) {
    const lines = block
      .split(/\r?\n/)
      .map((l) => l.trim())
      .filter(Boolean);
    if (lines.length === 0) continue;
    const timeIdx = lines.findIndex((l) => l.includes('-->'));
    if (timeIdx < 0) continue;
    const timeMatch = lines[timeIdx].match(
      /^(\d{1,2}:\d{2}:\d{2}[,.]\d{3})\s*-->\s*(\d{1,2}:\d{2}:\d{2}[,.]\d{3})/,
    );
    if (!timeMatch) continue;
    const start = parseSrtTimeSec(timeMatch[1]);
    const end = parseSrtTimeSec(timeMatch[2]);
    if (!Number.isFinite(start) || !Number.isFinite(end) || end <= start) continue;
    const textLines = lines
      .slice(timeIdx + 1)
      .map((l) => l.replace(/<[^>]+>/g, '').trim())
      .filter(Boolean);
    if (textLines.length === 0) continue;
    segments.push({
      start,
      end,
      text: textLines.join(' '),
    });
  }
  return segments;
}
