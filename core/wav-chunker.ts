import { existsSync, mkdirSync, rmSync } from 'node:fs';
import { open, readFile, writeFile } from 'node:fs/promises';
import path from 'node:path';

export interface WavChunkInfo {
  fileName: string;
  filePath: string;
  startSec: number;
  durationSec: number;
  rmsDb?: number;
  peakDb?: number;
}

export interface WavRegionSpec {
  start: number;
  end: number;
}

export interface SliceWavByRegionsOptions {
  wavPath: string;
  outputDir: string;
  regions: WavRegionSpec[];
  mergeGapSec?: number;
  maxRegionSec?: number;
}

export interface ChunkWavOptions {
  wavPath: string;
  outputDir: string;
  targetChunkSec?: number;
  searchRadiusSec?: number;
  windowMs?: number;
}

export interface WaveformPeaksResult {
  peaks: number[];
  durationSec: number;
  sampleRate: number;
}

interface ParsedPcmWav {
  sampleRate: number;
  channels: number;
  bitsPerSample: number;
  pcmData: Uint8Array;
}

/**
 * Lightweight header check to verify whether a WAV file is already 16kHz, 16-bit,
 * mono PCM (format=1). Reads at most 4096 bytes so huge WAVs check instantly.
 */
export async function isStandard16kMonoPcmWav(wavPath: string): Promise<boolean> {
  let fh: Awaited<ReturnType<typeof open>> | null = null;
  try {
    fh = await open(wavPath, 'r');
    const buf = Buffer.alloc(4096);
    const { bytesRead } = await fh.read(buf, 0, 4096, 0);
    if (bytesRead < 44) return false;
    const view = new DataView(buf.buffer, buf.byteOffset, bytesRead);
    const readAscii = (offset: number, len: number): string => {
      let s = '';
      for (let i = 0; i < len; i++) s += String.fromCharCode(view.getUint8(offset + i));
      return s;
    };
    if (readAscii(0, 4) !== 'RIFF' || readAscii(8, 4) !== 'WAVE') return false;

    let offset = 12;
    while (offset + 8 <= bytesRead) {
      const chunkId = readAscii(offset, 4);
      const chunkSize = view.getUint32(offset + 4, true);
      const dataOffset = offset + 8;
      if (chunkId === 'fmt ') {
        if (dataOffset + 16 > bytesRead) return false;
        const audioFormat = view.getUint16(dataOffset, true);
        const channels = view.getUint16(dataOffset + 2, true);
        const sampleRate = view.getUint32(dataOffset + 4, true);
        const bitsPerSample = view.getUint16(dataOffset + 14, true);
        return audioFormat === 1 && channels === 1 && sampleRate === 16000 && bitsPerSample === 16;
      }
      offset = dataOffset + chunkSize + (chunkSize % 2);
    }
    return false;
  } catch {
    return false;
  } finally {
    if (fh) {
      try {
        await fh.close();
      } catch {
        // ignore
      }
    }
  }
}

function parsePcmWav(buffer: Uint8Array): ParsedPcmWav {
  const view = new DataView(buffer.buffer, buffer.byteOffset, buffer.byteLength);
  const readAscii = (offset: number, len: number): string => {
    let s = '';
    for (let i = 0; i < len; i++) s += String.fromCharCode(view.getUint8(offset + i));
    return s;
  };

  if (buffer.byteLength < 44 || readAscii(0, 4) !== 'RIFF' || readAscii(8, 4) !== 'WAVE') {
    throw new Error('Invalid WAV file: missing RIFF/WAVE header.');
  }

  let offset = 12;
  let audioFormat = 0;
  let channels = 0;
  let sampleRate = 0;
  let bitsPerSample = 0;
  let dataOffset = -1;
  let dataSize = 0;

  while (offset + 8 <= buffer.byteLength) {
    const chunkId = readAscii(offset, 4);
    const chunkSize = view.getUint32(offset + 4, true);
    const chunkDataOffset = offset + 8;

    if (chunkId === 'fmt ') {
      audioFormat = view.getUint16(chunkDataOffset, true);
      channels = view.getUint16(chunkDataOffset + 2, true);
      sampleRate = view.getUint32(chunkDataOffset + 4, true);
      bitsPerSample = view.getUint16(chunkDataOffset + 14, true);
    } else if (chunkId === 'data') {
      dataOffset = chunkDataOffset;
      dataSize = Math.min(chunkSize, buffer.byteLength - chunkDataOffset);
      break;
    }

    offset = chunkDataOffset + chunkSize + (chunkSize % 2);
  }

  if (audioFormat !== 1 || bitsPerSample !== 16 || channels < 1 || sampleRate < 1 || dataOffset < 0) {
    throw new Error(
      `Unsupported WAV format (format=${audioFormat}, bits=${bitsPerSample}, ch=${channels}, rate=${sampleRate}). Expected 16-bit PCM WAV.`,
    );
  }

  return {
    sampleRate,
    channels,
    bitsPerSample,
    pcmData: buffer.subarray(dataOffset, dataOffset + dataSize),
  };
}

function buildWavBytes(
  pcmSlice: Uint8Array,
  sampleRate: number,
  channels: number,
  bitsPerSample: number,
): Uint8Array {
  const header = new ArrayBuffer(44);
  const view = new DataView(header);
  const byteRate = sampleRate * channels * (bitsPerSample / 8);
  const blockAlign = channels * (bitsPerSample / 8);

  const writeAscii = (offset: number, s: string) => {
    for (let i = 0; i < s.length; i++) view.setUint8(offset + i, s.charCodeAt(i));
  };

  writeAscii(0, 'RIFF');
  view.setUint32(4, 36 + pcmSlice.byteLength, true);
  writeAscii(8, 'WAVE');
  writeAscii(12, 'fmt ');
  view.setUint32(16, 16, true);
  view.setUint16(20, 1, true);
  view.setUint16(22, channels, true);
  view.setUint32(24, sampleRate, true);
  view.setUint32(28, byteRate, true);
  view.setUint16(32, blockAlign, true);
  view.setUint16(34, bitsPerSample, true);
  writeAscii(36, 'data');
  view.setUint32(40, pcmSlice.byteLength, true);

  const out = new Uint8Array(44 + pcmSlice.byteLength);
  out.set(new Uint8Array(header), 0);
  out.set(pcmSlice, 44);
  return out;
}

/**
 * Fast 16-bit PCM peak extraction for Canvas waveform visualization.
 * Handles 24-minute 16kHz mono WAVs in <30ms without WebAudio decoding in renderer.
 */
export async function extractWaveformPeaks(
  wavPath: string,
  bucketCount = 1600,
): Promise<WaveformPeaksResult> {
  const raw = await readFile(wavPath);
  const parsed = parsePcmWav(raw);
  const bytesPerSample = parsed.bitsPerSample / 8;
  const bytesPerFrame = parsed.channels * bytesPerSample;
  const totalFrames = Math.floor(parsed.pcmData.byteLength / bytesPerFrame);
  const durationSec = totalFrames / parsed.sampleRate;

  const safeBuckets = Math.max(64, Math.min(8000, Math.floor(bucketCount)));
  const framesPerBucket = Math.max(1, totalFrames / safeBuckets);
  const pcmView = new DataView(
    parsed.pcmData.buffer,
    parsed.pcmData.byteOffset,
    parsed.pcmData.byteLength,
  );

  const rawPeaks = new Float32Array(safeBuckets);
  let maxPeak = 0.001;

  for (let b = 0; b < safeBuckets; b++) {
    const startF = Math.floor(b * framesPerBucket);
    const endF = Math.min(totalFrames, Math.floor((b + 1) * framesPerBucket));
    const step = Math.max(1, Math.floor((endF - startF) / 200));
    let peak = 0;
    for (let f = startF; f < endF; f += step) {
      const v = Math.abs(pcmView.getInt16(f * bytesPerFrame, true)) / 32768;
      if (v > peak) peak = v;
    }
    rawPeaks[b] = peak;
    if (peak > maxPeak) maxPeak = peak;
  }

  const peaks: number[] = Array.from(rawPeaks, (p) =>
    Number(Math.min(1, p / maxPeak).toFixed(3)),
  );
  return { peaks, durationSec, sampleRate: parsed.sampleRate };
}

async function runWithConcurrency(
  tasks: Array<() => Promise<void>>,
  concurrency = 32,
): Promise<void> {
  if (tasks.length === 0) return;
  let cursor = 0;
  const workerCount = Math.min(Math.max(1, concurrency), tasks.length);
  const workers = Array.from({ length: workerCount }, async () => {
    while (cursor < tasks.length) {
      const idx = cursor++;
      await tasks[idx]();
    }
  });
  await Promise.all(workers);
}

/**
 * Splits a 16-bit PCM WAV into ~targetChunkSec chunks, picking the lowest-RMS
 * energy valley inside [target - searchRadius, target + searchRadius] so cuts
 * land cleanly in natural pauses without triggering FastConformer long-sequence
 * degradation or Silero VAD drops under anime BGM.
 */
export async function chunkWavAtEnergyValleys(
  options: ChunkWavOptions,
): Promise<{ chunks: WavChunkInfo[]; totalDurationSec: number }> {
  const targetChunkSec = options.targetChunkSec ?? 28;
  const searchRadiusSec = options.searchRadiusSec ?? 5;
  const windowMs = options.windowMs ?? 100;

  const rawBuf = await readFile(options.wavPath);
  const parsed = parsePcmWav(rawBuf);

  const bytesPerSample = parsed.bitsPerSample / 8;
  const bytesPerFrame = parsed.channels * bytesPerSample;
  const totalFrames = Math.floor(parsed.pcmData.byteLength / bytesPerFrame);
  const totalDurationSec = totalFrames / parsed.sampleRate;

  const minChunkSec = Math.max(8, targetChunkSec - searchRadiusSec);
  const maxChunkSec = targetChunkSec + searchRadiusSec;
  const winFrames = Math.max(1, Math.floor((parsed.sampleRate * windowMs) / 1000));
  const halfWinFrames = Math.floor(winFrames / 2);

  const pcmView = new DataView(
    parsed.pcmData.buffer,
    parsed.pcmData.byteOffset,
    parsed.pcmData.byteLength,
  );

  const computeWindowRms = (startFrame: number): number => {
    const endFrame = Math.min(totalFrames, startFrame + winFrames);
    const count = endFrame - startFrame;
    if (count <= 0) return Infinity;
    let sumSq = 0;
    for (let f = startFrame; f < endFrame; f++) {
      let sample = 0;
      const baseByte = f * bytesPerFrame;
      for (let c = 0; c < parsed.channels; c++) {
        sample += pcmView.getInt16(baseByte + c * bytesPerSample, true);
      }
      const avg = sample / parsed.channels;
      sumSq += avg * avg;
    }
    return Math.sqrt(sumSq / count);
  };

  const cutFrames: number[] = [0];
  let cursor = 0;
  const minFrames = Math.floor(minChunkSec * parsed.sampleRate);
  const maxFrames = Math.floor(maxChunkSec * parsed.sampleRate);
  const minTailFrames = Math.floor(Math.min(8, minChunkSec * 0.5) * parsed.sampleRate);

  while (totalFrames - cursor > maxFrames) {
    const searchStart = cursor + minFrames;
    const searchEnd = Math.min(totalFrames - minTailFrames, cursor + maxFrames);
    if (searchEnd <= searchStart) break;

    let bestCut = cursor + Math.floor(targetChunkSec * parsed.sampleRate);
    let bestRms = Infinity;

    for (let f = searchStart; f + winFrames <= searchEnd; f += winFrames) {
      const rms = computeWindowRms(f);
      if (rms < bestRms) {
        bestRms = rms;
        bestCut = f + halfWinFrames;
      }
    }

    if (bestCut <= cursor) {
      bestCut = cursor + Math.floor(targetChunkSec * parsed.sampleRate);
    }
    cutFrames.push(bestCut);
    cursor = bestCut;
  }
  cutFrames.push(totalFrames);

  if (existsSync(options.outputDir)) {
    rmSync(options.outputDir, { recursive: true, force: true });
  }
  mkdirSync(options.outputDir, { recursive: true });

  const chunks: WavChunkInfo[] = [];
  const writeTasks: Array<() => Promise<void>> = [];

  for (let i = 0; i < cutFrames.length - 1; i++) {
    const startF = cutFrames[i];
    const endF = cutFrames[i + 1];
    if (endF <= startF) continue;

    const fileName = `chunk_${String(i).padStart(3, '0')}.wav`;
    const filePath = path.join(options.outputDir, fileName);
    const slice = parsed.pcmData.subarray(startF * bytesPerFrame, endF * bytesPerFrame);

    const sampleStep = 4;
    let sumSq = 0;
    let peak = 0;
    let count = 0;
    for (let f = startF; f < endF; f += sampleStep) {
      const baseByte = f * bytesPerFrame;
      let sample = 0;
      for (let c = 0; c < parsed.channels; c++) {
        sample += pcmView.getInt16(baseByte + c * bytesPerSample, true);
      }
      const norm = sample / parsed.channels / 32768;
      const absNorm = Math.abs(norm);
      if (absNorm > peak) peak = absNorm;
      sumSq += norm * norm;
      count++;
    }
    const rms = count > 0 ? Math.sqrt(sumSq / count) : 0;
    const rmsDb = rms > 1e-6 ? Number((20 * Math.log10(rms)).toFixed(1)) : -96;
    const peakDb = peak > 1e-6 ? Number((20 * Math.log10(peak)).toFixed(1)) : -96;

    chunks.push({
      fileName,
      filePath,
      startSec: startF / parsed.sampleRate,
      durationSec: (endF - startF) / parsed.sampleRate,
      rmsDb,
      peakDb,
    });
    writeTasks.push(() =>
      writeFile(filePath, buildWavBytes(slice, parsed.sampleRate, parsed.channels, parsed.bitsPerSample)),
    );
  }

  await runWithConcurrency(writeTasks, 32);
  return { chunks, totalDurationSec };
}

/**
 * Slices a 16-bit PCM WAV strictly along VAD speech regions so untimed ASR models
 * (such as Qwen3-ASR 0.6B) skip pure silence/BGM, finish 2+ hour movies rapidly,
 * and emit naturally timed utterance segments without repetition loops.
 */
export async function sliceWavByRegions(
  options: SliceWavByRegionsOptions,
): Promise<{ chunks: WavChunkInfo[]; totalDurationSec: number }> {
  const mergeGapSec = options.mergeGapSec ?? 0.12;
  const maxRegionSec = options.maxRegionSec ?? 12.0;

  const rawBuf = await readFile(options.wavPath);
  const parsed = parsePcmWav(rawBuf);

  const bytesPerSample = parsed.bitsPerSample / 8;
  const bytesPerFrame = parsed.channels * bytesPerSample;
  const totalFrames = Math.floor(parsed.pcmData.byteLength / bytesPerFrame);
  const totalDurationSec = totalFrames / parsed.sampleRate;

  const pcmView = new DataView(
    parsed.pcmData.buffer,
    parsed.pcmData.byteOffset,
    parsed.pcmData.byteLength,
  );

  // Normalize, sort, and merge tiny gaps while keeping clips <= maxRegionSec
  const sorted = options.regions
    .map((r) => ({
      start: Math.max(0, Math.min(totalDurationSec, r.start)),
      end: Math.max(0, Math.min(totalDurationSec, r.end)),
    }))
    .filter((r) => r.end - r.start >= 0.12)
    .sort((a, b) => a.start - b.start || a.end - b.end);

  const merged: WavRegionSpec[] = [];
  for (const r of sorted) {
    const prev = merged[merged.length - 1];
    if (prev && r.start - prev.end < mergeGapSec && r.end - prev.start <= maxRegionSec) {
      prev.end = Math.max(prev.end, r.end);
    } else {
      merged.push({ start: r.start, end: r.end });
    }
  }

  if (existsSync(options.outputDir)) {
    rmSync(options.outputDir, { recursive: true, force: true });
  }
  mkdirSync(options.outputDir, { recursive: true });

  const chunks: WavChunkInfo[] = [];
  const writeTasks: Array<() => Promise<void>> = [];

  for (let i = 0; i < merged.length; i++) {
    const reg = merged[i];
    const startF = Math.max(0, Math.floor(reg.start * parsed.sampleRate));
    const endF = Math.min(totalFrames, Math.ceil(reg.end * parsed.sampleRate));
    if (endF - startF < Math.floor(0.1 * parsed.sampleRate)) continue;

    const fileName = `region_${String(i).padStart(4, '0')}.wav`;
    const filePath = path.join(options.outputDir, fileName);
    const slice = parsed.pcmData.subarray(startF * bytesPerFrame, endF * bytesPerFrame);

    const sampleStep = 4;
    let sumSq = 0;
    let peak = 0;
    let count = 0;
    for (let f = startF; f < endF; f += sampleStep) {
      const baseByte = f * bytesPerFrame;
      let sample = 0;
      for (let c = 0; c < parsed.channels; c++) {
        sample += pcmView.getInt16(baseByte + c * bytesPerSample, true);
      }
      const norm = sample / parsed.channels / 32768;
      const absNorm = Math.abs(norm);
      if (absNorm > peak) peak = absNorm;
      sumSq += norm * norm;
      count++;
    }
    const rms = count > 0 ? Math.sqrt(sumSq / count) : 0;
    const rmsDb = rms > 1e-6 ? Number((20 * Math.log10(rms)).toFixed(1)) : -96;
    const peakDb = peak > 1e-6 ? Number((20 * Math.log10(peak)).toFixed(1)) : -96;

    chunks.push({
      fileName,
      filePath,
      startSec: startF / parsed.sampleRate,
      durationSec: (endF - startF) / parsed.sampleRate,
      rmsDb,
      peakDb,
    });
    writeTasks.push(() =>
      writeFile(filePath, buildWavBytes(slice, parsed.sampleRate, parsed.channels, parsed.bitsPerSample)),
    );
  }

  await runWithConcurrency(writeTasks, 32);
  return { chunks, totalDurationSec };
}
