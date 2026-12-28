#!/usr/bin/env python3
"""
Offline FunASR Paraformer-zh worker for VoxCue.
Loads local Paraformer-zh + FSMN-VAD + CT-Punc models, runs fast non-autoregressive
Chinese ASR with native sentence and char/word timestamps, writes UTF-8 JSON, and exits
so 100% of GPU VRAM is released immediately.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
import time
from typing import Any


ASR_MODEL_ID = "iic/speech_paraformer-large-vad-punc_asr_nat-zh-cn-16k-common-vocab8404-pytorch"
VAD_MODEL_ID = "iic/speech_fsmn_vad_zh-cn-16k-common-pytorch"
PUNC_MODEL_ID = "iic/punc_ct-transformer_cn-en-common-vocab471067-large"


def emit_progress(percent: int, message: str) -> None:
    print(f"[funasr] PROGRESS {percent} {message}", file=sys.stderr, flush=True)


def resolve_local_model_dir(models_root: str, model_id: str) -> str:
    org, name = model_id.split("/", 1)
    candidates = [
        os.path.join(models_root, "models", f"{org}--{name}", "snapshots", "master"),
        os.path.join(models_root, f"{org}--{name}", "snapshots", "master"),
        os.path.join(models_root, org, name),
        os.path.join(models_root, "models", org, name),
        os.path.join(models_root, "hub", org, name),
        os.path.join(models_root, name),
    ]
    for c in candidates:
        if os.path.isdir(c) and (
            os.path.exists(os.path.join(c, "config.yaml"))
            or os.path.exists(os.path.join(c, "configuration.json"))
            or os.path.exists(os.path.join(c, "config.json"))
        ):
            return c
    raise FileNotFoundError(
        f"未找到本地 FunASR 模型 {model_id}（已检查目录：{models_root}）"
    )


def split_text_to_units(text: str) -> list[str]:
    """
    Split Chinese/mixed text into timestamp units:
    - Each CJK character is 1 unit
    - Each contiguous Latin/digit run is 1 unit
    - Trailing/leading punctuation attaches to its neighboring unit so timestamps stay aligned
    """
    raw_matches = list(
        re.finditer(
            r"[\u4e00-\u9fff\u3400-\u4dbf\uf900-\ufaff]|[A-Za-z0-9]+(?:'[A-Za-z]+)?|[^\s]",
            text,
        )
    )
    units: list[str] = []
    leading_punct = ""
    for m in raw_matches:
        ch = m.group(0)
        is_substantive = bool(
            re.match(r"[\u4e00-\u9fff\u3400-\u4dbf\uf900-\ufaffA-Za-z0-9]", ch)
        )
        if is_substantive:
            units.append(leading_punct + ch)
            leading_punct = ""
        else:
            if units:
                units[-1] += ch
            else:
                leading_punct += ch
    if leading_punct and units:
        units[0] = leading_punct + units[0]
    return units


def map_timestamps_to_tokens(
    text: str, raw_ts: list[Any] | None, fallback_start_s: float, fallback_end_s: float
) -> list[dict[str, Any]]:
    units = split_text_to_units(text)
    if not units:
        return []

    valid_ts: list[tuple[float, float]] = []
    for pair in raw_ts or []:
        if isinstance(pair, (list, tuple)) and len(pair) >= 2:
            st = max(0.0, float(pair[0]) / 1000.0)
            ed = max(st + 0.02, float(pair[1]) / 1000.0)
            valid_ts.append((st, ed))

    tokens: list[dict[str, Any]] = []
    if len(valid_ts) == len(units):
        for u, (st, ed) in zip(units, valid_ts):
            tokens.append({"text": u, "start": round(st, 3), "end": round(ed, 3)})
        return tokens

    if valid_ts:
        # Gracefully interpolate across unit positions when punctuation/tokenization shifts counts
        n_u = len(units)
        n_t = len(valid_ts)
        for i, u in enumerate(units):
            idx0 = min(n_t - 1, int(i * n_t / n_u))
            idx1 = min(n_t - 1, max(idx0, int(((i + 1) * n_t - 1) / n_u)))
            st = valid_ts[idx0][0]
            ed = max(st + 0.02, valid_ts[idx1][1])
            tokens.append({"text": u, "start": round(st, 3), "end": round(ed, 3)})
        return tokens

    # Fallback: spread evenly inside the sentence span
    span = max(0.04 * len(units), fallback_end_s - fallback_start_s)
    step = span / len(units)
    for i, u in enumerate(units):
        st = fallback_start_s + i * step
        tokens.append({"text": u, "start": round(st, 3), "end": round(st + step, 3)})
    return tokens


def get_wav_duration_sec(wav_path: str) -> float:
    import wave

    with wave.open(wav_path, "rb") as wf:
        frames = wf.getnframes()
        rate = wf.getframerate()
        return frames / float(rate) if rate > 0 else 0.0


def main() -> None:
    parser = argparse.ArgumentParser(description="Offline FunASR Paraformer-zh Worker")
    parser.add_argument("--wav", required=True, help="Path to 16kHz mono PCM WAV")
    parser.add_argument("--models-root", required=True, help="Local directory containing FunASR models")
    parser.add_argument("--out-json", required=True, help="Output JSON path")
    parser.add_argument("--device", default="auto", help="cuda:0 | cpu | auto")
    args = parser.parse_args()

    if not os.path.exists(args.wav):
        raise FileNotFoundError(f"找不到音频文件：{args.wav}")

    # Enforce 100% offline cache root inside configured models directory (never C:\)
    os.environ["MODELSCOPE_CACHE"] = args.models_root
    os.environ["HF_HOME"] = args.models_root
    os.environ["DISABLE_MODEL_SOURCE_CHECK"] = "True"

    emit_progress(28, "正在定位本地 Paraformer-zh 中文模型…")
    asr_dir = resolve_local_model_dir(args.models_root, ASR_MODEL_ID)
    vad_dir = resolve_local_model_dir(args.models_root, VAD_MODEL_ID)
    punc_dir = resolve_local_model_dir(args.models_root, PUNC_MODEL_ID)

    import torch

    if args.device == "auto":
        device = "cuda:0" if torch.cuda.is_available() else "cpu"
    else:
        device = args.device

    emit_progress(32, f"正在加载 Paraformer-zh 中文引擎（{'GPU' if device.startswith('cuda') else 'CPU'}）…")
    t_load0 = time.perf_counter()
    from funasr import AutoModel

    model = AutoModel(
        model=asr_dir,
        vad_model=vad_dir,
        punc_model=punc_dir,
        device=device,
        disable_update=True,
        disable_pbar=True,
        disable_log=True,
    )
    load_ms = round((time.perf_counter() - t_load0) * 1000)

    audio_dur = get_wav_duration_sec(args.wav)
    emit_progress(45, f"Paraformer-zh 极速听写与打轴中（音频 {audio_dur/60:.1f} 分钟）…")

    t_proc0 = time.perf_counter()
    res = model.generate(
        input=args.wav,
        batch_size_s=300,
        sentence_timestamp=True,
    )
    proc_ms = max(1, round((time.perf_counter() - t_proc0) * 1000))
    rtfx = round(audio_dur / (proc_ms / 1000.0), 1) if audio_dur > 0 else 0.0

    emit_progress(84, f"中文识别完成（RTFx {rtfx}x），正在整理句级时间轴…")

    segments: list[dict[str, Any]] = []
    all_tokens: list[dict[str, Any]] = []
    full_texts: list[str] = []

    if res and isinstance(res, list) and isinstance(res[0], dict):
        item = res[0]
        sentence_info = item.get("sentence_info") or []
        if sentence_info:
            for s in sentence_info:
                txt = str(s.get("text", "")).strip()
                if not txt:
                    continue
                st = max(0.0, float(s.get("start", 0)) / 1000.0)
                ed = max(st + 0.04, float(s.get("end", int(st * 1000) + 40)) / 1000.0)
                toks = map_timestamps_to_tokens(txt, s.get("timestamp"), st, ed)
                if toks:
                    st = toks[0]["start"]
                    ed = max(st + 0.04, toks[-1]["end"])
                seg: dict[str, Any] = {
                    "text": txt,
                    "start": round(st, 3),
                    "end": round(ed, 3),
                    "language": "zh",
                }
                if toks:
                    seg["tokens"] = toks
                    all_tokens.extend(toks)
                segments.append(seg)
                full_texts.append(txt)
        else:
            txt = str(item.get("text", "")).strip()
            raw_ts = item.get("timestamp") or []
            if txt:
                st = max(0.0, float(raw_ts[0][0]) / 1000.0) if raw_ts else 0.0
                ed = (
                    max(st + 0.04, float(raw_ts[-1][1]) / 1000.0)
                    if raw_ts
                    else max(st + 0.1, audio_dur)
                )
                toks = map_timestamps_to_tokens(txt, raw_ts, st, ed)
                seg = {
                    "text": txt,
                    "start": round(st, 3),
                    "end": round(ed, 3),
                    "language": "zh",
                }
                if toks:
                    seg["tokens"] = toks
                    all_tokens.extend(toks)
                segments.append(seg)
                full_texts.append(txt)

    payload = {
        "file": args.wav,
        "model": "paraformer-zh",
        "language": "zh",
        "text": "".join(full_texts),
        "segments": segments,
        "tokens": all_tokens,
        "stats": {
            "loadTimeMs": load_ms,
            "audioDurationSec": round(audio_dur, 2),
            "processTimeMs": proc_ms,
            "rtfx": rtfx,
            "device": device,
        },
    }

    os.makedirs(os.path.dirname(os.path.abspath(args.out_json)), exist_ok=True)
    with open(args.out_json, "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False)

    print(
        f"[funasr] Done: {audio_dur:.2f} s in {proc_ms/1000:.2f} s, RTFx {rtfx}, {len(segments)} sentences",
        file=sys.stderr,
        flush=True,
    )


if __name__ == "__main__":
    main()
