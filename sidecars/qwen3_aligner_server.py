#!/usr/bin/env python3
"""
Lightweight local HTTP sidecar for Qwen3-ForcedAligner-0.6B (Apache-2.0).
Uses only Python stdlib http.server so no extra web framework is needed.

Endpoints:
  GET  /health  -> {"ok": true, "model": "Qwen3-ForcedAligner-0.6B", "device": "cuda"|"cpu"}
  POST /align   -> {"segments": [{"start": float, "end": float, "text": str, "tokens": [...]}]}
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
import threading
import traceback
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any

import numpy as np
import soundfile as sf
import torch

_MODEL = None
_DEVICE = "cpu"
_MODEL_DIR = ""
_LOCK = threading.Lock()


def detect_qwen_language(lang_code: str | None, text: str) -> str:
    code = (lang_code or "").lower().strip()
    if code in ("ja", "jp", "japanese"):
        return "Japanese"
    if code in ("en", "eng", "english"):
        return "English"
    if code in ("zh", "cn", "chinese"):
        return "Chinese"

    # Auto-detect from script
    if re.search(r"[\u3040-\u30ff]", text):
        return "Japanese"
    if re.search(r"[\u4e00-\u9fff]", text):
        return "Chinese"
    return "English"


def normalize_for_match(text: str) -> str:
    return re.sub(
        r"[\s\u3000、。！？!?…，,.;:：；「」『』（）()\[\]\"'“”‘’\-—~・·`]",
        "",
        text,
    ).lower()


def _preload_nagisa_unicode_safe() -> None:
    """
    DyNet (used by nagisa inside qwen-asr) calls ANSI fopen() on Windows and fails
    if the install path contains non-ASCII characters (e.g. `D:\\AI工具\\...`).
    Pass a relative filename while cwd is nagisa/data so it always loads cleanly.
    """
    import importlib.util
    import types

    spec = importlib.util.find_spec("nagisa")
    if not spec or not spec.submodule_search_locations:
        return
    nagisa_dir = spec.submodule_search_locations[0]
    data_dir = os.path.join(nagisa_dir, "data")
    if not os.path.isdir(data_dir):
        return
    try:
        nagisa_dir.encode("ascii")
        return  # Pure ASCII path works natively
    except UnicodeEncodeError:
        pass

    prev_cwd = os.getcwd()
    # Load nagisa/model.py directly by file path without triggering nagisa/__init__.py
    model_py = os.path.join(nagisa_dir, "model.py")
    tagger_py = os.path.join(nagisa_dir, "tagger.py")
    if os.path.exists(model_py) and os.path.exists(tagger_py):
        try:
            # Temporarily swap os.path.abspath or read nagisa/data via relative basename by
            # creating a tiny ASCII temp dir copy? Even simpler: pre-populate sys.modules['nagisa']
            # after replacing dy.ParameterCollection wrapper on the nagisa.model module!
            import types
            import dynet as dy  # type: ignore

            class _SafePC(dy.ParameterCollection):
                def populate(self, filename, key=""):
                    if isinstance(filename, str) and not filename.isascii() and os.path.exists(filename):
                        old = os.getcwd()
                        try:
                            os.chdir(os.path.dirname(filename))
                            return super().populate(os.path.basename(filename), key)
                        finally:
                            os.chdir(old)
                    return super().populate(filename, key)

            # Use a thin module proxy so `dy.ParameterCollection()` in nagisa.model uses _SafePC
            orig_pc = dy.ParameterCollection
            dy_proxy = types.SimpleNamespace(
                **{k: getattr(dy, k) for k in dir(dy) if not k.startswith("__")}
            )
            dy_proxy.ParameterCollection = _SafePC

            # Execute nagisa.model with patched `dy` BEFORE nagisa/__init__.py runs
            pkg = types.ModuleType("nagisa")
            pkg.__path__ = [nagisa_dir]
            pkg.__file__ = os.path.join(nagisa_dir, "__init__.py")
            sys.modules["nagisa"] = pkg

            mspec = importlib.util.spec_from_file_location("nagisa.model", model_py)
            if mspec and mspec.loader:
                mmod = importlib.util.module_from_spec(mspec)
                sys.modules["nagisa.model"] = mmod
                mspec.loader.exec_module(mmod)
                mmod.dy = dy_proxy

            tspec = importlib.util.spec_from_file_location("nagisa.tagger", tagger_py)
            if tspec and tspec.loader:
                tmod = importlib.util.module_from_spec(tspec)
                sys.modules["nagisa.tagger"] = tmod
                tspec.loader.exec_module(tmod)
                tagger = tmod.Tagger()
                pkg.tagger = tagger
                pkg.Tagger = tmod.Tagger
                pkg.tagging = tagger.tagging
                pkg.extract = tagger.extract
                pkg.decode = tagger.decode
                pkg.filter = tagger.filter
            _ = orig_pc
        finally:
            os.chdir(prev_cwd)


def load_model(model_dir: str) -> None:
    global _MODEL, _DEVICE, _MODEL_DIR
    _preload_nagisa_unicode_safe()
    from qwen_asr import Qwen3ForcedAligner

    _MODEL_DIR = model_dir
    if torch.cuda.is_available():
        _DEVICE = "cuda"
        dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
        device_map = "cuda:0"
    else:
        _DEVICE = "cpu"
        dtype = torch.float32
        device_map = "cpu"

    print(f"[qwen3-aligner] Loading {model_dir} on {device_map} ({dtype})...", flush=True)
    _MODEL = Qwen3ForcedAligner.from_pretrained(
        model_dir,
        dtype=dtype,
        device_map=device_map,
    )
    print(f"[qwen3-aligner] Ready on {_DEVICE}.", flush=True)


def load_mono_16k(wav_path: str) -> tuple[np.ndarray, int]:
    audio, sr = sf.read(wav_path, dtype="float32", always_2d=False)
    if audio.ndim > 1:
        audio = np.mean(audio, axis=1)
    if sr != 16000:
        import librosa

        audio = librosa.resample(audio, orig_sr=sr, target_sr=16000)
        sr = 16000
    return audio, sr


def clamp_tokens(raw_tokens: list[Any], offset_sec: float) -> list[dict[str, Any]]:
    tokens: list[dict[str, Any]] = []
    for w in raw_tokens:
        text = str(getattr(w, "text", ""))
        start = float(getattr(w, "start_time", 0.0)) + offset_sec
        end = float(getattr(w, "end_time", start)) + offset_sec
        start = max(0.0, start)
        end = max(start + 0.04, end)
        tokens.append({"text": text, "start": round(start, 3), "end": round(end, 3)})
    return tokens


def map_tokens_to_lines(
    lines: list[str],
    aligned_tokens: list[dict[str, Any]],
    fallback_starts: list[float] | None = None,
    fallback_ends: list[float] | None = None,
    speakers: list[int | None] | None = None,
) -> list[dict[str, Any]]:
    """
    Map Qwen3 word/char-level timestamps back onto exact original line texts
    WITHOUT modifying a single character of user script or ASR text.
    """
    if not lines:
        return []

    # Build character-level timestamp lookup from aligned tokens
    char_times: list[tuple[str, float, float]] = []
    for tok in aligned_tokens:
        norm = normalize_for_match(tok["text"])
        if not norm:
            continue
        dur = max(0.04, tok["end"] - tok["start"])
        step = dur / len(norm)
        for i, ch in enumerate(norm):
            char_times.append((ch, tok["start"] + i * step, tok["start"] + (i + 1) * step))

    # Build token cursor so each line claims its matching slice sequentially
    results: list[dict[str, Any]] = []
    char_cursor = 0
    total_chars = len(char_times)

    for idx, line in enumerate(lines):
        clean_line = line.strip()
        if not clean_line:
            continue
        target_norm = normalize_for_match(clean_line)
        target_len = len(target_norm)

        seg_start = fallback_starts[idx] if fallback_starts and idx < len(fallback_starts) else 0.0
        seg_end = fallback_ends[idx] if fallback_ends and idx < len(fallback_ends) else seg_start + 0.5
        seg_tokens: list[dict[str, Any]] = []

        if target_len > 0 and char_cursor < total_chars:
            slice_start = char_cursor
            slice_end = min(total_chars, char_cursor + target_len)
            # Mild drift correction: look ahead up to 3 chars if first char mismatches
            if slice_start < total_chars and char_times[slice_start][0] != target_norm[0]:
                for shift in range(1, min(4, total_chars - slice_start)):
                    if char_times[slice_start + shift][0] == target_norm[0]:
                        slice_start += shift
                        slice_end = min(total_chars, slice_start + target_len)
                        break

            if slice_end > slice_start:
                seg_start = char_times[slice_start][1]
                seg_end = max(seg_start + 0.04, char_times[slice_end - 1][2])
                char_cursor = slice_end

                # Collect raw aligned tokens overlapping [seg_start, seg_end]
                for tok in aligned_tokens:
                    if tok["end"] > seg_start - 0.01 and tok["start"] < seg_end + 0.01:
                        seg_tokens.append(tok)

        item: dict[str, Any] = {
            "text": clean_line,
            "start": round(max(0.0, seg_start), 3),
            "end": round(max(seg_start + 0.04, seg_end), 3),
        }
        if seg_tokens:
            item["tokens"] = seg_tokens
        if speakers and idx < len(speakers) and speakers[idx] is not None:
            item["speaker"] = speakers[idx]
        results.append(item)

    return results


def trim_active_audio_bounds(
    audio: np.ndarray,
    sr: int,
    start_sec: float,
    end_sec: float,
    pad_sec: float = 0.4,
    rel_ratio: float = 0.12,
    abs_floor: float = 0.008,
) -> tuple[float, float] | None:
    s_idx = max(0, int(start_sec * sr))
    e_idx = min(len(audio), int(end_sec * sr))
    clip = audio[s_idx:e_idx]
    frame_len = max(1, int(0.05 * sr))
    if len(clip) < frame_len:
        return None
    n_frames = len(clip) // frame_len
    trimmed = clip[: n_frames * frame_len].reshape(n_frames, frame_len)
    frame_rms = np.sqrt(np.mean(trimmed * trimmed, axis=1))
    peak_rms = float(np.max(frame_rms))
    if peak_rms < 0.004:
        return None
    thresh = max(abs_floor, peak_rms * rel_ratio)
    active_idx = np.where(frame_rms >= thresh)[0]
    if len(active_idx) == 0:
        return None
    first_frame = int(active_idx[0])
    last_frame = int(active_idx[-1])
    base_sec = s_idx / sr
    active_start = max(start_sec, base_sec + first_frame * 0.05 - pad_sec)
    active_end = min(end_sec, base_sec + (last_frame + 1) * 0.05 + pad_sec)
    if active_end <= active_start + 0.1:
        return None
    return (active_start, active_end)


def is_collapsed_alignment(raw_words: list[Any]) -> bool:
    if len(raw_words) == 0:
        return True
    if len(raw_words) >= 2:
        zero_dur_count = sum(
            1
            for w in raw_words
            if (float(getattr(w, "end_time", 0.0)) - float(getattr(w, "start_time", 0.0))) <= 0.02
        )
        span = float(getattr(raw_words[-1], "end_time", 0.0)) - float(
            getattr(raw_words[0], "start_time", 0.0)
        )
        if (zero_dur_count / len(raw_words) >= 0.6) or span < min(0.25, 0.04 * len(raw_words)):
            return True
    return False


def distribute_lines_proportionally(
    lines: list[str],
    start_sec: float,
    end_sec: float,
    speakers: list[int | None] | None = None,
) -> list[dict[str, Any]]:
    clean_items = [(idx, ln.strip()) for idx, ln in enumerate(lines) if ln.strip()]
    if not clean_items:
        return []
    total_span = max(0.08 * len(clean_items), end_sec - start_sec)
    weights = [max(1, len(normalize_for_match(ln))) for _, ln in clean_items]
    total_weight = float(sum(weights))
    cursor = start_sec
    results: list[dict[str, Any]] = []
    for (orig_idx, clean_line), w in zip(clean_items, weights):
        dur = max(0.04, total_span * (w / total_weight))
        item: dict[str, Any] = {
            "text": clean_line,
            "start": round(max(0.0, cursor), 3),
            "end": round(max(cursor + 0.04, cursor + dur), 3),
        }
        if speakers and orig_idx < len(speakers) and speakers[orig_idx] is not None:
            item["speaker"] = speakers[orig_idx]
        results.append(item)
        cursor += dur
    return results


def align_window(
    audio: np.ndarray,
    sr: int,
    start_sec: float,
    end_sec: float,
    lines: list[str],
    language: str,
    fallback_starts: list[float] | None = None,
    fallback_ends: list[float] | None = None,
    speakers: list[int | None] | None = None,
    trim_silence: bool = False,
) -> list[dict[str, Any]]:
    if trim_silence:
        bounds = trim_active_audio_bounds(audio, sr, start_sec, end_sec)
        if bounds is None:
            return []
        start_sec, end_sec = bounds

    s_idx = max(0, int(start_sec * sr))
    e_idx = min(len(audio), int(end_sec * sr))
    if e_idx - s_idx < int(0.1 * sr):
        return map_tokens_to_lines(lines, [], fallback_starts, fallback_ends, speakers)

    clip = audio[s_idx:e_idx]
    if language == "English":
        joiner = ". "
    else:
        joiner = "。"
    cleaned_lines = [line.strip().rstrip("。．.") if language != "English" else line.strip() for line in lines if line.strip()]
    joined_text = joiner.join(cleaned_lines)
    if not joined_text:
        return []

    with _LOCK:
        results = _MODEL.align(
            audio=(clip, sr),
            text=joined_text,
            language=language,
        )

    raw_words = results[0] if results else []
    if is_collapsed_alignment(raw_words):
        if trim_silence:
            tighter = trim_active_audio_bounds(
                audio, sr, start_sec, end_sec, pad_sec=0.25, rel_ratio=0.22, abs_floor=0.015
            )
            if tighter is not None:
                start_sec, end_sec = tighter
                s_idx = max(0, int(start_sec * sr))
                e_idx = min(len(audio), int(end_sec * sr))
                if e_idx - s_idx >= int(0.1 * sr):
                    clip = audio[s_idx:e_idx]
                    with _LOCK:
                        results = _MODEL.align(
                            audio=(clip, sr),
                            text=joined_text,
                            language=language,
                        )
                    raw_words = results[0] if results else []
        if is_collapsed_alignment(raw_words):
            return distribute_lines_proportionally(lines, start_sec, end_sec, speakers)

    tokens = clamp_tokens(raw_words, s_idx / sr)
    return map_tokens_to_lines(lines, tokens, fallback_starts, fallback_ends, speakers)


def align_single_segment(
    audio: np.ndarray,
    sr: int,
    total_dur: float,
    seg: dict[str, Any],
    language: str,
    preserve_line_count: bool = False,
) -> dict[str, Any]:
    text = str(seg.get("text", "")).strip()
    orig_start = max(0.0, float(seg.get("start", 0.0)))
    orig_end = max(orig_start + 0.04, float(seg.get("end", orig_start + 0.5)))

    def _fallback() -> dict[str, Any]:
        return {**seg, "start": round(orig_start, 3), "end": round(orig_end, 3)}

    if not text:
        return _fallback()

    if preserve_line_count:
        norm_len = len(normalize_for_match(text))
        if norm_len <= 3:
            pad_before, pad_after = 0.7, 0.5
        else:
            pad_before, pad_after = 1.2, 1.0
    else:
        pad_before, pad_after = 0.9, 0.6

    pad_start = max(0.0, orig_start - pad_before)
    pad_end = min(total_dur, orig_end + pad_after)
    s_idx = int(pad_start * sr)
    e_idx = int(pad_end * sr)
    if e_idx - s_idx < int(0.1 * sr):
        return _fallback()

    clip = audio[s_idx:e_idx]
    with _LOCK:
        results = _MODEL.align(audio=(clip, sr), text=text, language=language)
    raw_words = results[0] if results else []
    if not raw_words or is_collapsed_alignment(raw_words):
        return _fallback()
    tokens = clamp_tokens(raw_words, pad_start)
    if not tokens or (
        len(normalize_for_match(text)) >= 6 and (tokens[-1]["end"] - tokens[0]["start"]) < 0.08
    ):
        return _fallback()

    aligned_start = tokens[0]["start"]
    aligned_end = max(aligned_start + 0.04, tokens[-1]["end"])
    orig_dur = orig_end - orig_start
    aligned_dur = aligned_end - aligned_start
    if orig_dur >= 1.5 and aligned_dur < orig_dur * 0.35:
        return _fallback()

    item: dict[str, Any] = {
        "text": text,
        "start": round(aligned_start, 3),
        "end": round(aligned_end, 3),
        "tokens": tokens,
    }
    if seg.get("speaker") is not None:
        item["speaker"] = seg["speaker"]
    if isinstance(seg.get("translation"), str) and seg["translation"].strip():
        item["translation"] = seg["translation"]
    return item


def split_sentences_for_align(text: str, language: str) -> list[str]:
    cleaned = text.strip()
    if not cleaned:
        return []
    if language == "English":
        # Prefer splitting AFTER a closing quote when one follows [.!?]
        parts = re.split(r'(?<=[.!?]["\'”’])\s+|(?<=[.!?])\s+', cleaned)
    else:
        parts = re.split(r'(?<=[。！？!?]["”’」』）])\s*|(?<=[。！？!?])\s*', cleaned)
    lines = [p.strip() for p in parts if p.strip()]
    return lines if lines else [cleaned]


def handle_align_request(payload: dict[str, Any]) -> list[dict[str, Any]]:
    audio_wav_path = payload.get("audioWavPath", "")
    if not audio_wav_path or not os.path.exists(audio_wav_path):
        raise FileNotFoundError(f"Audio WAV not found: {audio_wav_path}")

    raw_segments = payload.get("segments") or []
    reference_text = (payload.get("referenceText") or "").strip()
    preserve_line_count = bool(payload.get("preserveLineCount", False))
    lang_code = payload.get("language") or "auto"
    is_auto = (lang_code or "").lower().strip() in ("", "auto")

    audio, sr = load_mono_16k(audio_wav_path)
    total_dur = len(audio) / sr

    # Mode A: Script forced alignment (user supplied referenceText — preserve every character!)
    if reference_text:
        lines = [ln.strip() for ln in reference_text.splitlines() if ln.strip()]
        if not lines:
            return []
        lang = detect_qwen_language(lang_code, reference_text)

        # Short/medium audio (<= 270s): align the whole clip at once
        if total_dur <= 270.0:
            return align_window(audio, sr, 0.0, total_dur, lines, lang)

        # Long audio (> 270s): partition lines proportionally across time windows
        max_win = 220.0
        n_windows = max(2, int(np.ceil(total_dur / max_win)))
        win_boundaries = np.linspace(0.0, total_dur, n_windows + 1)

        line_weights = np.array([max(1, len(normalize_for_match(ln))) for ln in lines], dtype=np.float64)
        cum_weight = np.cumsum(line_weights) / np.sum(line_weights)

        out: list[dict[str, Any]] = []
        line_start_idx = 0
        for w in range(n_windows):
            t0 = float(win_boundaries[w])
            t1 = float(win_boundaries[w + 1])
            if w == n_windows - 1:
                line_end_idx = len(lines)
            else:
                target_ratio = t1 / total_dur
                line_end_idx = int(np.searchsorted(cum_weight, target_ratio, side="right"))
                line_end_idx = max(line_start_idx, min(len(lines), line_end_idx))

            chunk_lines = lines[line_start_idx:line_end_idx]
            if chunk_lines:
                pad_t0 = max(0.0, t0 - (4.0 if w > 0 else 0.0))
                pad_t1 = min(total_dur, t1 + (4.0 if w < n_windows - 1 else 0.0))
                win_lang = detect_qwen_language("auto", "\n".join(chunk_lines)) if is_auto else lang
                out.extend(align_window(audio, sr, pad_t0, pad_t1, chunk_lines, win_lang))
            line_start_idx = line_end_idx
        return out

    # Mode B: Refine ASR segments.
    # - Short single-sentence segments (from Haas/Parakeet): align individually with +-0.6s padding.
    # - Long or multi-sentence coarse chunks (from Qwen3-ASR): split by punctuation, align chunk window,
    #   and clamp any cross-silence stretch so every sentence hugs actual speech.
    if not raw_segments:
        return []

    sample_text = " ".join(str(s.get("text", "")) for s in raw_segments[:20])
    fixed_lang = detect_qwen_language(lang_code, sample_text)

    out_segments: list[dict[str, Any]] = []
    for seg in raw_segments:
        seg_start = max(0.0, float(seg.get("start", 0.0)))
        seg_end = min(total_dur, max(seg_start + 0.05, float(seg.get("end", seg_start + 0.5))))
        seg_dur = seg_end - seg_start
        seg_text = str(seg.get("text", "")).strip()
        if not seg_text:
            continue

        seg_lang = detect_qwen_language("auto", seg_text) if is_auto else fixed_lang
        sub_lines = split_sentences_for_align(seg_text, seg_lang)
        if not preserve_line_count and (seg_dur > 12.0 or len(sub_lines) > 1):
            pad_s = max(0.0, seg_start - 0.5)
            pad_e = min(total_dur, seg_end + 0.5)
            aligned_chunk = align_window(audio, sr, pad_s, pad_e, sub_lines, seg_lang, trim_silence=True)
            # Clamp overly stretched sentences across long silences (e.g. > 8s for a tiny line)
            for item in aligned_chunk:
                t_len = max(1, len(normalize_for_match(item["text"])))
                max_plausible = max(3.5, t_len * (0.22 if seg_lang == "English" else 0.45))
                if item["end"] - item["start"] > max_plausible and item.get("tokens"):
                    toks = item["tokens"]
                    best_start = toks[0]["start"]
                    best_end = toks[-1]["end"]
                    for k in range(len(toks) - 1):
                        if toks[k + 1]["start"] - toks[k]["end"] > 1.8:
                            left_count = k + 1
                            right_count = len(toks) - (k + 1)
                            if right_count >= left_count:
                                best_start = toks[k + 1]["start"]
                            else:
                                best_end = toks[k]["end"]
                    if best_end > best_start + 0.08:
                        item["start"] = round(best_start, 3)
                        item["end"] = round(best_end, 3)
                # Strip overlapping window tokens so downstream exporter never re-splits across neighbors
                item.pop("tokens", None)
                out_segments.append(item)
        else:
            single = align_single_segment(
                audio, sr, total_dur, seg, seg_lang, preserve_line_count=preserve_line_count
            )
            single.pop("tokens", None)
            out_segments.append(single)

    return out_segments


class AlignHandler(BaseHTTPRequestHandler):
    def _send_json(self, code: int, payload: dict[str, Any]) -> None:
        raw = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(raw)))
        self.end_headers()
        self.wfile.write(raw)

    def log_message(self, format: str, *args: Any) -> None:
        # Suppress noisy per-request logs
        pass

    def do_GET(self) -> None:
        if self.path.rstrip("/") == "/health":
            self._send_json(
                200,
                {
                    "ok": _MODEL is not None,
                    "model": "Qwen3-ForcedAligner-0.6B",
                    "device": _DEVICE,
                    "modelDir": _MODEL_DIR,
                },
            )
            return
        self._send_json(404, {"error": "Not found"})

    def do_POST(self) -> None:
        if self.path.rstrip("/") != "/align":
            self._send_json(404, {"error": "Not found"})
            return
        try:
            length = int(self.headers.get("Content-Length", "0"))
            raw = self.rfile.read(length) if length > 0 else b"{}"
            payload = json.loads(raw.decode("utf-8"))
            segments = handle_align_request(payload)
            self._send_json(200, {"segments": segments})
        except Exception as exc:
            traceback.print_exc()
            self._send_json(500, {"error": str(exc)})


def main() -> None:
    parser = argparse.ArgumentParser(description="Qwen3-ForcedAligner-0.6B HTTP Sidecar")
    parser.add_argument("--model-dir", required=True, help="Local directory of Qwen3-ForcedAligner-0.6B")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=18787)
    args = parser.parse_args()

    load_model(args.model_dir)
    server = ThreadingHTTPServer((args.host, args.port), AlignHandler)
    print(f"[qwen3-aligner] Listening on http://{args.host}:{args.port}", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
