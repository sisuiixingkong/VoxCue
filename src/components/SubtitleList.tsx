import { Crosshair, Languages, Merge, Play, RotateCcw, Search, Sparkles, Trash2 } from 'lucide-react';
import { useEffect, useMemo, useRef, useState } from 'react';
import type { LlmTaskProgress, SubtitleSegment } from '../../core/types';
import { formatDisplayTime } from '../utils/time';

interface SubtitleListProps {
  segments: SubtitleSegment[];
  activeIndex: number;
  modelName?: string;
  alignerId?: string;
  llmBusyMode: 'proofread' | 'translate' | null;
  llmProgress: LlmTaskProgress | null;
  realignBusy: boolean;
  isCrossLingual: boolean;
  canUndoAi: boolean;
  proofreadDiffs: Record<number, string>;
  onRunLlm: (mode: 'proofread' | 'translate') => void;
  onCancelLlm: () => void;
  onRealignCurrent: () => void;
  onUndoAi: () => void;
  onClearTranslations: () => void;
  onRevertProofreadLine: (index: number) => void;
  onPlaySegment: (index: number) => void;
  onUpdateText: (index: number, text: string) => void;
  onUpdateTranslation: (index: number, translation: string) => void;
  onNudgeTime: (index: number, field: 'start' | 'end', deltaSec: number) => void;
  onMergeNext: (index: number) => void;
  onDelete: (index: number) => void;
}

export default function SubtitleList({
  segments,
  activeIndex,
  modelName,
  alignerId,
  llmBusyMode,
  llmProgress,
  realignBusy,
  isCrossLingual,
  canUndoAi,
  proofreadDiffs,
  onRunLlm,
  onCancelLlm,
  onRealignCurrent,
  onUndoAi,
  onClearTranslations,
  onRevertProofreadLine,
  onPlaySegment,
  onUpdateText,
  onUpdateTranslation,
  onNudgeTime,
  onMergeNext,
  onDelete,
}: SubtitleListProps) {
  const [query, setQuery] = useState('');
  const [followScroll, setFollowScroll] = useState(true);
  const [onlyChanged, setOnlyChanged] = useState(false);
  const listRef = useRef<HTMLDivElement | null>(null);
  const rowRefs = useRef<Map<number, HTMLDivElement>>(new Map());
  const scrollAnimRef = useRef<number | null>(null);

  const stopScrollAnim = () => {
    if (scrollAnimRef.current !== null) {
      cancelAnimationFrame(scrollAnimRef.current);
      scrollAnimRef.current = null;
    }
  };

  useEffect(() => stopScrollAnim, []);

  const changedCount = Object.keys(proofreadDiffs).length;

  useEffect(() => {
    if (changedCount === 0 && onlyChanged) {
      setOnlyChanged(false);
    }
  }, [changedCount, onlyChanged]);

  const hasTranslations = useMemo(
    () => segments.some((s) => Boolean(s.translation && s.translation.trim())),
    [segments],
  );

  const filtered = useMemo(() => {
    const q = query.trim().toLowerCase();
    return segments
      .map((seg, index) => ({ seg, index }))
      .filter(({ seg, index }) => {
        if (onlyChanged && proofreadDiffs[index] === undefined) return false;
        if (!q) return true;
        const orig = proofreadDiffs[index] ?? '';
        return (
          seg.text.toLowerCase().includes(q) ||
          (seg.translation ?? '').toLowerCase().includes(q) ||
          orig.toLowerCase().includes(q)
        );
      });
  }, [segments, query, onlyChanged, proofreadDiffs]);

  useEffect(() => {
    if (!followScroll || activeIndex < 0) return;
    const container = listRef.current;
    const el = rowRefs.current.get(activeIndex);
    if (!container || !el) return;

    stopScrollAnim();

    const cRect = container.getBoundingClientRect();
    const eRect = el.getBoundingClientRect();
    const maxScroll = Math.max(0, container.scrollHeight - container.clientHeight);
    const rawTarget =
      container.scrollTop +
      (eRect.top - cRect.top) -
      container.clientHeight * 0.42 +
      eRect.height / 2;
    const targetTop = Math.max(0, Math.min(maxScroll, rawTarget));
    const startTop = container.scrollTop;
    const delta = targetTop - startTop;
    if (Math.abs(delta) < 4) return;

    if (window.matchMedia('(prefers-reduced-motion: reduce)').matches) {
      container.scrollTop = targetTop;
      return;
    }

    const duration = Math.abs(delta) > container.clientHeight * 2 ? 320 : 260;
    const startedAt = performance.now();
    const step = (now: number) => {
      const t = Math.min(1, (now - startedAt) / duration);
      const eased = 1 - Math.pow(1 - t, 3);
      container.scrollTop = startTop + delta * eased;
      if (t < 1) {
        scrollAnimRef.current = requestAnimationFrame(step);
      } else {
        container.scrollTop = targetTop;
        scrollAnimRef.current = null;
      }
    };
    scrollAnimRef.current = requestAnimationFrame(step);
  }, [activeIndex, followScroll]);

  return (
    <div className="subtitle-card">
      <div className="subtitle-toolbar">
        <div className="stat-pills">
          <span className="stat-pill good">共 {segments.length} 行</span>
          {modelName && <span className="stat-pill">听写：{modelName}</span>}
          {alignerId && (
            <span className="stat-pill">
              对齐：{alignerId === 'passthrough' ? '原生校准' : alignerId}
            </span>
          )}
          <button
            type="button"
            className="subtitle-ai-btn"
            disabled={realignBusy || llmBusyMode !== null || segments.length === 0}
            title="调用第三方 LLM API 修正错字、专有名词与标点（不改动时间轴）"
            onClick={() => onRunLlm('proofread')}
          >
            <Sparkles size={12} /> AI 校对
          </button>
          <button
            type="button"
            className="subtitle-ai-btn"
            disabled={realignBusy || llmBusyMode !== null || segments.length === 0}
            title="调用第三方 LLM API 生成双语字幕（导出 ASS/SRT 时自动双语排版）"
            onClick={() => onRunLlm('translate')}
          >
            <Languages size={12} /> AI 翻译
          </button>
          <button
            type="button"
            className="subtitle-ai-btn"
            disabled={realignBusy || llmBusyMode !== null || segments.length === 0}
            title={
              isCrossLingual
                ? '保持当前中文/外文字幕原文不变，按视频人声起止自动修偏轴并逐句精调时间轴'
                : '不重新听写，按当前右侧台词（含手改与 AI 校对结果）用 Qwen3 重新精准对齐时间轴，并保留译文'
            }
            onClick={onRealignCurrent}
          >
            <Crosshair size={12} /> {isCrossLingual ? '跨语种调轴' : '按字重对齐'}
          </button>
          {changedCount > 0 && (
            <button
              type="button"
              className={`subtitle-ai-btn ${onlyChanged ? 'active' : ''}`}
              title="只显示本次 AI 校对改动过的字幕行，方便逐句复核"
              onClick={() => setOnlyChanged((v) => !v)}
            >
              仅看已改 ({changedCount})
            </button>
          )}
          {canUndoAi && llmBusyMode === null && !realignBusy && (
            <button
              type="button"
              className="subtitle-ai-btn"
              title="撤销上一次 AI 校对、翻译或重对齐结果"
              onClick={onUndoAi}
            >
              <RotateCcw size={12} /> 撤销上一步
            </button>
          )}
          {hasTranslations && llmBusyMode === null && !realignBusy && (
            <button
              type="button"
              className="subtitle-ai-btn"
              title="清除全部译文（恢复单语字幕）"
              onClick={onClearTranslations}
            >
              清除译文
            </button>
          )}
        </div>

        <div className="subtitle-controls">
          <label className="follow-toggle">
            <input
              type="checkbox"
              checked={followScroll}
              onChange={(e) => setFollowScroll(e.target.checked)}
            />
            跟随播放
          </label>
          <div style={{ position: 'relative', display: 'flex', alignItems: 'center' }}>
            <Search
              size={14}
              style={{ position: 'absolute', left: 9, color: 'var(--text-subtle)', pointerEvents: 'none' }}
            />
            <input
              type="search"
              className="search-input"
              style={{ paddingLeft: 28 }}
              placeholder="搜索台词…"
              value={query}
              onChange={(e) => setQuery(e.target.value)}
            />
          </div>
        </div>
      </div>

      {llmBusyMode && (
        <div className="subtitle-ai-progress">
          <progress
            className="app-progress"
            value={llmProgress && llmProgress.percent > 0 ? llmProgress.percent : undefined}
            max={100}
            aria-label="AI 字幕处理进度"
          />
          <div className="progress-meta" role="status" aria-live="polite">
            <span className="progress-msg">
              {llmProgress?.message ?? (llmBusyMode === 'proofread' ? '正在 AI 校对…' : '正在 AI 翻译…')}
            </span>
            <button
              type="button"
              className="btn-icon"
              style={{ fontSize: 12, color: 'var(--danger)' }}
              onClick={onCancelLlm}
            >
              取消
            </button>
          </div>
        </div>
      )}

      <div
        ref={listRef}
        className="subtitle-scroll scroller"
        onWheel={stopScrollAnim}
        onPointerDown={stopScrollAnim}
      >
        {filtered.length === 0 ? (
          <div style={{ textAlign: 'center', color: 'var(--text-subtle)', padding: '36px 0' }}>
            没有匹配的字幕行
          </div>
        ) : (
          filtered.map(({ seg, index }, renderPos) => {
            const isActive = index === activeIndex;
            const origText = proofreadDiffs[index];
            const dur = Math.max(0, seg.end - seg.start);
            const durWarn = dur < 0.3 || dur > 7.0;
            // Skip content-visibility on initial above-the-fold rows for snappy initial paint
            const deferredClass = renderPos >= 15 ? 'sub-row-deferred' : '';
            return (
              <div
                key={index}
                ref={(node) => {
                  if (node) rowRefs.current.set(index, node);
                  else rowRefs.current.delete(index);
                }}
                className={`sub-row ${deferredClass} ${isActive ? 'active' : ''} ${origText !== undefined ? 'modified' : ''}`}
              >
                <span className="sub-idx">{index + 1}</span>

                <div className="sub-times">
                  <div className="time-nudge-row" title="开始时间微调（±50ms）">
                    <button
                      type="button"
                      className="nudge-btn"
                      onClick={() => onNudgeTime(index, 'start', -0.05)}
                    >
                      -
                    </button>
                    <span className="time-val">{formatDisplayTime(seg.start)}</span>
                    <button
                      type="button"
                      className="nudge-btn"
                      onClick={() => onNudgeTime(index, 'start', 0.05)}
                    >
                      +
                    </button>
                  </div>
                  <div className="time-nudge-row" title="结束时间微调（±50ms）">
                    <button
                      type="button"
                      className="nudge-btn"
                      onClick={() => onNudgeTime(index, 'end', -0.05)}
                    >
                      -
                    </button>
                    <span className="time-val" style={{ color: 'var(--text-muted)' }}>
                      {formatDisplayTime(seg.end)}
                    </span>
                    <button
                      type="button"
                      className="nudge-btn"
                      onClick={() => onNudgeTime(index, 'end', 0.05)}
                    >
                      +
                    </button>
                  </div>
                </div>

                <span
                  className={`sub-dur ${durWarn ? 'warn' : ''}`}
                  title={durWarn ? '时长偏短或偏长，建议检查' : '本句持续时长'}
                >
                  {dur.toFixed(1)}s
                </span>

                <div className="sub-text-col">
                  <input
                    type="text"
                    className="sub-text-input"
                    value={seg.text}
                    onChange={(e) => onUpdateText(index, e.target.value)}
                    onFocus={() => {
                      if (!isActive) onPlaySegment(index);
                    }}
                  />
                  {origText !== undefined && (
                    <div className="sub-diff-row">
                      <span className="sub-diff-badge">改前</span>
                      <span className="sub-diff-old" title={origText}>
                        {origText}
                      </span>
                      <button
                        type="button"
                        className="sub-diff-revert"
                        title="只把这一行还原为校对前原文"
                        onClick={() => onRevertProofreadLine(index)}
                      >
                        还原此行
                      </button>
                    </div>
                  )}
                  {seg.translation !== undefined && seg.translation !== '' && (
                    <input
                      type="text"
                      className="sub-trans-input"
                      value={seg.translation}
                      aria-label="译文"
                      onChange={(e) => onUpdateTranslation(index, e.target.value)}
                      onFocus={() => {
                        if (!isActive) onPlaySegment(index);
                      }}
                    />
                  )}
                </div>

                <div className="sub-actions">
                  <button
                    type="button"
                    className="btn-icon"
                    title="试听本句"
                    onClick={() => onPlaySegment(index)}
                  >
                    <Play size={14} />
                  </button>
                  <button
                    type="button"
                    className="btn-icon"
                    title="与下一句合并"
                    disabled={index >= segments.length - 1}
                    onClick={() => onMergeNext(index)}
                  >
                    <Merge size={14} />
                  </button>
                  <button
                    type="button"
                    className="btn-icon"
                    title="删除本句"
                    onClick={() => onDelete(index)}
                  >
                    <Trash2 size={14} />
                  </button>
                </div>
              </div>
            );
          })
        )}
      </div>
    </div>
  );
}
