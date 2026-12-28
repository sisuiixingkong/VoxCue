import { Merge, Play, Search, Trash2 } from 'lucide-react';
import { useEffect, useMemo, useRef, useState } from 'react';
import type { SubtitleSegment } from '../../core/types';
import { formatDisplayTime } from '../utils/time';

interface SubtitleListProps {
  segments: SubtitleSegment[];
  activeIndex: number;
  modelName?: string;
  alignerId?: string;
  onPlaySegment: (index: number) => void;
  onUpdateText: (index: number, text: string) => void;
  onNudgeTime: (index: number, field: 'start' | 'end', deltaSec: number) => void;
  onMergeNext: (index: number) => void;
  onDelete: (index: number) => void;
}

export default function SubtitleList({
  segments,
  activeIndex,
  modelName,
  alignerId,
  onPlaySegment,
  onUpdateText,
  onNudgeTime,
  onMergeNext,
  onDelete,
}: SubtitleListProps) {
  const [query, setQuery] = useState('');
  const [followScroll, setFollowScroll] = useState(true);
  const rowRefs = useRef<Map<number, HTMLDivElement>>(new Map());

  const filtered = useMemo(() => {
    const q = query.trim().toLowerCase();
    return segments
      .map((seg, index) => ({ seg, index }))
      .filter(({ seg }) => !q || seg.text.toLowerCase().includes(q));
  }, [segments, query]);

  useEffect(() => {
    if (!followScroll || activeIndex < 0) return;
    const el = rowRefs.current.get(activeIndex);
    if (el) {
      el.scrollIntoView({ block: 'nearest', behavior: 'smooth' });
    }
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

      <div className="subtitle-scroll scroller">
        {filtered.length === 0 ? (
          <div style={{ textAlign: 'center', color: 'var(--text-subtle)', padding: '36px 0' }}>
            没有匹配的字幕行
          </div>
        ) : (
          filtered.map(({ seg, index }, renderPos) => {
            const isActive = index === activeIndex;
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
                className={`sub-row ${deferredClass} ${isActive ? 'active' : ''}`}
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

                <input
                  type="text"
                  className="sub-text-input"
                  value={seg.text}
                  onChange={(e) => onUpdateText(index, e.target.value)}
                  onFocus={() => {
                    if (!isActive) onPlaySegment(index);
                  }}
                />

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
