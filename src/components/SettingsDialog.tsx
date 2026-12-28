import { Activity, CheckCircle2, FolderOpen, X } from 'lucide-react';
import { useEffect, useRef, useState } from 'react';
import type { AppSettings, FunAsrStatus, ModelCatalogItem, Qwen3SidecarStatus } from '../../core/types';
import type { AlignerInfo } from '../../electron/preload';

interface SettingsDialogProps {
  open: boolean;
  settings: AppSettings;
  aligners: AlignerInfo[];
  qwen3Status: Qwen3SidecarStatus | null;
  funasrStatus: FunAsrStatus | null;
  onClose: () => void;
  onSave: (next: AppSettings) => Promise<void>;
}

export default function SettingsDialog({
  open,
  settings,
  aligners,
  qwen3Status,
  funasrStatus,
  onClose,
  onSave,
}: SettingsDialogProps) {
  const dialogRef = useRef<HTMLDialogElement | null>(null);
  const [draft, setDraft] = useState<AppSettings>(settings);
  const [availableAsrModels, setAvailableAsrModels] = useState<ModelCatalogItem[]>([]);
  const [checkResults, setCheckResults] = useState<
    Record<string, { ok: boolean; text: string }>
  >({});

  useEffect(() => {
    const dlg = dialogRef.current;
    if (!dlg) return;
    if (open) {
      setDraft({ ...settings, postProcess: { ...settings.postProcess } });
      setCheckResults({});
      if (!dlg.open) dlg.showModal();
      void window.autosub
        .listModels()
        .then((res) => {
          setAvailableAsrModels(
            res.models.filter((m) => m.task === 'recognition' && m.fetched),
          );
        })
        .catch(() => {
          setAvailableAsrModels([]);
        });
    } else if (dlg.open) {
      dlg.close();
    }
  }, [open, settings]);

  const handleTest = async (id: string) => {
    const endpointUrl =
      id === 'qwen3' ? draft.qwen3Endpoint : id === 'nyra' ? draft.nyraEndpoint : undefined;
    const pluginPath = id === 'nyra' ? draft.nyraPluginPath : undefined;
    const res = await window.autosub.checkAligner({ alignerId: id, endpointUrl, pluginPath });
    setCheckResults((prev) => ({
      ...prev,
      [id]: {
        ok: res.available,
        text: res.available
          ? `状态正常${res.location ? `（${res.location}）` : ''}`
          : res.reason ?? '不可用',
      },
    }));
  };

  const clampMs = (v: number) => Math.max(0, Math.min(2000, Math.round(Number.isFinite(v) ? v : 0)));

  const handleSave = async () => {
    const sanitized: AppSettings = {
      ...draft,
      targetChunkSec: Math.max(10, Math.min(60, Math.round(draft.targetChunkSec || 28))),
      postProcess: {
        ...draft.postProcess,
        leadInMs: clampMs(draft.postProcess.leadInMs),
        leadOutMs: clampMs(draft.postProcess.leadOutMs),
        mergeGapMs: clampMs(draft.postProcess.mergeGapMs),
      },
    };
    await onSave(sanitized);
    onClose();
  };

  const nyraPlugin = aligners.find((a) => a.id === 'nyra');

  return (
    <dialog
      ref={dialogRef}
      className="app-dialog"
      aria-labelledby="settings-dialog-title"
      {...({ closedby: 'any' } as Record<string, string>)}
      onClose={onClose}
    >
      <div className="dialog-head">
        <h1 id="settings-dialog-title" className="dialog-title">
          高级设置与精对齐引擎
        </h1>
        <button type="button" className="btn-icon" aria-label="关闭" onClick={onClose}>
          <X size={18} />
        </button>
      </div>

      <div className="dialog-body scroller">
        <div className="plugin-card selected">
          <div className="model-row-top">
            <div>
              <div className="model-name">
                <span>Qwen3-ForcedAligner-0.6B（高精度精轴）</span>
                <span className="tag">Apache-2.0</span>
                {qwen3Status?.installed || qwen3Status?.running ? (
                  <span className="tag ok">
                    <CheckCircle2 size={11} style={{ marginRight: 3, verticalAlign: '-1px' }} />
                    {qwen3Status.running ? '运行中' : '已就绪'}
                  </span>
                ) : (
                  <span className="tag warn">未安装</span>
                )}
              </div>
              <div className="field-hint" style={{ marginTop: 5 }}>
                {qwen3Status?.installed || qwen3Status?.running
                  ? '已由软件全自动管理：选择「高精度精轴」或导入台本时会自动在后台启停，无需填写任何地址或开启代理。'
                  : qwen3Status?.reason ?? '尚未在本机检测到 Qwen3-ForcedAligner 模型。'}
              </div>
            </div>
            <button
              type="button"
              className="btn btn-ghost"
              style={{ fontSize: 12 }}
              onClick={() => void handleTest('qwen3')}
            >
              <Activity size={13} /> 检查
            </button>
          </div>
          {checkResults.qwen3 && (
            <div className={`field-hint ${checkResults.qwen3.ok ? 'ok' : 'warn'}`}>
              {checkResults.qwen3.text}
            </div>
          )}
        </div>

        <div className="step-card">
          <p className="section-heading">字幕打轴微调参数（默认已针对动漫优化）</p>
          <div className="grid-2">
            <div className="field">
              <label className="field-label">默认进场提前（ms）</label>
              <input
                type="number"
                className="text-input"
                min={0}
                max={2000}
                value={draft.postProcess.leadInMs}
                onChange={(e) =>
                  setDraft({
                    ...draft,
                    postProcess: {
                      ...draft.postProcess,
                      leadInMs: clampMs(Number(e.target.value)),
                    },
                  })
                }
              />
            </div>
            <div className="field">
              <label className="field-label">默认退场延后（ms）</label>
              <input
                type="number"
                className="text-input"
                min={0}
                max={2000}
                value={draft.postProcess.leadOutMs}
                onChange={(e) =>
                  setDraft({
                    ...draft,
                    postProcess: {
                      ...draft.postProcess,
                      leadOutMs: clampMs(Number(e.target.value)),
                    },
                  })
                }
              />
            </div>
            <div className="field">
              <label className="field-label">防闪烁自动衔接阈值（ms）</label>
              <input
                type="number"
                className="text-input"
                min={0}
                max={2000}
                value={draft.postProcess.mergeGapMs}
                onChange={(e) =>
                  setDraft({
                    ...draft,
                    postProcess: {
                      ...draft.postProcess,
                      mergeGapMs: clampMs(Number(e.target.value)),
                    },
                  })
                }
              />
            </div>
            <div className="field">
              <label className="field-label">自适应分段目标时长（秒）</label>
              <input
                type="number"
                className="text-input"
                min={10}
                max={60}
                value={draft.targetChunkSec}
                onChange={(e) =>
                  setDraft({
                    ...draft,
                    targetChunkSec: Math.max(10, Math.min(60, Number(e.target.value) || 28)),
                  })
                }
              />
            </div>
          </div>
          <span className="field-hint">
            注：在「极速直通」模式下，日语主力模型 haas-ja-v1.5 会自动应用已实测校准的起点补偿；使用「高精度精轴」时直接使用 Qwen3 输出的词级边界。
          </span>
        </div>

        <details className="step-card" style={{ cursor: 'default' }}>
          <summary style={{ cursor: 'pointer', fontSize: 13, fontWeight: 600, color: 'var(--text-muted)' }}>
            高级选项与外部插件
          </summary>

          <div style={{ display: 'flex', flexDirection: 'column', gap: 12, marginTop: 10 }}>
            <div className="field">
              <label className="field-label">手动指定识别模型（AB 对比用）</label>
              <select
                className="select-input"
                value={draft.asrModelOverride}
                onChange={(e) => setDraft({ ...draft, asrModelOverride: e.target.value })}
              >
                <option value="">自动按语言选择（默认推荐）</option>
                {funasrStatus?.installed && (
                  <option value="paraformer-zh">中文极速备选（Paraformer-zh）</option>
                )}
                {availableAsrModels.map((m) => (
                  <option key={m.name} value={m.name}>
                    {m.displayName}（{m.name}）
                  </option>
                ))}
              </select>
              <span className="field-hint">
                选择后会忽略上方「日语/英语/中文/混说」默认路由，直接用指定模型听写；对比完切回「自动按语言选择」即可。
              </span>
            </div>

            <div className="field">
              <label className="field-label">自定义 Qwen3 目录（默认位于软件目录 qwen3-aligner）</label>
              <div className="path-row">
                <input
                  type="text"
                  className="text-input"
                  value={draft.qwen3Dir}
                  onChange={(e) => setDraft({ ...draft, qwen3Dir: e.target.value })}
                />
                <button
                  type="button"
                  className="btn btn-ghost"
                  onClick={async () => {
                    const picked = await window.autosub.pickFolder(draft.qwen3Dir);
                    if (picked) setDraft({ ...draft, qwen3Dir: picked });
                  }}
                >
                  <FolderOpen size={14} />
                </button>
              </div>
            </div>

            <div className="field">
              <label className="field-label">手动覆写 Qwen3 服务地址（留空则自动启动本地引擎）</label>
              <input
                type="text"
                className="text-input"
                placeholder="留空则自动管理本地服务"
                value={draft.qwen3Endpoint}
                onChange={(e) => setDraft({ ...draft, qwen3Endpoint: e.target.value })}
              />
            </div>

            {nyraPlugin && (
              <div className="plugin-card" style={{ background: 'var(--bg-input)' }}>
                <div className="model-row-top">
                  <div>
                    <label className="model-name" style={{ cursor: 'pointer' }}>
                      <input
                        type="checkbox"
                        checked={draft.alignerId === 'nyra'}
                        onChange={(e) =>
                          setDraft({ ...draft, alignerId: e.target.checked ? 'nyra' : 'passthrough' })
                        }
                      />
                      <span>挂载外部插件：{nyraPlugin.displayName}</span>
                      <span className="tag">外部扩展</span>
                    </label>
                    <div className="field-hint" style={{ marginTop: 4 }}>
                      {nyraPlugin.description}
                    </div>
                  </div>
                  <button
                    type="button"
                    className="btn btn-ghost"
                    style={{ fontSize: 12 }}
                    onClick={() => void handleTest('nyra')}
                  >
                    <Activity size={13} /> 测试
                  </button>
                </div>

                <div className="grid-2">
                  <div className="field">
                    <label className="field-label">插件可执行路径</label>
                    <div className="path-row">
                      <input
                        type="text"
                        className="text-input"
                        placeholder="用户自装路径（可选）"
                        value={draft.nyraPluginPath}
                        onChange={(e) => setDraft({ ...draft, nyraPluginPath: e.target.value })}
                      />
                      <button
                        type="button"
                        className="btn btn-ghost"
                        onClick={async () => {
                          const picked = await window.autosub.pickPluginFile();
                          if (picked) setDraft({ ...draft, nyraPluginPath: picked });
                        }}
                      >
                        <FolderOpen size={14} />
                      </button>
                    </div>
                  </div>
                  <div className="field">
                    <label className="field-label">或 HTTP 端点</label>
                    <input
                      type="text"
                      className="text-input"
                      placeholder="留空即可"
                      value={draft.nyraEndpoint}
                      onChange={(e) => setDraft({ ...draft, nyraEndpoint: e.target.value })}
                    />
                  </div>
                </div>
                {checkResults.nyra && (
                  <div className={`field-hint ${checkResults.nyra.ok ? 'ok' : 'warn'}`}>
                    {checkResults.nyra.text}
                  </div>
                )}
              </div>
            )}
          </div>
        </details>
      </div>

      <div className="dialog-foot">
        <button type="button" className="btn btn-ghost" onClick={onClose}>
          取消
        </button>
        <button
          type="button"
          className="btn btn-primary"
          style={{ padding: '8px 18px' }}
          onClick={() => void handleSave()}
        >
          保存设置
        </button>
      </div>
    </dialog>
  );
}
