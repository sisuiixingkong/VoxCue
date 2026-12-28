import { CheckCircle2, Download, FolderInput, FolderOpen, RefreshCw, Trash2, X } from 'lucide-react';
import { useEffect, useRef, useState } from 'react';
import type {
  AppSettings,
  DownloadMirror,
  EngineInstallProgress,
  FunAsrStatus,
  ManagedEngineId,
  ModelCatalogItem,
  ModelPullProgress,
  Qwen3SidecarStatus,
} from '../../core/types';

interface ModelManagerDialogProps {
  open: boolean;
  settings: AppSettings;
  qwen3Status: Qwen3SidecarStatus | null;
  funasrStatus: FunAsrStatus | null;
  onClose: () => void;
  onSettingsChange: (next: AppSettings) => Promise<void>;
  onEnginesChanged: () => Promise<void>;
  pullProgress: Record<string, ModelPullProgress>;
  engineInstallProgress: Partial<Record<ManagedEngineId, EngineInstallProgress>>;
}

export default function ModelManagerDialog({
  open,
  settings,
  qwen3Status,
  funasrStatus,
  onClose,
  onSettingsChange,
  onEnginesChanged,
  pullProgress,
  engineInstallProgress,
}: ModelManagerDialogProps) {
  const dialogRef = useRef<HTMLDialogElement | null>(null);
  const [models, setModels] = useState<ModelCatalogItem[]>([]);
  const [modelDir, setModelDir] = useState(settings.modelDir);
  const [cacheDir, setCacheDir] = useState(settings.cacheDir);
  const [downloadMirror, setDownloadMirror] = useState<DownloadMirror>(settings.downloadMirror);
  const [proxyUrl, setProxyUrl] = useState(settings.proxyUrl);
  const [busyModel, setBusyModel] = useState<string | null>(null);
  const [pullingModel, setPullingModel] = useState<string | null>(null);
  const [cancelingModel, setCancelingModel] = useState<string | null>(null);
  const [installingEngine, setInstallingEngine] = useState<ManagedEngineId | null>(null);
  const [cancelingEngine, setCancelingEngine] = useState<ManagedEngineId | null>(null);
  const [statusMsg, setStatusMsg] = useState<{ type: 'ok' | 'err'; text: string } | null>(null);
  const [loading, setLoading] = useState(false);

  const refreshModels = async () => {
    setLoading(true);
    try {
      const res = await window.autosub.listModels();
      setModels(res.models);
    } catch (err) {
      setStatusMsg({ type: 'err', text: String(err instanceof Error ? err.message : err) });
    } finally {
      setLoading(false);
    }
  };

  useEffect(() => {
    const dlg = dialogRef.current;
    if (!dlg) return;
    if (open) {
      setModelDir(settings.modelDir);
      setCacheDir(settings.cacheDir);
      setDownloadMirror(settings.downloadMirror ?? 'hf-mirror');
      setProxyUrl(settings.proxyUrl ?? '');
      setStatusMsg(null);
      if (!dlg.open) dlg.showModal();
      void refreshModels();
    } else if (dlg.open) {
      dlg.close();
    }
  }, [open, settings.modelDir, settings.cacheDir, settings.downloadMirror, settings.proxyUrl]);

  const handleSavePaths = async () => {
    const next: AppSettings = {
      ...settings,
      modelDir: modelDir.trim(),
      cacheDir: cacheDir.trim(),
      downloadMirror,
      proxyUrl: proxyUrl.trim(),
    };
    await onSettingsChange(next);
    setStatusMsg({ type: 'ok', text: '路径与下载源设置已保存，所有模型均不会占用 C 盘。' });
    await refreshModels();
  };

  const handlePull = async (name: string) => {
    setBusyModel(name);
    setPullingModel(name);
    setStatusMsg(null);
    try {
      await window.autosub.pullModel(name);
      await refreshModels();
      setStatusMsg({ type: 'ok', text: `${name} 已下载并校验完成。` });
    } catch (err) {
      setStatusMsg({ type: 'err', text: String(err instanceof Error ? err.message : err) });
    } finally {
      setCancelingModel(null);
      setPullingModel(null);
      setBusyModel(null);
    }
  };

  const handleImportLocal = async (name: string) => {
    setBusyModel(name);
    setStatusMsg(null);
    try {
      const res = await window.autosub.importLocalModel(name);
      if (!res.canceled && res.ok) {
        await refreshModels();
        setStatusMsg({
          type: 'ok',
          text: `${name} 离线模型已导入${res.verified ? '（SHA-256 校验通过）' : ''}！`,
        });
      }
    } catch (err) {
      setStatusMsg({ type: 'err', text: String(err instanceof Error ? err.message : err) });
    } finally {
      setBusyModel(null);
    }
  };

  const handleRemove = async (name: string) => {
    setBusyModel(name);
    setStatusMsg(null);
    try {
      await window.autosub.removeModel(name);
      await refreshModels();
      setStatusMsg({ type: 'ok', text: `已删除 ${name}。` });
    } catch (err) {
      setStatusMsg({ type: 'err', text: String(err instanceof Error ? err.message : err) });
    } finally {
      setBusyModel(null);
    }
  };

  const handleInstallEngine = async (engine: ManagedEngineId) => {
    setInstallingEngine(engine);
    setStatusMsg(null);
    try {
      const next: AppSettings = {
        ...settings,
        modelDir: modelDir.trim(),
        cacheDir: cacheDir.trim(),
        downloadMirror,
        proxyUrl: proxyUrl.trim(),
      };
      await onSettingsChange(next);
      await window.autosub.installEngine(engine);
      await onEnginesChanged();
      setStatusMsg({
        type: 'ok',
        text:
          engine === 'qwen3'
            ? 'Qwen3-ForcedAligner-0.6B 已一键安装并就绪！'
            : 'FunASR Paraformer-zh 已一键安装并就绪！',
      });
    } catch (err) {
      setStatusMsg({ type: 'err', text: String(err instanceof Error ? err.message : err) });
    } finally {
      setCancelingEngine(null);
      setInstallingEngine(null);
    }
  };

  const handleClearCache = async () => {
    try {
      const res = await window.autosub.clearCache();
      setStatusMsg({
        type: 'ok',
        text:
          res.skipped && res.skipped > 0
            ? `临时缓存已清理（跳过 ${res.skipped} 个正在试听占用的文件）。`
            : '临时音频与分段缓存已清理。',
      });
    } catch (err) {
      setStatusMsg({ type: 'err', text: String(err instanceof Error ? err.message : err) });
    }
  };

  return (
    <dialog
      ref={dialogRef}
      className="app-dialog"
      aria-labelledby="models-dialog-title"
      {...({ closedby: 'any' } as Record<string, string>)}
      onClose={onClose}
    >
      <div className="dialog-head">
        <h1 id="models-dialog-title" className="dialog-title">
          模型与存储路径
        </h1>
        <button type="button" className="btn-icon" aria-label="关闭" onClick={onClose}>
          <X size={18} />
        </button>
      </div>

      <div className="dialog-body scroller">
        {statusMsg && (
          <div className={`toast-banner ${statusMsg.type === 'err' ? 'error' : 'success'}`}>
            {statusMsg.text}
          </div>
        )}

        <div className="step-card">
          <p className="section-heading">下载源与存放路径（模型就绪后可 100% 离线使用）</p>

          <div className="field">
            <label className="field-label">首次下载源</label>
            <div className="segmented two">
              <button
                type="button"
                className={`seg-btn ${downloadMirror === 'hf-mirror' ? 'active' : ''}`}
                onClick={() => setDownloadMirror('hf-mirror')}
              >
                国内镜像（免代理推荐）
              </button>
              <button
                type="button"
                className={`seg-btn ${downloadMirror === 'huggingface' ? 'active' : ''}`}
                onClick={() => setDownloadMirror('huggingface')}
              >
                官方源（Hugging Face）
              </button>
            </div>
          </div>

          <div className="field">
            <label className="field-label">模型目录（不会写入 C 盘）</label>
            <div className="path-row">
              <input
                type="text"
                className="text-input"
                value={modelDir}
                onChange={(e) => setModelDir(e.target.value)}
              />
              <button
                type="button"
                className="btn btn-ghost"
                onClick={async () => {
                  const picked = await window.autosub.pickFolder(modelDir);
                  if (picked) setModelDir(picked);
                }}
              >
                <FolderOpen size={14} /> 浏览
              </button>
            </div>
          </div>

          <div className="field">
            <label className="field-label">临时音频与缓存目录</label>
            <div className="path-row">
              <input
                type="text"
                className="text-input"
                value={cacheDir}
                onChange={(e) => setCacheDir(e.target.value)}
              />
              <button
                type="button"
                className="btn btn-ghost"
                onClick={async () => {
                  const picked = await window.autosub.pickFolder(cacheDir);
                  if (picked) setCacheDir(picked);
                }}
              >
                <FolderOpen size={14} /> 浏览
              </button>
              <button type="button" className="btn btn-ghost" onClick={handleClearCache}>
                清理缓存
              </button>
            </div>
          </div>

          <details style={{ marginTop: 2 }}>
            <summary className="field-hint" style={{ cursor: 'pointer' }}>
              高级网络：国内镜像默认无需填写代理（仅特殊网络环境展开）
            </summary>
            <div className="field" style={{ marginTop: 8 }}>
              <input
                type="text"
                className="text-input"
                placeholder="留空即直连（可选 HTTP 代理地址）"
                value={proxyUrl}
                onChange={(e) => setProxyUrl(e.target.value)}
              />
            </div>
          </details>

          <div style={{ display: 'flex', justifyContent: 'flex-end' }}>
            <button type="button" className="btn" onClick={() => void handleSavePaths()}>
              保存路径与下载源
            </button>
          </div>
        </div>

        <div className="model-row" style={{ borderColor: funasrStatus?.installed ? 'rgb(52 211 153 / 0.35)' : undefined }}>
          <div className="model-row-top">
            <div>
              <div className="model-name">
                <span>中文极速备选引擎（FunASR Paraformer-zh）</span>
                {funasrStatus?.installed ? (
                  <span className="tag ok">
                    <CheckCircle2 size={11} style={{ marginRight: 3, verticalAlign: '-1px' }} />
                    已就绪
                  </span>
                ) : (
                  <span className="tag warn">未安装</span>
                )}
                <span className="tag">MIT / Apache-2.0</span>
              </div>
              <div className="field-hint" style={{ marginTop: 4 }}>
                存放位置：{funasrStatus?.modelDir ?? `${settings.modelDir}\\funasr`}（魔搭国内源免代理，与下方 Qwen3 共用独立环境且不占 C 盘）
              </div>
            </div>
            <div style={{ display: 'flex', gap: 6 }}>
              {installingEngine === 'funasr' ? (
                <button
                  type="button"
                  className="btn btn-ghost"
                  disabled={cancelingEngine === 'funasr'}
                  onClick={() => {
                    setCancelingEngine('funasr');
                    void window.autosub.cancelEngineInstall('funasr');
                  }}
                >
                  {cancelingEngine === 'funasr' ? '正在取消…' : '取消'}
                </button>
              ) : !funasrStatus?.installed ? (
                <button
                  type="button"
                  className="btn"
                  style={{ padding: '5px 10px', fontSize: 12 }}
                  disabled={busyModel !== null || installingEngine !== null}
                  onClick={() => void handleInstallEngine('funasr')}
                >
                  <Download size={13} /> 一键安装
                </button>
              ) : null}
            </div>
          </div>
          {installingEngine === 'funasr' && (
            <div className="progress-box">
              <progress
                className="app-progress"
                value={
                  engineInstallProgress.funasr && !engineInstallProgress.funasr.done && engineInstallProgress.funasr.percent > 0
                    ? engineInstallProgress.funasr.percent
                    : undefined
                }
                max={100}
                aria-label="安装 FunASR Paraformer-zh"
              />
              <div className="progress-meta" role="status" aria-live="polite">
                <span className="progress-msg">
                  {engineInstallProgress.funasr && !engineInstallProgress.funasr.done
                    ? engineInstallProgress.funasr.message
                    : '正在准备安装环境…'}
                </span>
                <span>
                  {engineInstallProgress.funasr && !engineInstallProgress.funasr.done && engineInstallProgress.funasr.percent > 0
                    ? `${engineInstallProgress.funasr.percent}%`
                    : ''}
                </span>
              </div>
            </div>
          )}
        </div>

        <div className="model-row" style={{ borderColor: qwen3Status?.installed ? 'rgb(52 211 153 / 0.35)' : undefined }}>
          <div className="model-row-top">
            <div>
              <div className="model-name">
                <span>高精度精轴引擎（Qwen3-ForcedAligner-0.6B）</span>
                {qwen3Status?.installed || qwen3Status?.running ? (
                  <span className="tag ok">
                    <CheckCircle2 size={11} style={{ marginRight: 3, verticalAlign: '-1px' }} />
                    {qwen3Status.running ? '运行中' : '已就绪'}
                  </span>
                ) : (
                  <span className="tag warn">未安装</span>
                )}
                <span className="tag">Apache-2.0</span>
              </div>
              <div className="field-hint" style={{ marginTop: 4 }}>
                存放位置：{qwen3Status?.qwen3Dir ?? settings.qwen3Dir}（魔搭 ModelScope 免代理，无需手动安装 Python，打轴时自动启停）
              </div>
            </div>
            <div style={{ display: 'flex', gap: 6 }}>
              {installingEngine === 'qwen3' ? (
                <button
                  type="button"
                  className="btn btn-ghost"
                  disabled={cancelingEngine === 'qwen3'}
                  onClick={() => {
                    setCancelingEngine('qwen3');
                    void window.autosub.cancelEngineInstall('qwen3');
                  }}
                >
                  {cancelingEngine === 'qwen3' ? '正在取消…' : '取消'}
                </button>
              ) : !(qwen3Status?.installed || qwen3Status?.running) ? (
                <button
                  type="button"
                  className="btn"
                  style={{ padding: '5px 10px', fontSize: 12 }}
                  disabled={busyModel !== null || installingEngine !== null}
                  onClick={() => void handleInstallEngine('qwen3')}
                >
                  <Download size={13} /> 一键安装
                </button>
              ) : null}
            </div>
          </div>
          {installingEngine === 'qwen3' && (
            <div className="progress-box">
              <progress
                className="app-progress"
                value={
                  engineInstallProgress.qwen3 && !engineInstallProgress.qwen3.done && engineInstallProgress.qwen3.percent > 0
                    ? engineInstallProgress.qwen3.percent
                    : undefined
                }
                max={100}
                aria-label="安装 Qwen3-ForcedAligner-0.6B"
              />
              <div className="progress-meta" role="status" aria-live="polite">
                <span className="progress-msg">
                  {engineInstallProgress.qwen3 && !engineInstallProgress.qwen3.done
                    ? engineInstallProgress.qwen3.message
                    : '正在准备安装环境…'}
                </span>
                <span>
                  {engineInstallProgress.qwen3 && !engineInstallProgress.qwen3.done && engineInstallProgress.qwen3.percent > 0
                    ? `${engineInstallProgress.qwen3.percent}%`
                    : ''}
                </span>
              </div>
            </div>
          )}
        </div>

        <div style={{ display: 'flex', alignItems: 'center', justifyContent: 'space-between' }}>
          <p className="section-heading" style={{ margin: 0 }}>
            内置开源商用安全语音模型（支持在线直连或离线导入）
          </p>
          <button
            type="button"
            className="btn btn-ghost"
            disabled={loading}
            onClick={() => void refreshModels()}
          >
            <RefreshCw size={13} /> 刷新状态
          </button>
        </div>

        <div style={{ display: 'flex', flexDirection: 'column', gap: 10 }}>
          {models.map((m) => {
            const rawProgress = pullProgress[m.name];
            const p = rawProgress && !rawProgress.done ? rawProgress : undefined;
            const isPulling = pullingModel === m.name;
            return (
              <div key={m.name} className="model-row">
                <div className="model-row-top">
                  <div>
                    <div className="model-name">
                      <span>{m.displayName}</span>
                      {m.fetched ? (
                        <span className="tag ok">已就绪</span>
                      ) : (
                        <span className="tag">未下载</span>
                      )}
                      {m.recommended && <span className="tag accent">推荐</span>}
                      <span className="tag">{m.license}</span>
                    </div>
                    <div className="field-hint" style={{ marginTop: 4 }}>
                      {m.role} · 约 {m.sizeMB} MB（{m.type}）
                    </div>
                  </div>

                  <div style={{ display: 'flex', gap: 6 }}>
                    {m.fetched ? (
                      <button
                        type="button"
                        className="btn btn-danger"
                        style={{ padding: '5px 10px', fontSize: 12 }}
                        disabled={busyModel !== null || installingEngine !== null}
                        onClick={() => void handleRemove(m.name)}
                      >
                        <Trash2 size={13} /> 删除
                      </button>
                    ) : isPulling ? (
                      <button
                        type="button"
                        className="btn btn-ghost"
                        disabled={cancelingModel === m.name}
                        onClick={() => {
                          setCancelingModel(m.name);
                          void window.autosub.cancelPull(m.name);
                        }}
                      >
                        {cancelingModel === m.name ? '正在取消…' : '取消'}
                      </button>
                    ) : (
                      <>
                        <button
                          type="button"
                          className="btn btn-ghost"
                          style={{ padding: '5px 9px', fontSize: 12 }}
                          title="导入本地 .gguf 离线包"
                          disabled={busyModel !== null || installingEngine !== null}
                          onClick={() => void handleImportLocal(m.name)}
                        >
                          <FolderInput size={13} /> 导入
                        </button>
                        <button
                          type="button"
                          className="btn"
                          style={{ padding: '5px 10px', fontSize: 12 }}
                          disabled={busyModel !== null || installingEngine !== null}
                          onClick={() => void handlePull(m.name)}
                        >
                          <Download size={13} /> 下载
                        </button>
                      </>
                    )}
                  </div>
                </div>

                {isPulling && (
                  <div className="progress-box">
                    <progress
                      className="app-progress"
                      value={p && p.percent > 0 ? p.percent : undefined}
                      max={100}
                      aria-label={`下载 ${m.displayName}`}
                    />
                    <div className="progress-meta" role="status" aria-live="polite">
                      <span className="progress-msg">{p?.message ?? '正在连接下载源…'}</span>
                      <span>{p?.percent ? `${p.percent}%` : ''}</span>
                    </div>
                  </div>
                )}
              </div>
            );
          })}
        </div>
      </div>

      <div className="dialog-foot">
        <button type="button" className="btn" onClick={onClose}>
          完成
        </button>
      </div>
    </dialog>
  );
}
