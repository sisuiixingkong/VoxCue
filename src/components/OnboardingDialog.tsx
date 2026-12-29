import { Download, X } from 'lucide-react';
import { useEffect, useRef } from 'react';

interface OnboardingDialogProps {
  open: boolean;
  onDismiss: () => void;
  onGoToModels: () => void;
}

export default function OnboardingDialog({
  open,
  onDismiss,
  onGoToModels,
}: OnboardingDialogProps) {
  const dialogRef = useRef<HTMLDialogElement | null>(null);
  const transitioningToModelsRef = useRef(false);

  useEffect(() => {
    const dlg = dialogRef.current;
    if (!dlg) return;
    if (open) {
      transitioningToModelsRef.current = false;
      if (!dlg.open) dlg.showModal();
    } else if (dlg.open) {
      dlg.close();
    }
  }, [open]);

  const handleCloseEvent = () => {
    if (transitioningToModelsRef.current) {
      transitioningToModelsRef.current = false;
      return;
    }
    if (open) onDismiss();
  };

  const handleGoModelsClick = () => {
    transitioningToModelsRef.current = true;
    onGoToModels();
  };

  return (
    <dialog
      ref={dialogRef}
      className="app-dialog onboarding-dialog"
      aria-labelledby="onboarding-dialog-title"
      {...({ closedby: 'any' } as Record<string, string>)}
      onClose={handleCloseEvent}
    >
      <div className="dialog-head">
        <h1 id="onboarding-dialog-title" className="dialog-title">
          欢迎使用 VoxCue 声轴 · 新手快速上手
        </h1>
        <button type="button" className="btn-icon" aria-label="关闭" onClick={onDismiss}>
          <X size={18} />
        </button>
      </div>

      <div className="dialog-body scroller">
        <div className="onboarding-step">
          <div className="onboarding-step-head">
            <span className="onboarding-step-num">1</span>
            <h2 className="onboarding-step-title">按视频语种，先下 1 个主力模型就行</h2>
          </div>
          <p className="field-hint" style={{ margin: 0 }}>
            模型列表里其余标着「一般不用」的备选/专用模型都不用管，挑你要打轴的语种下载即可：
          </p>
          <div className="onboarding-lang-list">
            <div className="onboarding-lang-row">
              <span className="onboarding-lang-label">日漫 / 日剧</span>
              <span className="onboarding-lang-arrow" aria-hidden="true">→</span>
              <span className="onboarding-lang-model">日语主力（Haas-ja v1.5）</span>
            </div>
            <div className="onboarding-lang-row">
              <span className="onboarding-lang-label">国语 / 中文 / 混说</span>
              <span className="onboarding-lang-arrow" aria-hidden="true">→</span>
              <span className="onboarding-lang-model">中文/多语主力（Qwen3-ASR 0.6B）</span>
            </div>
            <div className="onboarding-lang-row">
              <span className="onboarding-lang-label">英美剧 / 英语</span>
              <span className="onboarding-lang-arrow" aria-hidden="true">→</span>
              <span className="onboarding-lang-model">英语主力（Parakeet-TDT v3）</span>
            </div>
          </div>
          <p className="field-hint" style={{ margin: 0, opacity: 0.8 }}>
            默认使用国内镜像免代理直连下载，全部保存在软件目录内，不占 C 盘。
          </p>
        </div>

        <div className="onboarding-step">
          <div className="onboarding-step-head">
            <span className="onboarding-step-num">2</span>
            <h2 className="onboarding-step-title">拖入视频就能打轴，精轴引擎按需再装</h2>
          </div>
          <ul className="onboarding-bullets">
            <li>
              <strong>极速模式（默认推荐）</strong>：普通电脑 / 无独显也能流畅运行，配合「画面切镜吸附」准确度已经很高。
            </li>
            <li>
              <strong>高精度精轴（Qwen3-ForcedAligner）</strong>：可选进阶扩展（约 1.8 GB），有 NVIDIA 独显或追求逐字级精对齐时，再去「模型」里一键安装即可。
            </li>
          </ul>
        </div>

        <div className="onboarding-step">
          <div className="onboarding-step-head">
            <span className="onboarding-step-num">3</span>
            <h2 className="onboarding-step-title">已有官方字幕？直接拖进来精调轴</h2>
          </div>
          <p className="field-hint" style={{ margin: 0, lineHeight: 1.55 }}>
            同时拖入视频与官方 <code>.srt</code> / <code>.ass</code> 字幕（支持中文字幕配日语番剧），点击「跨语种调轴」即可自动修复错轴与切镜边界，原文一字不改。
          </p>
        </div>
      </div>

      <div className="dialog-foot onboarding-foot">
        <span className="onboarding-foot-hint">之后可随时在右上角「指南」再次查看</span>
        <div style={{ display: 'flex', gap: 8 }}>
          <button type="button" className="btn btn-ghost" onClick={onDismiss}>
            我知道了，不再提示
          </button>
          <button type="button" className="btn" onClick={handleGoModelsClick}>
            <Download size={14} /> 立即去下载模型
          </button>
        </div>
      </div>
    </dialog>
  );
}
