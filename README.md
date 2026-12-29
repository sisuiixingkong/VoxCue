# VoxCue 声轴

一款面向桌面端的开源免费、本地运行的 **中 / 英 / 日 / 混说 AI 智能打轴工具**（Electron + React + `speech.cpp` + 可插拔强制对齐），主打简单易用、离线可用、不占 C 盘。

## 核心特性

- **中英日三语 + 混说路由**
  - **日语 (`ja`)**：默认 `Haas-ja v1.5` + 分句预处理 + 精对齐校准，针对番剧短感叹词与 BGM 场景优化。
  - **英语 (`en`)**：默认 `Parakeet-TDT v3`，5.1/7.1 环绕声自动提取中置人声轨（固定增益，避免静音抽搐与幻觉）。
  - **中文 (`zh`) / 混说 (`auto`)**：默认两阶段 `Silero VAD` → 批量 `Qwen3-ASR 0.6B`，自动跳过纯静音与纯音乐；另支持可选本地极速 `FunASR Paraformer-zh`。
- **可插拔强制对齐架构**
  - 默认内置极速直通模式与可自动启停的 `Qwen3-ForcedAligner-0.6B` 本地 HTTP 侧车（支持导入 `.txt / .srt / .ass` 台本一字不改贴轴）。
  - 预留外部扩展接口，可按需挂载 `nyra-forced-aligner` 等第三方对齐插件（不打包进主程序）。
- **后期级工作台体验**
  - 深色 / 浅色（跟随系统）双主题无边框一体化标题栏与 Canvas 时间尺波形播放器（支持拖拽定位、倍速、音量记忆、句级试听、空格播停），内置首次启动新手快速引导与三组式模型管理。
  - 批量队列（多选文件或添加文件夹）、MKV 多音轨检测与选择、按视频分辨率自动缩放 ASS 样式、同目录防覆盖保存、纯空轴导出。
  - **直接编辑字幕 & 按字重对齐**：直接拖入或导入 `.ass / .srt` 即可编辑（无需视频也能用），手改或 AI 校对后一键「按字重对齐」（保留行数与译文）。
  - **跨语种精调轴（官字救星）**：纯中文字幕配日/英视频时默认 100% 本地离线分段纠偏 + 死区保护（好轴不调糙、烂轴大幅救回）+ 嵌套括号屏幕字保护，也可按需勾选「AI 语义挂轴（需联网）」。
  - **画面切镜吸附**：蓝光原盘自动走原生关键帧秒扫，固定 GOP 流媒体自动回退 `scdet`，把字幕起止吸附到切镜帧。
  - **可选云端 AI 接口**（API Key 通过系统 `safeStorage` 加密存储在本地）：支持流式 `AI 校对`（带「仅看已改」筛选、改前删除线对比、单行还原与自动拆批防超时）、`AI 翻译`（自动导出双语 ASS/SRT）及可选云端听写。
  - 波形播放平滑缓动歌词式追踪滚动（滚轮/点击即刻打断，不抢手操作）。
  - 模型与缓存统一保存在软件目录或自定义目录，避免写入系统盘（`C:\`）。

## 开源与许可说明

主程序与核心依赖均采用商用友好开源协议：

| 模块 | 协议 | 说明 |
| --- | --- | --- |
| VoxCue 声轴 主程序 | MIT | Electron + React + TypeScript |
| Haas-ja v1.5 | Apache-2.0 | 日语语音识别 |
| Parakeet-TDT 0.6B v3 | CC-BY-4.0 | 英语语音识别 |
| Qwen3-ASR 0.6B / Qwen3-ForcedAligner-0.6B | Apache-2.0 | 中文/多语识别与精对齐 |
| Silero VAD | MIT | 人声活动检测 |
| FunASR Paraformer-zh（可选） | MIT / Apache-2.0 | 中文极速备选引擎 |

> 注：可选外部插件 `nyra-forced-aligner` 仅以扩展接口形式预留，不包含在本仓库中。

## 环境要求

- Windows 10 / 11（64 位）
- [Node.js](https://nodejs.org/) >= 20
- [speech.cpp](https://github.com/nyosegawa/speech.cpp)（将 `speech.exe` 放入 `bin/` 目录或加入系统 `PATH`）
- [FFmpeg](https://ffmpeg.org/)（将 `ffmpeg.exe` 与 `ffprobe.exe` 放入 `bin/` 目录或加入系统 `PATH`）
- **可选精对齐与中文备选引擎**：在软件内「模型」面板中可直接点击 **「一键安装」** 部署 `Qwen3-ForcedAligner-0.6B` 与 `FunASR Paraformer-zh`（内置 `uv` 自动配置独立环境，走国内魔搭源免代理，无需手动安装 Python）。

## 快速开始

### Windows 下载即用（推荐）

前往 [GitHub Releases](https://github.com/sisuiixingkong/VoxCue/releases) 选择任意一种方式（均已内置 `speech.cpp` 与 `FFmpeg` / `ffprobe`，无需安装 Node.js 或配置环境变量）：

- **安装向导版（`VoxCue-v0.3.1-win-x64-setup.exe`）**：双击按简体中文向导选择安装目录（默认优先非系统盘），自动创建开始菜单 / 桌面快捷方式并支持一键卸载。
- **绿色便携版（`VoxCue-v0.3.1-win-x64-portable.zip`）**：解压后直接双击 `VoxCue.exe` 即可使用（移动或重命名目录后路径自动修复）。

### 从源码运行

```bash
git clone https://github.com/sisuiixingkong/VoxCue.git
cd VoxCue
npm install
npm start
```

### 命令行模式（可选）

```bash
bun run core/pipeline.ts --input "path/to/video.mkv" --lang ja --out "path/to/output.ass"
```

查看全部参数：

```bash
bun run core/pipeline.ts --help
```

## 目录结构

```text
├── assets/                # 应用图标资源
├── core/                  # 核心管线：音频提取、切片、ASR、ASS/SRT 导出与对齐接口
│   └── aligner/           # 可插拔强制对齐插件契约与注册表
├── electron/              # Electron 主进程、IPC 与 preload 桥接
├── installer/             # Windows Inno Setup 安装包脚本
├── sidecars/              # 可选本地 Python 侧车（Qwen3-ForcedAligner / FunASR）
├── src/                   # React 前端界面（波形校轴、队列、设置与模型管理）
└── package.json
```

## 常用脚本

- `npm run typecheck` — TypeScript 类型检查
- `npm run build` — 构建 Electron 主进程与前端静态资源
- `npm start` — 构建并启动桌面应用

## 许可证

[MIT License](./LICENSE)
