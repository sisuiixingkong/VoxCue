import { spawn, spawnSync } from 'node:child_process';
import { existsSync, mkdirSync, readdirSync, rmSync } from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import type { DownloadMirror, EngineInstallProgress, ManagedEngineId } from './types';

export interface InstallManagedEngineOptions {
  qwen3Dir: string;
  modelDir: string;
  uvBinPath?: string;
  downloadMirror: DownloadMirror;
  proxyUrl?: string;
  signal?: AbortSignal;
  onProgress?: (ev: EngineInstallProgress) => void;
}

const FUNASR_MODELS = [
  {
    repoId: 'iic/speech_paraformer-large-vad-punc_asr_nat-zh-cn-16k-common-vocab8404-pytorch',
    shortName: 'Paraformer-zh 主模型',
  },
  {
    repoId: 'iic/speech_fsmn_vad_zh-cn-16k-common-pytorch',
    shortName: 'FSMN-VAD 语音检测',
  },
  {
    repoId: 'iic/punc_ct-transformer_cn-en-common-vocab471067-large',
    shortName: 'CT-Punc 标点模型',
  },
];

const DOMESTIC_PYPI_MIRRORS = [
  'https://mirrors.aliyun.com/pypi/simple/',
  'https://mirrors.cloud.tencent.com/pypi/simple/',
  'https://repo.huaweicloud.com/repository/pypi/simple/',
  'https://pypi.org/simple/',
];

const OFFICIAL_PYPI_MIRRORS = [
  'https://pypi.org/simple/',
  'https://mirrors.aliyun.com/pypi/simple/',
];

function resolveUvBinary(preferredPath?: string): string {
  if (preferredPath && preferredPath.trim()) {
    const p = preferredPath.trim();
    if (/[\\/]/.test(p)) {
      if (existsSync(p)) return p;
    } else {
      const check = spawnSync(p, ['--version'], { windowsHide: true, stdio: 'ignore' });
      if (check.status === 0) return p;
    }
  }
  const pathCheck = spawnSync('uv', ['--version'], { windowsHide: true, stdio: 'ignore' });
  if (pathCheck.status === 0) return 'uv';

  const homeUv = path.join(
    os.homedir(),
    '.local',
    'bin',
    process.platform === 'win32' ? 'uv.exe' : 'uv',
  );
  if (existsSync(homeUv)) return homeUv;

  throw new Error('未找到 uv 安装器（bin\\uv.exe），请重新下载完整安装包或手动安装 uv。');
}

function hasNvidiaGpu(): boolean {
  try {
    const res = spawnSync('nvidia-smi', ['-L'], {
      windowsHide: true,
      stdio: 'ignore',
      timeout: 4000,
    });
    return res.status === 0;
  } catch {
    return false;
  }
}

function killPidTreeAsync(pid?: number): void {
  if (!pid) return;
  if (process.platform === 'win32') {
    try {
      const killer = spawn('taskkill', ['/PID', String(pid), '/T', '/F'], {
        windowsHide: true,
        stdio: 'ignore',
      });
      killer.on('error', () => {});
      killer.unref();
      return;
    } catch {
      // ignore
    }
  }
  try {
    process.kill(pid);
  } catch {
    // ignore
  }
}

export function runCommand(
  cmd: string,
  args: string[],
  env: NodeJS.ProcessEnv,
  signal?: AbortSignal,
  onLine?: (line: string) => void,
): Promise<{ stdout: string; stderr: string; exitCode: number }> {
  return new Promise((resolve, reject) => {
    if (signal?.aborted) {
      reject(new Error('已取消安装'));
      return;
    }

    const child = spawn(cmd, args, {
      env,
      windowsHide: true,
      stdio: ['ignore', 'pipe', 'pipe'],
    });

    const outChunks: Buffer[] = [];
    const errChunks: Buffer[] = [];
    let settled = false;
    let lineBuf = '';
    const decoder = new TextDecoder('utf-8');

    const cleanup = () => {
      signal?.removeEventListener('abort', onAbort);
    };

    const handleChunk = (chunk: Buffer, isStderr: boolean) => {
      if (isStderr) errChunks.push(chunk);
      else outChunks.push(chunk);
      if (onLine) {
        lineBuf += decoder.decode(chunk, { stream: true });
        const parts = lineBuf.split(/\r?\n|\r/);
        lineBuf = parts.pop() ?? '';
        for (const p of parts) {
          const t = p.trim();
          if (t) onLine(t);
        }
      }
    };

    const onAbort = () => {
      if (settled) return;
      settled = true;
      cleanup();
      try {
        child.stdout.destroy();
      } catch {}
      try {
        child.stderr.destroy();
      } catch {}
      killPidTreeAsync(child.pid);
      reject(new Error('已取消安装'));
    };
    signal?.addEventListener('abort', onAbort, { once: true });

    child.stdout.on('data', (c: Buffer) => handleChunk(c, false));
    child.stderr.on('data', (c: Buffer) => handleChunk(c, true));

    child.on('error', (err) => {
      if (settled) return;
      settled = true;
      cleanup();
      reject(err);
    });

    child.on('close', (code) => {
      if (settled) return;
      settled = true;
      cleanup();
      if (onLine && lineBuf.trim()) onLine(lineBuf.trim());
      resolve({
        stdout: Buffer.concat(outChunks).toString('utf8'),
        stderr: Buffer.concat(errChunks).toString('utf8'),
        exitCode: code ?? -1,
      });
    });
  });
}

function canPythonImport(pythonExe: string, modules: string[], env: NodeJS.ProcessEnv): boolean {
  const code = `import importlib.util, sys; sys.exit(0 if all(importlib.util.find_spec(m) is not None for m in ${JSON.stringify(modules)}) else 1)`;
  const res = spawnSync(pythonExe, ['-c', code], {
    env,
    windowsHide: true,
    stdio: 'ignore',
    timeout: 15000,
  });
  return res.status === 0;
}

/**
 * Locate a concrete extracted CPython 3.12.x executable inside uv's install directory,
 * ignoring minor-version NTFS junction folders (e.g. `cpython-3.12-windows-x86_64-none`)
 * that can fail under Windows 11 RedirectionGuard (os error 448).
 */
export function findExtractedManagedPython(uvPythonDir: string): string | null {
  if (!existsSync(uvPythonDir)) return null;
  try {
    const entries = readdirSync(uvPythonDir, { withFileTypes: true })
      .filter((e) => e.isDirectory() && /^cpython-3\.12\.\d+/i.test(e.name))
      .map((e) => e.name)
      .sort((a, b) => b.localeCompare(a, undefined, { numeric: true }));

    for (const dirName of entries) {
      const candidate =
        process.platform === 'win32'
          ? path.join(uvPythonDir, dirName, 'python.exe')
          : path.join(uvPythonDir, dirName, 'bin', 'python3');
      if (existsSync(candidate)) {
        return candidate;
      }
    }
  } catch {
    return null;
  }
  return null;
}

/**
 * Quickly probe whether a PyPI simple mirror is reachable and not returning 403/5xx.
 */
export async function probePypiMirror(url: string, signal?: AbortSignal): Promise<boolean> {
  const base = url.endsWith('/') ? url : `${url}/`;
  const ctrl = new AbortController();
  const timer = setTimeout(() => ctrl.abort(), 4000);
  const onAbort = () => ctrl.abort();
  signal?.addEventListener('abort', onAbort, { once: true });
  try {
    const res = await fetch(`${base}pip/`, {
      method: 'HEAD',
      headers: { 'User-Agent': 'uv/0.12.23' },
      signal: ctrl.signal,
    });
    return res.ok;
  } catch {
    return false;
  } finally {
    clearTimeout(timer);
    signal?.removeEventListener('abort', onAbort);
  }
}

async function orderHealthyMirrors(
  mirrors: string[],
  signal?: AbortSignal,
): Promise<string[]> {
  const healthy: string[] = [];
  const rest: string[] = [];
  for (const m of mirrors) {
    if (signal?.aborted) throw new Error('已取消安装');
    if (await probePypiMirror(m, signal)) {
      healthy.push(m);
      if (healthy.length >= 2) {
        // Keep the first couple verified mirrors ahead without delaying unnecessarily
        rest.push(...mirrors.slice(mirrors.indexOf(m) + 1));
        break;
      }
    } else {
      rest.push(m);
    }
  }
  return [...healthy, ...rest];
}

function isRetryableMirrorError(output: string): boolean {
  return /(403\s*Forbidden|404\s*Not Found|50\d|timeout|timed out|connection|failed to fetch|ssl|eof|reset|no solution found)/i.test(
    output,
  );
}

async function runUvPipWithFallback(
  uvBin: string,
  venvPython: string,
  packages: string[],
  env: NodeJS.ProcessEnv,
  mirrors: string[],
  options: {
    torchIndexUrl?: string;
    signal?: AbortSignal;
    onLine?: (line: string) => void;
    onMirrorSwitch?: (mirror: string, attempt: number, total: number) => void;
  },
): Promise<void> {
  const ordered = await orderHealthyMirrors(mirrors, options.signal);
  let lastErr = '';

  for (let i = 0; i < ordered.length; i++) {
    if (options.signal?.aborted) throw new Error('已取消安装');
    const mirror = ordered[i];
    if (i > 0) {
      options.onMirrorSwitch?.(mirror, i + 1, ordered.length);
    }

    const args = ['pip', 'install', '--python', venvPython, '--link-mode', 'copy', ...packages];
    if (options.torchIndexUrl) {
      args.push(
        '--index-url',
        options.torchIndexUrl,
        '--extra-index-url',
        mirror,
        '--index-strategy',
        'unsafe-best-match',
      );
    } else {
      args.push('--default-index', mirror);
    }

    const res = await runCommand(uvBin, args, env, options.signal, options.onLine);
    if (res.exitCode === 0) return;

    lastErr = res.stderr.trim() || res.stdout.trim();
    if (i < ordered.length - 1 && isRetryableMirrorError(lastErr)) {
      continue;
    }
    break;
  }

  throw new Error(lastErr || '依赖安装失败');
}

function findLocalModelScopeDir(modelsRoot: string, repoId: string): boolean {
  const [org, name] = repoId.split('/');
  return [
    path.join(modelsRoot, 'models', `${org}--${name}`, 'snapshots', 'master'),
    path.join(modelsRoot, `${org}--${name}`, 'snapshots', 'master'),
    path.join(modelsRoot, org, name),
    path.join(modelsRoot, 'models', org, name),
    path.join(modelsRoot, 'hub', org, name),
    path.join(modelsRoot, name),
  ].some((d) => existsSync(d));
}

async function createVenvFromConcretePython(
  uvBin: string,
  concretePython: string,
  venvDir: string,
  env: NodeJS.ProcessEnv,
  signal?: AbortSignal,
  onLine?: (line: string) => void,
): Promise<boolean> {
  const uvRes = await runCommand(
    uvBin,
    ['venv', venvDir, '--python', concretePython, '--link-mode', 'copy'],
    env,
    signal,
    onLine,
  );
  if (uvRes.exitCode === 0) return true;

  // Fallback directly to Python stdlib venv (creates zero NTFS junctions under RedirectionGuard)
  const pyRes = await runCommand(concretePython, ['-m', 'venv', venvDir], env, signal, onLine);
  return pyRes.exitCode === 0;
}

/**
 * One-click installer for optional Python-backed engines (Qwen3-ForcedAligner-0.6B
 * and FunASR Paraformer-zh). Uses uv to provision an isolated Python 3.12 venv
 * strictly inside `qwen3Dir` (never C:\ drive), bypasses Windows RedirectionGuard
 * NTFS junction errors (os error 448), rotates healthy PyPI mirrors to avoid 403s,
 * and downloads weights via ModelScope.
 */
export async function installManagedEngine(
  engine: ManagedEngineId,
  options: InstallManagedEngineOptions,
): Promise<void> {
  const emit = (percent: number, message: string, done = false) => {
    options.onProgress?.({ engine, percent, message, done });
  };

  const qwen3Dir = path.resolve(options.qwen3Dir);
  const modelDir = path.resolve(options.modelDir);
  const uvBin = resolveUvBinary(options.uvBinPath);

  const uvCacheDir = path.join(qwen3Dir, '.uv-cache');
  const uvPythonDir = path.join(qwen3Dir, '.python');
  const tmpDir = path.join(qwen3Dir, '.tmp');
  const venvDir = path.join(qwen3Dir, '.venv');
  const venvPython =
    process.platform === 'win32'
      ? path.join(venvDir, 'Scripts', 'python.exe')
      : path.join(venvDir, 'bin', 'python');

  for (const dir of [qwen3Dir, uvCacheDir, uvPythonDir, tmpDir]) {
    if (!existsSync(dir)) mkdirSync(dir, { recursive: true });
  }

  const baseEnv: NodeJS.ProcessEnv = {
    ...process.env,
    UV_CACHE_DIR: uvCacheDir,
    UV_PYTHON_INSTALL_DIR: uvPythonDir,
    UV_PYTHON_PREFERENCE: 'managed',
    UV_LINK_MODE: 'copy',
    PIP_CACHE_DIR: uvCacheDir,
    TMP: tmpDir,
    TEMP: tmpDir,
    PYTHONUTF8: '1',
    PYTHONUNBUFFERED: '1',
    PYTHONIOENCODING: 'utf-8',
    DISABLE_MODEL_SOURCE_CHECK: 'True',
  };

  const hasProxy = Boolean(options.proxyUrl && options.proxyUrl.trim());
  if (hasProxy) {
    baseEnv.HTTP_PROXY = options.proxyUrl!.trim();
    baseEnv.HTTPS_PROXY = options.proxyUrl!.trim();
  }
  const mirrors =
    options.downloadMirror === 'hf-mirror' && !hasProxy
      ? DOMESTIC_PYPI_MIRRORS
      : OFFICIAL_PYPI_MIRRORS;

  try {
    emit(5, '正在检查独立 Python 运行环境…');

    // Stage 1: Provision isolated Python 3.12 venv (with os error 448 RedirectionGuard bypass)
    if (!existsSync(venvPython)) {
      emit(10, '正在自动配置 Python 3.12 独立环境（无需手动安装）…');
      const existingConcrete = findExtractedManagedPython(uvPythonDir);
      let venvReady = false;

      if (existingConcrete) {
        emit(13, '检测到已下载的 Python 3.12，正在创建独立环境…');
        venvReady = await createVenvFromConcretePython(
          uvBin,
          existingConcrete,
          venvDir,
          baseEnv,
          options.signal,
        );
      }

      if (!venvReady) {
        const venvRes = await runCommand(
          uvBin,
          ['venv', venvDir, '--python', '3.12', '--link-mode', 'copy'],
          baseEnv,
          options.signal,
          (line) => {
            if (/download|install|cpython/i.test(line)) {
              emit(14, `配置 Python 环境：${line.slice(0, 60)}`);
            }
          },
        );
        if (venvRes.exitCode === 0) {
          venvReady = true;
        } else {
          // Even when uv hits os error 448 creating its minor-version NTFS junction,
          // the concrete cpython-3.12.x\python.exe is already extracted on disk!
          const extracted = findExtractedManagedPython(uvPythonDir);
          if (extracted) {
            emit(16, '已绕过系统链接限制，正在使用实文件 Python 创建环境…');
            venvReady = await createVenvFromConcretePython(
              uvBin,
              extracted,
              venvDir,
              baseEnv,
              options.signal,
            );
          }
          if (!venvReady) {
            throw new Error(
              `创建 Python 环境失败：${venvRes.stderr.trim() || venvRes.stdout.trim()}`,
            );
          }
        }
      }
    }

    if (!canPythonImport(venvPython, ['torch', 'torchaudio'], baseEnv)) {
      const useCuda = hasNvidiaGpu();
      const torchIndexUrl = useCuda
        ? 'https://download.pytorch.org/whl/cu124'
        : 'https://download.pytorch.org/whl/cpu';
      emit(
        22,
        useCuda
          ? '检测到 NVIDIA 显卡，正在安装 PyTorch GPU 加速版（体积较大，请耐心等待）…'
          : '正在安装 PyTorch CPU 版…',
      );
      try {
        await runUvPipWithFallback(
          uvBin,
          venvPython,
          ['torch==2.6.0', 'torchaudio==2.6.0'],
          baseEnv,
          mirrors,
          {
            torchIndexUrl,
            signal: options.signal,
            onMirrorSwitch: (m, idx, total) => {
              const host = m.replace(/^https?:\/\//, '').split('/')[0];
              emit(25, `镜像源受限，正在切换备用源（${idx}/${total}：${host}）…`);
            },
            onLine: (line) => {
              if (/download|installed|prepared|resolved/i.test(line)) {
                emit(32, `安装 PyTorch：${line.slice(0, 60)}`);
              }
            },
          },
        );
      } catch (err) {
        if (options.signal?.aborted) throw new Error('已取消安装');
        throw new Error(`安装 PyTorch 失败：${err instanceof Error ? err.message : String(err)}`);
      }
    } else {
      emit(42, '已检测到 PyTorch 运行环境，直接复用');
    }

    // Stage 2 & 3: Engine-specific packages + ModelScope weights
    if (engine === 'qwen3') {
      if (
        !canPythonImport(venvPython, ['qwen_asr', 'soundfile', 'librosa', 'modelscope'], baseEnv)
      ) {
        emit(50, '正在安装 Qwen3-ForcedAligner 依赖包…');
        try {
          await runUvPipWithFallback(
            uvBin,
            venvPython,
            ['qwen-asr', 'soundfile', 'librosa', 'modelscope'],
            baseEnv,
            mirrors,
            {
              signal: options.signal,
              onMirrorSwitch: (m, idx, total) => {
                const host = m.replace(/^https?:\/\//, '').split('/')[0];
                emit(52, `镜像源受限，正在切换备用源（${idx}/${total}：${host}）…`);
              },
              onLine: (line) => {
                if (/download|installed|prepared|resolved/i.test(line)) {
                  emit(56, `安装依赖：${line.slice(0, 60)}`);
                }
              },
            },
          );
        } catch (err) {
          if (options.signal?.aborted) throw new Error('已取消安装');
          throw new Error(
            `安装 qwen-asr 依赖失败：${err instanceof Error ? err.message : String(err)}`,
          );
        }
      } else {
        emit(62, 'qwen-asr 依赖已就绪');
      }

      const targetModelDir = path.join(qwen3Dir, 'models', 'Qwen', 'Qwen3-ForcedAligner-0.6B');
      if (!existsSync(path.join(targetModelDir, 'config.json'))) {
        mkdirSync(targetModelDir, { recursive: true });
        emit(68, '正在通过魔搭 ModelScope 免代理下载 Qwen3-ForcedAligner-0.6B（约 1.8 GB）…');
        const msEnv: NodeJS.ProcessEnv = {
          ...baseEnv,
          MODELSCOPE_CACHE: path.join(qwen3Dir, 'models'),
          HF_HOME: path.join(qwen3Dir, 'models'),
        };
        const pyScript = [
          'from modelscope import snapshot_download',
          `snapshot_download("Qwen/Qwen3-ForcedAligner-0.6B", local_dir=${JSON.stringify(targetModelDir)}, max_workers=4)`,
          'print("MODELSCOPE_DONE")',
        ].join('; ');
        const dlRes = await runCommand(
          venvPython,
          ['-c', pyScript],
          msEnv,
          options.signal,
          (line) => {
            if (/download|%|\d+M|\d+G/i.test(line)) {
              emit(82, `下载 Qwen3 模型：${line.slice(0, 60)}`);
            }
          },
        );
        if (dlRes.exitCode !== 0 || !existsSync(path.join(targetModelDir, 'config.json'))) {
          throw new Error(
            `下载 Qwen3-ForcedAligner 模型失败：${dlRes.stderr.trim() || dlRes.stdout.trim()}`,
          );
        }
      }

      emit(100, 'Qwen3-ForcedAligner-0.6B 安装完成，已就绪！', true);
      return;
    }

    // FunASR Paraformer-zh
    if (!canPythonImport(venvPython, ['funasr', 'jieba', 'modelscope'], baseEnv)) {
      emit(50, '正在安装 FunASR Paraformer-zh 依赖包…');
      try {
        await runUvPipWithFallback(
          uvBin,
          venvPython,
          ['funasr', 'jieba', 'modelscope'],
          baseEnv,
          mirrors,
          {
            signal: options.signal,
            onMirrorSwitch: (m, idx, total) => {
              const host = m.replace(/^https?:\/\//, '').split('/')[0];
              emit(52, `镜像源受限，正在切换备用源（${idx}/${total}：${host}）…`);
            },
            onLine: (line) => {
              if (/download|installed|prepared|resolved/i.test(line)) {
                emit(56, `安装依赖：${line.slice(0, 60)}`);
              }
            },
          },
        );
      } catch (err) {
        if (options.signal?.aborted) throw new Error('已取消安装');
        throw new Error(
          `安装 FunASR 依赖失败：${err instanceof Error ? err.message : String(err)}`,
        );
      }
    } else {
      emit(62, 'FunASR 依赖已就绪');
    }

    const funasrRoot = path.join(modelDir, 'funasr');
    if (!existsSync(funasrRoot)) mkdirSync(funasrRoot, { recursive: true });
    const msEnv: NodeJS.ProcessEnv = {
      ...baseEnv,
      MODELSCOPE_CACHE: funasrRoot,
      HF_HOME: funasrRoot,
    };

    for (let i = 0; i < FUNASR_MODELS.length; i++) {
      const m = FUNASR_MODELS[i];
      if (findLocalModelScopeDir(funasrRoot, m.repoId)) {
        emit(68 + (i + 1) * 9, `${m.shortName} 已存在，跳过下载`);
        continue;
      }
      const [org, name] = m.repoId.split('/');
      const localDir = path.join(funasrRoot, org, name);
      mkdirSync(localDir, { recursive: true });
      const basePct = 68 + i * 10;
      emit(basePct, `正在下载 ${m.shortName}（${i + 1}/${FUNASR_MODELS.length}）…`);
      const pyScript = [
        'from modelscope import snapshot_download',
        `snapshot_download(${JSON.stringify(m.repoId)}, local_dir=${JSON.stringify(localDir)}, max_workers=4)`,
        'print("MODELSCOPE_DONE")',
      ].join('; ');
      const dlRes = await runCommand(
        venvPython,
        ['-c', pyScript],
        msEnv,
        options.signal,
        (line) => {
          if (/download|%|\d+M|\d+G/i.test(line)) {
            emit(basePct + 5, `下载 ${m.shortName}：${line.slice(0, 56)}`);
          }
        },
      );
      if (dlRes.exitCode !== 0 || !findLocalModelScopeDir(funasrRoot, m.repoId)) {
        throw new Error(
          `下载 ${m.shortName} 失败：${dlRes.stderr.trim() || dlRes.stdout.trim()}`,
        );
      }
    }

    emit(100, 'FunASR Paraformer-zh 安装完成，已就绪！', true);
  } finally {
    // Clean temporary uv wheel cache to reclaim disk space
    for (const dir of [uvCacheDir, tmpDir]) {
      if (existsSync(dir)) {
        try {
          rmSync(dir, { recursive: true, force: true });
        } catch {
          // ignore cleanup lock
        }
      }
    }
  }
}
