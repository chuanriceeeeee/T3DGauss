# 一、环境准备、安装与复原备案（2026-11-23）

## 1. 完成状态与适用范围

**本机 Windows 原生环境已安装完成，并通过最小高斯训练链路验收。**已验证 GPU 计算与自动微分、KNN、高斯光栅化前后向、BVH 构建与查询、nvdiffrast 纹理采样反传，以及 200 步固定几何颜色拟合和 checkpoint 保存重载。

这里的“环境完成”指下述软件与计算链路可用；正式数据集、跨光照 BRDF 材质训练、GUI 窗口和论文质量复现尚未验证。200 步实验是同渲染器生成目标的环境检查，不是材质恢复成果。本文用于同学、老师复原已验证环境，不代表所有 GPU 或系统均已测试。

本节包含全部环境备案。以后新增实验日志从下一份一级标题开始追加。

## 2. 本机硬件与系统

| 项目 | 备案值 |
|---|---|
| 工作目录 | `D:\_project\T3DGauss`；其他电脑可使用自己的项目路径 |
| 系统 | Windows x64，24H2，Build 26100.6584 |
| GPU | NVIDIA GeForce RTX 5060 Ti，Compute Capability 12.0（sm_120） |
| GPU 显存 | nvidia-smi 报告 16311 MiB；PyTorch 报告约 15.93 GiB |
| NVIDIA 驱动 | 581.29 |
| CPU | Intel Core Ultra 7 265KF（成员提供，未通过本次工具重新核验） |
| 系统内存 | 未完成自动核验；建议训练设备 32GB 或以上 |
| 磁盘准备 | 建议预留至少 100GB SSD 工作空间；下载包、解包缓存、环境、数据和 checkpoint 分别占空间 |
| WSL / Docker / Conda | 本次安装和验证均未使用；不属于本路线前置条件 |

其他成员的 4050/4060 设备需按实际架构编译并缩减实验规模。本机脚本按 5060 Ti 固定为 `12.0`，不能把该编译产物直接复制到其他架构后视为可用。多台机器的显存不会自动合并。

## 3. 必须提前安装或准备的软件

| 软件或资源 | 本次固定版本/位置 | 用途与安装要求 |
|---|---|---|
| NVIDIA 显卡驱动 | 本机 581.29 | 能识别 5060 Ti，运行 cu128；无需仅为复原而降级较新的兼容驱动 |
| Git | 可用的 Git for Windows | 下载官方源码；本次未额外固定 Git 版本 |
| PowerShell | 本机使用 PowerShell；建议 PowerShell 7 x64 | 执行下列脚本；本次未固定具体补丁版本 |
| Visual Studio 2022 C++ 工具 | 本机 VS 17.14.15；MSVC 14.44.35207 | 安装“使用 C++ 的桌面开发”、MSVC v143 x64/x86 与 Windows SDK，不仅安装编辑器 |
| Windows SDK | 本机编译采用 10.0.26100.0 | C++/CUDA 编译和链接；其他 SDK 版本需自行验证 |
| uv | 0.9.5，`.tools/uv/uv.exe` | 管理项目 Python 与依赖 |
| Python | CPython 3.11.14，`.tools/python/` | 项目独立解释器，虚拟环境为 `.venv/` |
| PyTorch / torchvision | 2.7.1+cu128 / 0.22.1+cu128 | 支持本机 GPU 的计算、自动微分和 CUDA 运行库 |
| CUDA 编译组件 | CUDA 12.8.1 发布包，nvcc 12.8.93 | `.tools/cuda-12.8/`，编译研究扩展；与 PyTorch 自带运行库是不同部分 |
| Blender | 本机 4.5.3 LTS，`D:\Blender\blender.exe` | 后续生成合成数据；本次验证版本命令，未验证批量渲染脚本 |
| 官方源码与补丁 | 见第 5、7 节 | 构建 KNN、BVH、光栅化和 nvdiffrast |

`nvidia-smi` 中显示 CUDA 13.0 是驱动支持信息，不代表安装了 CUDA 13.0 Toolkit。此环境实际使用的 PyTorch CUDA 运行库和 nvcc 均为 12.8 系列。

Python 包分工：`numpy/scipy` 数值处理，`opencv-python/imageio/pyexr/OpenEXR` 图像和 EXR，`matplotlib` 可视化，`tensorboard/tqdm` 日志与进度，`kornia` 图像梯度，`dearpygui` GUI，`ninja/setuptools/wheel` 构建，`zstandard` 解压官方开发包。

## 4. 版本清单与归档文件

- [requirements-base.txt](requirements-base.txt)：直接依赖及版本。
- [requirements-windows.lock.txt](requirements-windows.lock.txt)：本机全部 48 个已安装包的快照，包含本机源码绝对路径，供审计使用。
- [requirements-windows-repro.txt](requirements-windows-repro.txt)：从快照提取的可跨路径包版本；排除 torch/torchvision 和本地源码包，这些按下文单独安装。
- [patches/r3dg-cuda128.patch](patches/r3dg-cuda128.patch)：研究代码 CUDA 12.8 兼容补丁。
- [records/environment/2026-11-23/](records/environment/2026-11-23/)：GPU 检查、扩展检查、构建日志、训练入口帮助及最小训练数值的持久归档。

`.venv`、`.tools`、`external` 和 `outputs` 是本地安装/运行目录，已列入 `.gitignore`。向其他同学交付源码时，必须一并交付本日志、`scripts`、`patches`、三份 requirements 和 `records`，不能只复制被忽略目录的二进制文件。

## 5. 下载并固定参考代码

在项目根目录执行。**本机已完成，无需重复克隆。**新机器首次复原按以下顺序操作：

```powershell
git clone --recursive https://github.com/NJU-3DV/Relightable3DGaussian.git external/Relightable3DGaussian
git -C external/Relightable3DGaussian checkout a102f14c7e34b7bd5e421990e6f1593d39ebab83
git -C external/Relightable3DGaussian submodule update --init --recursive

git clone --branch v0.3.3 --depth 1 https://github.com/NVlabs/nvdiffrast.git external/nvdiffrast
git -C external/nvdiffrast rev-parse HEAD
```

nvdiffrast 对应 commit 为 `729261dc64c4241ea36efda84fbf532cc8b425b8`。不要用仓库当前最新版替代固定版本后，仍称为同一环境。

## 6. 创建项目独立 Python 与安装依赖

在项目根目录执行，不修改其他课程的 Python 环境。以下示例使用可公开获取的固定版本；下载权限与代理根据自己的电脑配置。

```powershell
New-Item -ItemType Directory -Force .tools | Out-Null
Invoke-WebRequest https://github.com/astral-sh/uv/releases/download/0.9.5/uv-x86_64-pc-windows-msvc.zip -OutFile .tools/uv.zip
Expand-Archive .tools/uv.zip -DestinationPath .tools/uv -Force
.tools/uv/uv.exe --version

$env:UV_PYTHON_INSTALL_DIR = Join-Path $PWD '.tools/python'
$env:UV_CACHE_DIR = Join-Path $PWD '.tools/uv-cache'
.tools/uv/uv.exe python install 3.11.14 --no-bin
.tools/uv/uv.exe venv --python 3.11.14 .venv

.tools/uv/uv.exe pip install --python .venv/Scripts/python.exe torch==2.7.1 torchvision==0.22.1 --index-url https://download.pytorch.org/whl/cu128
.tools/uv/uv.exe pip install --python .venv/Scripts/python.exe -r requirements-windows-repro.txt --index-url https://pypi.org/simple
```

完整复原优先使用固定全部普通包的 `requirements-windows-repro.txt`；如仅安装直接依赖，可改用 `requirements-base.txt`，但其间接依赖解析结果可能变化。复原过程不要无条件执行包的全量升级。首次 torch 下载约 3GB，解压后更大；本次下载耗时约 39 分钟，与训练速度无关。

## 7. 准备 CUDA 编译组件并应用补丁

PyTorch wheel 提供运行库，但编译自定义 CUDA 扩展还需要 nvcc、头文件和导入库。采用 NVIDIA 官方组件的项目内安装，未运行系统级 CUDA 安装器。

| 来源 | 固定组件 |
|---|---|
| CUDA 12.8.1 官方 redistributable 清单 | cuda_nvcc 12.8.93、cuda_cudart 12.8.90、cuda_cccl 12.8.90 |
| NVIDIA 官方 Conda 通道的 Windows 开发包 | libcusparse-dev 12.5.8.93-0、libcublas-dev 12.8.4.1-0、libcusolver-dev 11.7.3.90-0、libcurand-dev 10.3.9.90-0 |

开发包安装的是头文件及导入库，不能省略：nvdiffrast 即时编译会包含 PyTorch CUDA 头文件，间接引用 `cusparse.h`、`cublas_v2.h`、`cublasLt.h`、`cusolverDn.h`。仅能运行 nvcc 或 PyTorch 并不证明这些文件齐全。

```powershell
# 依赖 zstandard 已在上一步安装。
.\scripts\setup_cuda.ps1

# 仅对新克隆、尚未打补丁的源码执行。
$patchFile = (Resolve-Path patches/r3dg-cuda128.patch).Path
git -C external/Relightable3DGaussian apply --check $patchFile
git -C external/Relightable3DGaussian apply $patchFile

.tools/cuda-12.8/bin/nvcc.exe --version
```

[setup_cuda.ps1](scripts/setup_cuda.ps1)封装了本机实际使用的下载与提取步骤：CUDA zip 使用发布清单 SHA256 校验，开发包使用官方元数据 checksum 校验；组件解压到 `.tools/cuda-12.8`。提取 `.conda` 的实现见 [extract_cuda_dev.py](scripts/extract_cuda_dev.py)。该封装脚本已做语法检查；尚未在另一台干净电脑端到端重装验证，下载源不可用时需按错误处理。

已修复的源码问题：`bvh/src/construct.cu` 中两个 `__device__` lambda 缺少显式返回类型，与 CUDA 12.8/CCCL 编译发生冲突。补丁分别添加 `-> aabb_type` 与 `-> uint64_t`，没有修改算法。当前工作区已应用补丁，不要重复应用；`git apply --reverse --check` 可检查补丁是否已在源码中。

## 8. 配置编译环境与安装四个源码包

```powershell
.\scripts\build_extensions.ps1
```

脚本通过 `vswhere` 自动定位 **VS2022** 的 C++ 工具链，不依赖老师或同学具有相同的 D 盘路径。若自动定位失败，可指定入口：

```powershell
.\scripts\build_extensions.ps1 -VcVars64 '自己的VS2022路径\VC\Auxiliary\Build\vcvars64.bat'
```

按顺序安装 `simple-knn`、`bvh-tracing`、`r3dg-rasterization`、`nvdiffrast`。采用 `--no-build-isolation --no-deps`，确保使用已固定的 PyTorch 构建，不额外安装另一版框架。nvdiffrast 安装后还需首次实际调用，触发即时编译；第 9 节完成这一环节。

脚本仅设置当前进程变量：

| 变量 | 值/用途 |
|---|---|
| CUDA_HOME / CUDA_PATH | 项目 `.tools/cuda-12.8` |
| TORCH_CUDA_ARCH_LIST | `12.0`，针对本机 5060 Ti；其他 GPU 改为对应架构并重新构建 |
| MAX_JOBS | `2`，控制编译并发 |
| UV_CACHE_DIR | 项目 `.tools/uv-cache`，避免默认缓存路径权限问题 |
| TORCH_EXTENSIONS_DIR | 项目 `.tools/torch-extensions`，存放即时编译产物 |
| DISTUTILS_USE_SDK | `1`，使用已初始化的 MSVC 环境 |
| PYTHONPATH | 官方研究仓库路径，由构建环境入口设置 |

## 9. 复原后的验收顺序与本机结果

新机器首次检查建议使用包含 MSVC 的环境；日常运行可只激活 Python。进入项目根目录：

```powershell
. .\scripts\enter_build.ps1

python scripts/check_gpu.py
python scripts/check_extensions.py
python scripts/check_training.py
python external/Relightable3DGaussian/train.py --help
.tools/uv/uv.exe pip check --python .venv/Scripts/python.exe
```

| 检查 | 本机结果 | 预期通过标志 |
|---|---|---|
| nvcc 编译 sm_120 并运行测试核函数 | 通过 | `CUDA_KERNEL_PASS`；源文件 `scripts/check_cuda.cu` |
| GPU 矩阵运算、反向传播、100 步 Adam | 通过 | `cuda_autograd: PASS`；损失约 0.04 → 4.94e-7 |
| KNN CUDA 运算 | 通过 | `KNN_CUDA_PASS` |
| 32×32 高斯前向与位置、颜色、特征梯度 | 通过 | `GAUSSIAN_FORWARD_BACKWARD_PASS` |
| BVH 构建、可见性查询 | 通过 | `BVH_BUILD_TRACE_PASS` |
| nvdiffrast 纹理采样与反传 | 通过 | `NVDIFFRAST_TEXTURE_BACKWARD_PASS` |
| 200 步固定几何高斯颜色拟合 | 通过 | MSE 约 8.06e-4 → 6.06e-13；`gaussian_optimization: PASS` |
| checkpoint 保存重载 | 通过 | `save_reload: PASS`，恢复后渲染结果一致 |
| 训练命令入口 | 通过 | `train.py --help` 正常打印参数 |
| 依赖一致性 | 通过 | 48 个已安装包检查无冲突 |

如需复核独立 CUDA 核函数，在 `enter_build.ps1` 后执行：

```powershell
nvcc -arch=sm_120 scripts/check_cuda.cu -o .tools/check_cuda.exe
.tools/check_cuda.exe
```

训练检查会生成 `outputs/environment/smoke_checkpoint.pt` 和 `training-check.json`，它们是环境样例，不是正式资产。不同设备、浮点实现下不要求损失末位相同，以脚本断言和有限梯度等条件为准。nvdiffrast 0.3.3 会清空架构环境变量并自行检测可见显卡，首次编译出现相关 warning 不代表失败，仍以实际输出为准。

## 10. 日常入口与故障处理

日常新开 PowerShell，在项目根目录执行：

```powershell
. .\scripts\activate.ps1
```

需要编译或第一次运行 nvdiffrast 时改用 `. .\scripts\enter_build.ps1`。若个人机器执行策略阻止已审阅的本地脚本，可仅为当前窗口设置 `Set-ExecutionPolicy -Scope Process Bypass`；不要为了本项目修改全局策略。

| 问题 | 处理 |
|---|---|
| `python` 指向其他课程环境 | 激活项目环境，或显式调用 `.venv/Scripts/python.exe` |
| GitHub/PyPI 直连失败 | 使用本人已有的有效代理；不要照抄他人的端口 |
| 需要代理下载 CUDA 组件 | `scripts/setup_cuda.ps1 -Proxy 'http://自己的代理地址:端口'` |
| uv/Git 需要代理 | 在当前终端设置 HTTP_PROXY、HTTPS_PROXY；Git 可用单次 `-c http.proxy=...` |
| uv 默认缓存无权限 | 设置项目内 UV_CACHE_DIR；激活脚本已包含 |
| 找不到 `cl` 或 `nvcc` | 核对 C++ 工作负载及项目 CUDA 组件，运行 enter_build.ps1 |
| 缺 `cusparse.h` 等头文件 | 补齐第 7 节开发包，不仅安装驱动或 torch |
| BVH 设备 lambda 返回类型报错 | 核对固定源码版本与兼容补丁 |
| 更换 GPU 后出现 kernel image/架构错误 | 核对 PyTorch 支持、编译架构，重新构建，不复用原 GPU 的二进制 |

本机下载时临时使用系统已有代理 `http://127.0.0.1:10808`，未修改全局代理或 PATH。此端口是本机情况，不是复原的必需配置。

## 11. 后续准备与范围限制

环境安装无需预先下载完整训练数据或论文 checkpoint。下一步需选择正式场景，按数据协议准备相机、RGB、Mask 与所需法线/深度，再验证几何训练、PBR 材质训练与 GUI。正式训练命令随数据集确认后另记，不使用最小颜色拟合结果替代。

当前未依赖 torch_scatter，故未安装原 README 中的全部旧依赖；本次已验证入口没有因此缺失。后续启用其他模块若新增依赖，应记录版本和用途。旧论文 checkpoint 与现代 PyTorch 的加载兼容性尚未验证，不应无条件改变所有 `torch.load` 的加载策略。

## 12. 官方来源

- [Relightable3DGaussian 官方代码与安装说明](https://github.com/NJU-3DV/Relightable3DGaussian)。本项目进行了必要的现代环境适配，未声称原环境原样可用。
- [nvdiffrast v0.3.3](https://github.com/NVlabs/nvdiffrast/tree/v0.3.3)。
- [PyTorch 固定历史版本安装说明](https://pytorch.org/get-started/previous-versions/)。
- [CUDA 12.8.1 官方组件清单](https://developer.download.nvidia.com/compute/cuda/redist/redistrib_12.8.1.json)。
- [NVIDIA 官方 Conda 通道](https://anaconda.org/nvidia)。
- [uv 0.9.5 官方发布](https://github.com/astral-sh/uv/releases/tag/0.9.5)。
- [Visual Studio 2022 Build Tools](https://visualstudio.microsoft.com/vs/older-downloads/)。
- [Blender 4.5 LTS](https://www.blender.org/download/lts/4-5/)。

## 13. VS Code 与环境复查（2026-11-25）

- `.vscode/settings.json` 指定项目 `.venv/Scripts/python.exe` 和 `external/Relightable3DGaussian` 静态分析路径；解决运行时 `sys.path` 修改未被 Pylance 识别的问题。配置路径与 `t3dgs.backend` 实际导入均检查通过。已有解释器选择的工作区仍应手动确认解释器。
- 通过 `scripts/enter_build.ps1` 后运行 `check_gpu.py` 与 `check_extensions.py`：CUDA 自动求导、KNN、高斯前向/反向、BVH 构建与追踪、nvdiffrast 纹理反向全部通过。Python 3.11.14、PyTorch 2.7.1+cu128、RTX 5060 Ti 16GB。
- nvdiffrast 过程仍打印自动选择 GPU 架构的提示，实际纹理反向检查通过；没有重装依赖。
- 保留样例经 `view_asset.py` 无窗口渲染通过，结果在 `outputs/environment_2026-11-25/sample.png`。本次没有重新验收 GUI 交互。

# 二、Blender 到材质高斯资产的流水线与接口备案（2026-11-23）

## 1. 阶段结论

已实际串通 **Blender 多视角/多光照导出 → 浮点通道标准化与校验 → RGB 几何训练 → 已知光照材质训练 → NPZ/PLY 资产导出 → 保存重载 → 留出集评价 → Python 调光与 GUI**。

本次为 64×64 球体回归样例，24 帧，1024 个高斯，几何与材质各训练 600 步。几何从随机体积点初始化，未用 Blender 表面真值；材质不使用 Albedo/Roughness 真值监督。此阶段的完成判据是接口贯通与结果可检查，不代表已达到物理材质恢复准确或论文复现质量。当前几何、法线和高光仍有误差。

## 2. 固定接口与代码入口

完整规范：[docs/06_流水线与接口规范_v1.md](docs/06_流水线与接口规范_v1.md)。协议版本 `1.0.0`；机器可读描述位于 [contracts](contracts/)。

| 交接环节 | 数据格式与约定 | 代码 |
|---|---|---|
| 场景配置 → Blender | JSON，固定种子、机位、方向光、材质和分辨率 | `configs/pipeline_smoke.json`、`scripts/blender_export.py` |
| Blender → 标准数据 | `.blend`、多层 32 位 EXR、raw_manifest；转为 manifest＋逐帧 float32 NPZ | `scripts/prepare_dataset.py` |
| 数据 → 训练 | 线性 RGB/Mask；CV 相机坐标；世界空间单位光照方向；独立相机/光照划分 | `t3dgs/data.py`、`t3dgs/backend.py` |
| 几何 → 材质阶段 | 激活后几何 NPZ＋来源 SHA256；训练恢复使用 raw checkpoint＋Adam 状态 | `scripts/pipeline.py` |
| 训练 → 资产 | asset.json＋激活后 NPZ＋binary_little_endian PLY | `t3dgs/asset.py` |
| 资产 → 展示/评价 | 统一加载器与 PBR 渲染；禁止把官方 raw PLY 当成物理参数 | `scripts/view_asset.py`、`pipeline.py evaluate` |
| 标准数据 → 官方基线 | 固定单光照 transforms JSON＋RGBA PNG＋随机点云 | `scripts/export_baseline.py` |

NPZ 帧包含 `rgb,mask,albedo,roughness,normal_ws,position_ws,depth_z,valid_surface`。资产包含 `xyz,scale,rotation_wxyz,opacity,normal_ws,albedo,roughness`。详细形状、单位、背景、边缘、颜色和激活语义见规范；字段语义变更需要协议升级。

## 3. 复现命令

从 Blender 重新生成并跑完整流程：

```powershell
.\scripts\run_pipeline.ps1 -Dataset data/reproduce_scene -Run outputs/reproduce_run
```

使用保留数据重新训练，不需要重新渲染 Blender：

```powershell
.\scripts\run_pipeline.ps1 -Dataset fixtures/sphere_smoke_v1/dataset -Run outputs/reproduce_fixture
```

直接加载已经保留的材质高斯：

```powershell
. .\scripts\activate.ps1
python scripts/view_asset.py --asset fixtures/sphere_smoke_v1/asset --dataset fixtures/sphere_smoke_v1/dataset --gui
```

当前 Blender 默认位置为 `D:\Blender\blender.exe`，不同电脑通过 `-Blender` 指定。数据集已有 manifest 时只做校验，不覆盖重导；修改配置需选择新目录。脚本对每一阶段检查退出码，Blender 显式启用 Python 错误退出码。

## 4. 通过的检查及实际结果

| 检查 | 结果 |
|---|---|
| Blender 脚本导出 | 24 帧及 `.blend` 保存成功；原始 EXR/AOV 保留 |
| 通道及相机校验 | 通过；位置反投影到像素的中位误差约 0.0327px |
| AOV 材质与法线方向检查 | 通过；内部像素材质值匹配配置，法线与球面世界方向一致 |
| 官方数据入口 | `readNerfSyntheticInfo()` 加载通过：4 训练机位、1 测试机位、1024 点 |
| 两阶段连续编排 | 新 run `outputs/pipeline_v1_acceptance` 完成并输出 `PIPELINE_PASS` |
| 物理资产 NPZ/PLY | 全字段一致、范围与校验和检查通过 |
| 固定几何交接 | 材质资产中的几何数组与输入几何 NPZ 逐值一致 |
| checkpoint 恢复 | 几何/材质分别在临时副本中续训到 602 步，通过；原样例保留 600 步 |
| GUI | 自动创建窗口，切换粗糙度视图与灯光强度，12 帧后关闭通过 |
| 独立资产使用 | 从 fixtures 重载，在另一光源方向下输出图像通过 |
| 契约负例测试 | 7 项通过，覆盖划分泄漏、错误相机、越界路径、非法物理参数及文件损坏 |

最终接受样例的线性前景 RGB PSNR（固定 peak=1）：train 约 34.30dB，test_view 约 34.71dB，test_light 约 28.83dB，test_joint 约 29.40dB。完整每帧指标在归档 metrics 中。这些数字只对应小型球体，不证明材质分解正确，不用于预先承诺正式实验表现。

当前实现复用参考库的高斯光栅化、模型和 GGX；几何为固定点数、SH degree=0，材料采用已知方向光、线性前景 L1 和可选二维边缘感知平滑。未启用增密裁剪、BVH 阴影或间接光，Blender 与训练 BRDF 仍需跨渲染器校准。新增静物与复杂光照前，应先完成这些精度工作。

## 5. 留档与下一阶段边界

- [fixtures/sphere_smoke_v1](fixtures/sphere_smoke_v1/)：完整小型数据（含原始 EXR 和 `.blend`）、配置与已训练物理材质资产；不被 data/outputs 忽略规则排除。
- [records/pipeline/2026-11-23](records/pipeline/2026-11-23/)：新 run 的几何/材质 checkpoint、配置、指标、预测图、运行日志、测试与独立换光结果。
- `data/` 与 `outputs/`：开发运行目录，不作为唯一留档位置。临时续训副本自动清理。
- 验收工具：`tests/test_contracts.py`、`scripts/check_pipeline_resume.py`、`view_asset.py --gui-smoke`。

后续优先提高多视角几何和法线质量，校准光源/BRDF，增加复杂静物，再进行正式消融。新增功能必须继续通过版本化接口，不能把真值几何辅助实验与 RGB 重建结果混记。

# 三、可微材质反演入门实验（2026-11-25）

新增 `scripts/learn_materials.py` 与 `docs/07_第一步_可微材质反演练习.md`。固定解析半球的几何、法线、相机及光源，用同一 `t3dgs.backend.shade()` 生成目标并拟合一个共享 Albedo 与 Roughness；两盏灯用于 RGB L1 训练，一盏灯只评价。

默认 400 步：训练 L1 从约 0.11190 降至 0.000410；Albedo 最大绝对误差约 0.00112，Roughness 误差约 0.00293，保留光照 L1 约 0.000382。初次 raw 材质梯度均非零且有限。运行结果与比较图保留在 `records/materials/2026-11-25/`。

该实验不使用高斯光栅化、不学习几何、不导出材质高斯体；只验证受控情况下的材质优化链路，不代表 Blender 跨渲染器校准或正式材质恢复已经完成。项目原有数据与资产接口未更改。

# 四、三物体数据导出与验收（2026-12-06）

按 `configs/still_life_256_v1.json` 完成 256×256、16 机位 × 8 灯光的 128 帧导出、NPZ 转换和原协议校验。数据在 `data/still_life_256_v1/`，证据在 `records/datasets/2026-12-06/`，步骤与边界见 `docs/08_三物体数据准备与验收.md`。

`blender_export.py` 扩展多物体和逐机位仰角，修正贴入方案中 `dict.get` 默认实参提前求值导致的 `KeyError`。继续兼容旧单球字段，输出协议维持 v1。新增 `check_scene_dataset.py` 检查已知材质 AOV、画面边缘及当前初始化包围盒，并生成全部机位接触表。

128 帧校验通过，重投影中位误差约 0.033746px；train 48、val_view 8、val_light 24、val_joint 4、test_view 8、test_light 24、test_joint 4、unused 8。16 机位第一灯光下前景边界最小间距 38px，三个材质可见且 Roughness AOV 正确。旧单球重新导出并校验通过；相较 fixture，RGB 最大误差约 3.40e-6、法线约 1.79e-7，其余通道一致；原 7 项契约测试通过。

本轮只完成数据准备，未训练该场景。0 次间接反弹仍保留直接阴影，当前训练前向没有遮挡项且 BRDF 尚需校准，不能预先承诺 Roughness/多光照消融差距。完整端到端验收仍仅为原小型球体。

# 五、三物体主模型训练与评测（2026-12-06）

按用户指定参数在 `outputs/still_life_256_main/` 完成 6144 高斯、2000 步几何训练与 1600 步多光照材质训练，以及 120 帧评测。Measure-Command 墙钟耗时分别为 52.79s、30.29s、41.65s，合计 124.73s（含进程启动、数据验证和读写）。

test_view：PSNR 27.55dB、Albedo MAE 0.05134、Roughness MAE 0.19235；test_light：27.52dB、0.05199、0.19424。两张留出光照 debug 图的材质分布未满足检查要求。test_light 红球粗糙度均值 0.4227（目标 0.18），哑光球 0.5419（目标 0.82）；因此未启动条件性单光照/固定粗糙度消融。

新增 `scripts/analyze_material_run.py`，从已生成的评测 NPZ 统计逐物体材质、法线、深度误差及有效覆盖率。报告与失败分析见 `docs/09_三物体主模型训练与失败分析.md`；完整计时、日志、checkpoint、资产、指标、代表图及代码快照归档于 `records/training/2026-12-06/`。资产加载校验通过，6144 个高斯，几何数组与材质阶段输入逐值一致。未运行该场景 GUI 验收；尚不能声称物理材质正确恢复。

# 六、v2 材质优化组合实验（2026-12-06）

复用相同几何，材质从头训练 3200 步，Albedo/Roughness 分组学习率 0.025/0.08，smooth=0.03。修复首次开启平滑暴露的 4 通道材质图与 3 通道边缘权重维度冲突：分别正则 Albedo 和 Roughness 后相加。成功训练/评测耗时 43.58s/23.46s（不含首次失败与后续检查）。

test_light Roughness MAE 从 0.19424 升至 0.30902；红球均值 0.19203 接近目标 0.18，但圆柱/哑光球降至 0.17488/0.24992，远离 0.45/0.82。材质图仍未通过指定检查，两组条件性消融未启动。完整分析见 `docs/09_三物体主模型训练与失败分析.md` 第 6 节，证据在 `records/training/2026-12-06/v2/`。

新 run 默认使用分组学习率；旧 checkpoint 续训保留原分组和学习率，并拒绝混改平滑权重。旧续训探针、新分组临时副本续训及改权重拒绝检查均通过，原 7 项契约测试通过。主 v2 步数仍为 3200，几何与主模型逐值一致。梯度量级、二维平滑以及阴影归因仍需受控实验，不能从本轮组合实验推断单一原因。

# 七、正式消融结果核对与交互展示验收（2026-12-06）

本轮发现 `still_life_256_main_v3`、`still_life_256_single_light`、`still_life_256_fix_r05` 已有训练、资产及评测结果；未重复训练或覆盖原 run。通过新工具 `scripts/audit_ablation_runs.py` 核对三组均为 3200 步、smooth=0、同一几何/数据/实现、正确优化器配置、完整 120 帧评测；独立复算每组两帧 RGB 指标，NPZ/PLY 资产和固定粗糙度字段检查通过。本轮未补填三组历史运行耗时。

test_light：v3/单光照/固定0.5 的 PSNR 为 27.4503/25.2059/27.5758dB，Albedo MAE 为 0.05499/0.12768/0.05405，Roughness MAE 为 0.20276/0.20833/0.22566，材质覆盖率均约 93.32%。多光照改善换光表现，但学习 Roughness 没有在所有指标上优于固定值；三组均不构成高质量物理恢复证明。

加载 v3 进行实际窗口检查，拖动方向与强度、切换 Beauty/Roughness，并保留截图。扩展 `--gui-smoke` 遍历全部五种视图并检查灯光倍率，通过。验收发现 DearPyGUI color 返回0–255，原 GUI 忘记归一化导致默认白色光照放大255倍；现修复为基准 radiance×color/255×intensity。此修复不影响训练/评测或无窗口导出。

已导出 direction=[1,-1,1.5] 与 [-1,1,1.5]、intensity=1.2 的两套 PNG/线性NPZ/JSON，保留于 `outputs/viewer/` 与 `records/final/2026-12-06/`。GUI验收窗口恢复Beauty并保留。课程报告见 `docs/10_最终消融与交互展示报告.md`，三条简历模板与六问回答见 `docs/11_简历描述与面试问答.md`。最终证据归档包含三组 checkpoint/资产/metrics、共享几何、代表预测、源代码及校验和。不声称完成 UE5/Lumen、阴影/GI 或已测量实时帧率。
