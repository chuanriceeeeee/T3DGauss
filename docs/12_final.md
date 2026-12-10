# 受控光照下的高斯材质反演与交互式重光照——课程项目实验报告

> **项目代号**：T3DGauss  
> **日期**：2026-12-08  
> **团队成员**：廖彦滨（组长，WP2 图形算法与材质反演）、宋剑君（WP1 数据与基线）、袁嘉怡（WP3 训练与实验平台）、李萍（WP4 展示与成果整理）

## 1. 项目背景与研究问题

### 1.1 背景说明

3D Gaussian Splatting（3DGS）用显式三维高斯配合球谐函数（SH）拟合多视角图像，能以较高帧率完成静态场景的新视角合成 [1]。但这种做法把物体固有色、入射光和遮挡阴影一起压进了视角相关颜色里，哪怕把球谐高阶项去掉，颜色依然随采集时的光照固定，换一盏灯就无法得到合理的明暗和高光。

可重光照 3DGS（如 Relightable 3D Gaussians [2]）把法线和 BRDF 参数直接挂到每个高斯上，从而把外观拆成几何、材质与光照几部分。本课程项目以该仓库为底层参考，在受控合成数据上搭建了从数据导出、几何与材质两阶段训练到交互调光的完整流程，并通过留出测试和消融实验检验实际分解效果。

### 1.2 实验限定与关注的问题

如果在第一版里同时放开未知环境光、间接光和复杂材质，很难判断渲染误差究竟来自几何、光照还是 BRDF。因此本项目先将范围限定在静态、不透明、非金属电介质（固定 $F_0 = 0.04$），使用已知相机、已知方向光、场景线性色彩空间以及零反弹直接光（`max_bounces = 0`），围绕三个具体问题展开实验：

1. 固定重建后的几何、法线和已知光照时，只靠线性 RGB 图像监督，逐高斯 Albedo 和 Roughness 能恢复到什么程度？
2. 相比只用单盏训练灯，引入多方向光照对抑制明暗与固有色混淆、改善未见光照下的重打光效果有多大帮助？
3. 相比把粗糙度写死为常数（`r = 0.5`），放开逐高斯粗糙度优化能否降低粗糙度误差并改善高光？如果收益有限，瓶颈主要在哪里？

## 2. 数据构建与接口约定

### 2.1 整体流程

为了避免各模块之间出现坐标、通道顺序或文件版本对不上的问题，我们统一使用 `schema_version = 1.0.0` 的数据与资产格式，由 `t3dgs/data.py`、`t3dgs/asset.py` 和 `contracts/*.schema.json` 做运行时检查。整条管线分为五个步骤：

1. 场景导出（`scripts/blender_export.py`）：在 Blender 4.5.3 LTS 中用 Cycles CPU 渲染 32 位多层 EXR（16 采样、`max_bounces = 0`、关闭降噪）。`Combined`、`Normal`、`Depth` 走渲染通道；`Albedo`、`Roughness`、`PositionWS` 通过材质 AOV 输出，避免把受光照影响的颜色误当成固有色。
2. 数据转换与校验（`scripts/prepare_dataset.py`、`t3dgs/data.py`）：把多层 EXR 整理成 `float32`、HWC 排列的逐帧 `.npz`，包含 `rgb`、`mask`、`albedo`、`roughness`、`normal_ws`、`position_ws`、`depth_z`、`valid_surface` 共 8 个通道，并写入 `manifest.json` 及其 SHA-256 校验和。
3. 两阶段训练（`scripts/pipeline.py`）：第一阶段用单光照重建几何，第二阶段冻结几何，用多光照数据反演材质。
4. 资产封装（`t3dgs/asset.py`）：把激活后的 18 维物理参数同时写为 `gaussians.npz`、小端二进制 `gaussians.ply` 和 `asset.json`。加载时会核对文件哈希，并逐元素检查 NPZ 与 PLY 数值是否完全一致。
5. 评测与查看（`scripts/pipeline.py evaluate`、`scripts/view_asset.py`）：评测端和交互端共用同一个 `pbr_render()`，分别输出定量指标、调试拼图和 DearPyGUI 实时调光画面。

### 2.2 坐标系、线性颜色与重投影核验

多视角三维项目最容易在相机矩阵和颜色空间上出隐性错误，代码中对这两处做了硬性约束：

世界坐标系固定为右手系、`+Z` 朝上、单位米。Blender 相机局部轴为 `(X右, Y上, -Z前)`，OpenCV 相机轴为 `(X右, Y下, +Z前)`，两者通过下式转换：

$$
\mathbf{T}_{\text{c2w,cv}} = \mathbf{T}_{\text{c2w,blender}} \cdot \mathrm{diag}(1, -1, -1, 1)
$$

调用底层 3DGS 光栅化器时，先求逆得到 $\mathbf{T}_{\text{w2c}} = \mathbf{T}_{\text{c2w,cv}}^{-1}$，再把旋转部分转置为 $\mathbf{R}^T$ 传入以匹配参考库接口。训练和评测一律使用黑底预乘的场景线性 RGB（`scene_linear_premultiplied_black`），线性到 sRGB 转换只用于保存预览 PNG。图像左上角为原点，像素中心按 `(u + 0.5, v + 0.5)` 计算；`depth_z` 直接由 `position_ws` 变换到相机空间后的正 $Z$ 分量导出，避免与射线距离混淆。

`Dataset.validate()` 在每次训练前都会检查所有帧的旋转矩阵正交性（$R^T R = I, \det(R) = 1$）、光照单位向量、深度一致性以及像素重投影误差，只要中位重投影误差超过 `0.75 px` 就会直接报错中止。

### 2.3 场景与划分设计

实验用到了两组自建合成数据：先用 64×64 单球体（`sphere_smoke_v1`，24 帧）跑通接口与消融脚本，再构建 256×256 三物体多材质静物（`still_life_256_v1`，128 帧）作为主实验场景。三个物体全部放在 `[-0.7, 0.7]³` 初始化包围盒内，颜色和粗糙度刻意拉开了差距：

| 物体名称 | 几何形状 | 空间位置（米） | 真值 Albedo（线性 RGB） | 真值 Roughness | 选材考虑 |
| :--- | :--- | :---: | :---: | :---: | :--- |
| `GlossyRedSphere` | UV 球（半径 0.28） | `[-0.30, -0.18, 0.00]` | `[0.65, 0.14, 0.10]` | `0.18` | 高光集中，测低粗糙度拟合 |
| `MediumBlueCylinder` | 圆柱（半径 0.22，高 0.52） | `[0.32, -0.16, 0.00]` | `[0.14, 0.36, 0.62]` | `0.45` | 中等粗糙度，带硬边轮廓 |
| `MatteOchreSphere` | UV 球（半径 0.27） | `[0.00, 0.32, 0.02]` | `[0.52, 0.48, 0.16]` | `0.82` | 接近哑光，与红球形成对比 |

相机和光源各自独立划分，交叉组合后把 `val` 与 `test` 的混合项标记为 `unused` 丢弃，防止调参阶段发生信息泄漏。主场景共有 16 个机位（12 训练含 20°/48° 双仰角、2 验证、2 测试，相机半径 2.6 m）和 8 组方向光（4 训练、2 验证、2 测试）：

| 相机 \ 光照 | `train`（4 组） | `val`（2 组） | `test`（2 组） |
| :--- | :---: | :---: | :---: |
| **`train`（12 机位）** | `train`（48 帧） | `val_light`（24 帧） | `test_light`（24 帧） |
| **`val`（2 机位）** | `val_view`（8 帧） | `val_joint`（4 帧） | `unused`（4 帧，丢弃） |
| **`test`（2 机位）** | `test_view`（8 帧） | `unused`（4 帧，丢弃） | `test_joint`（4 帧） |

`still_life_256_v1` 已通过 `Dataset.validate()` 和 `scripts/check_scene_dataset.py` 检查：数据指纹为 `8323c76721bf0f463b7ba7c4f534459a0b4f4902d62d3659e72c7692831d3b2c`，中位重投影误差为 `0.0337 px`，全部机位均未贴边，三物体的材质 AOV 真值最大误差小于 `1e-4`。

> **配图位置 1**：插入 `outputs/still_life_256_audit/camera_contact_sheet.png`（16 机位渲染总览）。

## 3. 方法实现：两阶段重建与可微 PBR 反演

### 3.1 着色公式与参数映射

在 `t3dgs/backend.py` 中，每个高斯包含位置 $\mathbf{x}$、尺度 $\mathbf{s}$、四元数旋转 $\mathbf{q}$、不透明度 $o$、世界空间单位法线 $\mathbf{n}$、反照率 $\boldsymbol{\rho}$ 和感知粗糙度 $r$。方向光直接照明采用 Lambert 漫反射加微表面 GGX 镜面反射，当前版本未加阴影可见性项和间接光（即 $V = 1$）：

$$
L_o = \left(\frac{\boldsymbol{\rho}}{\pi} + f_{\text{GGX}}(\mathbf{n}, \mathbf{v}, \mathbf{l}, r, F_0)\right) \odot L_i \cdot \max(\mathbf{n} \cdot \mathbf{l}, 0)
$$

其中 $\mathbf{l}$、$\mathbf{v}$ 分别是从表面指向光源和相机的单位向量，$F_0$ 固定为 `0.04`，GGX 粗糙度按 $\alpha = r^2$ 映射 [4]，`f_GGX` 复用参考库 `gaussian_renderer/neilf.py` 中的 `GGX_specular`。

由于 Adam 优化器会对参数做无约束加减，直接更新物理值容易越界或在极低粗糙度处出现数值异常。因此优化器只更新无约束的叶子张量 `raw_a` 和 `raw_r`，前向渲染时再通过 Sigmoid 映射回合法区间：

$$
\boldsymbol{\rho} = \sigma(\text{raw\_a}) \in (0, 1)^3, \quad r = 0.05 + 0.95\,\sigma(\text{raw\_r}) \in (0.05, 1)
$$

### 3.2 光栅化与两阶段训练

`pbr_render()` 先对每个高斯算出着色后的线性 RGB，再把 `albedo`、`roughness`、归一化 `normal_ws` 和手动投影出的相机轴向深度 $z_i$ 拼成特征向量，一起送入 `GaussianRasterizer` 做 Alpha Blending。输出的特征图和深度图都会除以累计不透明度 `out[3].clamp_min(1e-6)`，保证材质图和深度图采用相同的加权平均语义。

为了把几何误差和材质学习尽量拆开，训练分两步走：

第一阶段（`pipeline.py geometry`）只用单盏训练灯 `l000` 下的 12 个训练机位。我们在 `[-0.7, 0.7]³` 内随机撒 6144 个高斯点与随机法线（不用真值表面点云初始化），关闭增密与裁剪并将 `SH degree` 设为 0，使用以下四项加权损失训练 2000 步：

$$
\mathcal{L}_{\text{geo}} = 0.8\,\mathcal{L}_1(\hat{I}, I) + 0.2\,(1 - \mathrm{SSIM}(\hat{I}, I)) + 0.1\,\mathrm{BCE}(\hat{\alpha}, M) + 0.01\,\mathcal{L}_{\text{normal}}(\hat{N}, N_{\text{pseudo}}.\mathrm{detach}())
$$

其中 $N_{\text{pseudo}}$ 是光栅化器从深度图算出的伪法线，用 `.detach()` 截断梯度后作为法线朝向的参考。

第二阶段（`pipeline.py materials`）读取并校验第一阶段保存的 `geometry.npz`，将位置、尺度、旋转、不透明度和法线全部冻结，在全部 48 帧多光照训练图上只优化 `raw_a` 和 `raw_r`。损失函数以前景掩码加权的线性 RGB L1 为主，并预留了边缘感知平滑项以及 `--single-light`、`--fix-roughness` 两个消融开关：

$$
\mathcal{L}_{\text{mat}} = \frac{\sum |(\hat{I} - I) \odot M|}{3\sum M + 10^{-8}} + \lambda_{\text{smooth}}\,\mathcal{L}_{\text{smooth}}
$$

### 3.3 P0 阶段最小验证

接入完整 3DGS 前，我们先做了两项独立检查，确认着色公式和反向传播本身没有写错：

- 解析半球反演（`scripts/learn_materials.py`）：固定已知法线的解析半球，用 2 盏训练灯和 1 盏留出灯优化 4 个共享材质参数（400 步，`lr = 0.05`）。目标 Albedo `[0.45, 0.20, 0.08]` 收敛到 `[0.44888, 0.20081, 0.08055]`，目标 Roughness `0.35` 收敛到 `0.35293`；训练 L1 从 `0.11190` 降到 `0.000410`，未参与优化的第 3 盏灯 L1 为 `0.000382`。
- 有限差分核对（`scripts/check_shade_gradients.py`）：在 `float64` 下对 `t3dgs.backend.shade` 的 `albedo`、`roughness` 梯度跑 `torch.autograd.gradcheck`，通过 `eps=1e-6, atol=1e-7, rtol=1e-4` 检验（输出 `SHADE_GRADCHECK_PASS`）。

## 4. 环境配置与 Blackwell 架构适配

### 4.1 实测软硬件环境

参考仓库 `Relightable3DGaussian`（commit `a102f14c7e34b7bd5e421990e6f1593d39ebab83`）原始配置为 Python 3.7、PyTorch 1.12.1 和 CUDA 11.x，无法直接在本机 RTX 5060 Ti（Blackwell 架构，Compute Capability 12.0 / `sm_120`）上运行。我们改用新版工具链并重新编译了全部扩展：

| 项目 | 实际配置 |
| :--- | :--- |
| GPU 与驱动 | NVIDIA GeForce RTX 5060 Ti（16311 MiB，Blackwell `sm_120`），驱动 `581.29` |
| CPU 与系统 | Intel Core Ultra 7 265KF，Windows，VS2022（MSVC `14.44.35207`） |
| 软件与框架 | Blender `4.5.3 LTS`；Python `3.11.14`（`.venv` + `uv 0.9.5`）；PyTorch `2.7.1+cu128`、`torchvision 0.22.1+cu128` |
| CUDA 与扩展 | CUDA `12.8.1`（`nvcc 12.8.93`）；面向 `sm_120` 编译 KNN、BVH、可微光栅化及 `nvdiffrast v0.3.3` |

### 4.2 编译问题处理与耗时记录

在 CUDA 12.8 / CCCL 下编译 BVH 扩展时，`construct.cu` 中有两个设备端 lambda 无法自动推导返回类型导致报错。我们在不改动算法的前提下补上了显式返回类型（`aabb_type` 和 `uint64_t`），把改动保存为 `patches/r3dg-cuda128.patch`，通过 `scripts/build_extensions.ps1` 完成重编译，并逐项验证了 KNN、BVH、光栅化反向传播和 `nvdiffrast` 采样。

在 RTX 5060 Ti 上跑 `still_life_256_v1`（256×256，6144 高斯）时，用 `Measure-Command` 测得的进程墙钟耗时（含数据校验、读取与保存）如下：几何重建 2000 步约 `52.79 s`，材质训练 1600 步约 `30.29 s`（3200 步约 `43.58 s`），全量 120 帧评测与出图约 `23.46 s – 41.65 s`。

## 5. 实验结果与消融分析

### 5.1 指标口径

所有实验采用同一套评测脚本：RGB MAE 和 PSNR 在场景线性空间的前景掩码内计算，PSNR 固定 `peak = 1` 并对逐帧结果取均值；Albedo MAE 和 Roughness MAE 仅在真值有效内部表面（`valid_surface > 0.5`）与预测高覆盖区域（`alpha > 0.95`）的交集上统计，同时输出有效材质覆盖率。

### 5.2 64×64 单球冒烟测试（`sphere_smoke_v1`）

在 64×64 单球（1024 高斯，600 步几何 + 600 步材质，三组复用同一份几何）上先跑通了消融流程：

| 实验组（64×64 单球） | `test_light` PSNR ↑ | `test_joint` PSNR ↑ | `test_light` Albedo MAE ↓ | `test_light` Roughness MAE ↓ |
| :--- | :---: | :---: | :---: | :---: |
| 主模型（多光照 + 学习 Roughness） | 28.93 | 29.47 | 0.0818 | **0.0744** |
| 消融 A（单光照 + 学习 Roughness） | 27.94 | 27.88 | 0.1242 | 0.1031 |
| 消融 B（多光照 + 固定 Roughness=0.5） | **29.11** | **29.64** | **0.0788** | 0.1500 |

可以看到，单光照已经让 Albedo MAE 增加了 52%，`test_joint` PSNR 下降了 1.59 dB；学习 Roughness 把粗糙度误差从 0.150 降到了 0.074。但由于 64×64 单球分辨率偏低、材质单一，固定 `0.5` 和学习 Roughness 在 RGB PSNR 上拉不开差距，因此我们进一步在 256×256 三物体场景上做了正式消融。

### 5.3 256×256 三物体正式消融（`still_life_256_v1`）

三组正式实验严格复用同一份 6144 高斯几何（`geometry_sha256 = 4819b26e...` 逐值一致），材质阶段均训练 3200 步且关闭平滑（`smooth = 0.0`），并经 `scripts/audit_ablation_runs.py` 核对文件哈希与独立帧重算指标。`test_light` 有效材质覆盖率为 `93.32%`，`test_view` 和 `test_joint` 为 `93.40%`：

| 留出划分 | 实验配置 | PSNR ↑ | RGB MAE ↓ | Albedo MAE ↓ | Roughness MAE ↓ |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **`test_view`** | 多光照 + 学习 Roughness（v3） | 27.5525 | **0.00757** | 0.05470 | 0.21081 |
| **`test_view`** | 单光照 + 学习 Roughness | 26.6386 | 0.01406 | 0.12192 | **0.20544** |
| **`test_view`** | 多光照 + 固定 Roughness=0.5 | **27.5528** | 0.00766 | **0.05371** | 0.22071 |
| **`test_light`** | 多光照 + 学习 Roughness（v3） | 27.4503 | **0.00857** | 0.05499 | **0.20276** |
| **`test_light`** | 单光照 + 学习 Roughness | 25.2059 | 0.02080 | 0.12768 | 0.20833 |
| **`test_light`** | 多光照 + 固定 Roughness=0.5 | **27.5758** | 0.00866 | **0.05405** | 0.22566 |
| **`test_joint`** | 多光照 + 学习 Roughness（v3） | 27.2284 | **0.00807** | 0.05470 | 0.21081 |
| **`test_joint`** | 单光照 + 学习 Roughness | 25.3744 | 0.02135 | 0.12192 | **0.20544** |
| **`test_joint`** | 多光照 + 固定 Roughness=0.5 | **27.2548** | 0.00835 | **0.05371** | 0.22071 |

从表中的数据可以得出两点比较清楚的观察：

第一，多光照相比单光照的提升非常明显。在未见光照（`test_light`）上，PSNR 从 `25.21 dB` 升到 `27.45 dB`（`+2.24 dB`），RGB MAE 下降 `58.8%`（`0.02080 → 0.00857`），Albedo MAE 下降 `56.9%`（`0.12768 → 0.05499`）；在联合留出集 `test_joint` 上 PSNR 也提升了 `1.85 dB`。单盏灯下，阴影或背光处的暗部很难区分是光照弱还是物体本身颜色深，优化器容易把明暗信息直接拟合进 Albedo；换成 4 组方向光后，同一表面在不同光照下明暗交替，Albedo 的歧义明显减少。

第二，学习 Roughness 相比固定 `0.5` 在 `test_light` 和 `test_joint` 上都压低了 Roughness MAE（`0.2257 → 0.2028`、`0.2207 → 0.2108`）和 RGB MAE（`0.00866 → 0.00857`、`0.00835 → 0.00807`），但 PSNR 几乎持平（`27.45` 对 `27.58`），且 `0.20` 左右的 Roughness MAE 仍然偏大，说明粗糙度恢复受限于当前管线的其他因素。

### 5.4 交互式重打光验证

使用 `scripts/view_asset.py` 加载 `still_life_256_main_v3/asset`，在 DearPyGUI 窗口中可实时调节光源方位角、仰角、颜色、强度与相机方位角，并切换 `Beauty / Albedo / Roughness / Normal / Depth` 五种视图。通过无窗口模式分别渲染了前右上方 `[1, -1, 1.5]` 与后左上方 `[-1, 1, 1.5]` 两组光照，画面中蓝柱正面从受光面转为暗面、顶面边缘保持亮部，红球和黄绿球的明暗朝向随之翻转，说明导出的物理资产能正常响应新光源。

> **配图位置 2**：插入 `outputs/viewer/still_life_lightA.png` 与 `outputs/viewer/still_life_lightB.png` 对比图，以及 GUI 五视图截图。

## 6. 失败分析与排错记录

主实验中 Albedo 恢复得比较理想（MAE 约 `0.055`），但 Roughness MAE 停在 `0.20` 左右。为了弄清原因，我们写了逐物体诊断脚本 `scripts/analyze_material_run.py`，并做了单因素对照实验。

### 6.1 逐物体误差拆解（v1 基线）

在 `test_light` 上按真值 Albedo 区分三个物体，统计内部有效像素的材质与几何误差（`still_life_256_main`，1600 步，`smooth = 0.0`）：

| 物体 | 目标 Roughness | 预测均值 | Roughness MAE | 有效覆盖率 | 法线角误差 | 深度 MAE |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| 红色光滑球 | 0.18 | 0.4227 | 0.2427 | 91.71% | 10.04° | 0.0501 m |
| 蓝色圆柱 | 0.45 | 0.4151 | 0.0899 | 92.23% | 13.50° | 0.0336 m |
| 黄绿色哑光球 | 0.82 | 0.5419 | 0.2795 | 93.80% | 9.81° | 0.0397 m |

三项误差来源比较明确：

1. 固定几何本身存在 `9.8°–13.5°` 的法线角误差和 `3.4–5.0 cm` 的深度误差。第一阶段固定 6144 个点且没有开启增密，表面法线不够精细。对于 `r = 0.18` 的光滑红球，高光区域很窄，法线偏 10° 左右就会把高光打偏，优化器为了减小 L1 误差只能把粗糙度调大以摊平高光，最终红球和哑光球都偏向初始值附近。
2. 前向着色没有阴影可见性项（$V = 1$）。从 `c000_l006_debug.png` 的误差图可以看到，参考图里红球在蓝柱上投出了清晰阴影，而预测图无法遮挡直射光，阴影区残差既拉低了 PSNR，也会在反向传播时干扰材质拟合。
3. Blender Cycles 的 Principled BSDF 与参考库 `GGX_specular` + `albedo / pi` 并非严格等价，两者的能量分配和光源标定差异目前尚未通过独立控制实验完全剥离。

### 6.2 平滑项拉黑问题与单因素验证（v1 / v2 / v3）

在排查粗糙度收敛慢的过程中，我们曾尝试了一组综合改动（v2）：给 `raw_r` 单独设更高学习率（`lr_a = 0.025, lr_r = 0.08`）、把步数拉到 3200 步，并打开边缘感知平滑 `--smooth 0.03`。

首次运行即遇到一个接口报错：参考库的 `first_order_edge_aware_loss` 按 3 通道 RGB 计算边缘权重，而原先直接传入了 4 通道材质图导致无法广播，改为对 Albedo（3 通道）和 Roughness（1 通道）分别计算后求和解决。但跑完后粗糙度反而严重恶化：`test_light` Roughness MAE 升到 `0.3090`，虽然红球均值降到了 `0.1920`，蓝柱和哑光球却被一起压低到了 `0.1749` 和 `0.2499`，整张粗糙度图从边缘向内部明显发黑。

排查代码后定位到原因：`out['features'][3:4] * target['mask']` 把物体外面的背景粗糙度置为 `0.0`，而在线性空间里暗部轮廓与黑色背景之间的 RGB 差值很小，边缘权重 $\exp(-|\nabla I|)$ 接近 `1.0`，导致平滑项在轮廓处不断把前景粗糙度往 `0.0` 拉。为验证这一判断，我们在 v3 中仅把 `--smooth` 改回 `0.0`，其余设置与 v2 完全一致，三组对照结果如下：

| 版本 | 关键设置 | `test_light` PSNR ↑ | `test_light` Albedo MAE ↓ | `test_light` Roughness MAE ↓ | 现象说明 |
| :--- | :--- | :---: | :---: | :---: | :--- |
| **v1** | `smooth=0.0`, `lr_r=0.025`, 1600 步 | 27.5166 | **0.05199** | **0.19424** | 初始基线 |
| **v2** | `smooth=0.03`, `lr_r=0.08`, 3200 步 | 27.3862 | 0.05453 | 0.30902 | 掩码置零背景把前景拉向 `0.0` |
| **v3** | `smooth=0.0`, `lr_r=0.08`, 3200 步 | 27.4503 | 0.05499 | 0.20276 | 关闭平滑后误差立刻回落 `0.106` |

这组对照验证了边界拉黑的原因，同时也说明在当前 `10°–13.5°` 法线误差和无阴影假设下，单靠加大粗糙度学习率或拉长步数无法把 Roughness 误差继续压低。

> **配图位置 3**：插入 `c000_l006_debug.png`（对比 v1 与 v2，标注第 3 格的投射阴影误差和第 5 格粗糙度发黑区域）。

## 7. 团队分工与后续改进

### 7.1 分工情况

| 工作包 | 负责成员 | 主要内容与产出 |
| :--- | :--- | :--- |
| **WP1 数据与基线** | 宋剑君 | Blender 多物体导出脚本、正交数据划分、场景审计脚本与官方 NeRF 格式适配器 |
| **WP2 图形与反演** | 廖彦滨 | 数据与资产校验协议、Lambert/GGX 着色封装、P0 梯度验证、两阶段训练改造、消融与误差分析 |
| **WP3 训练与实验平台** | 袁嘉怡 | RTX 5060 Ti / CUDA 12.8 环境与扩展构建、checkpoint 续训兼容检查、批量评测与消融审计脚本 |
| **WP4 展示与成果整理** | 李萍 | DearPyGUI 交互查看器、无窗口重打光出图、演示录屏与报告排版整理 |

### 7.2 后续可改进方向

1. 接入已经编通的 BVH 扩展，在 `shade()` 中补上光线遮挡可见性 $V$，处理多物体之间的投射阴影。
2. 改进阶段一几何质量，比如开启自适应增密/裁剪或换成 2D Gaussian Splatting [3] 表面圆盘表示，先把法线角误差压下来，再测试受约束的法线微调（P3）。
3. 修正边缘感知平滑的掩码逻辑，只在相邻两像素都满足 `mask > 0.5` 的内部像素对上计算平滑项；另外用已知真值几何补做一次 Blender Principled BSDF 与训练着色器的辐射亮度标定。

## 参考文献

1. Kerbl, B., Kopanas, G., Leimkühler, T., & Drettakis, G. (2023). *3D Gaussian Splatting for Real-Time Radiance Field Rendering*. ACM Transactions on Graphics (SIGGRAPH 2023).
2. Gao, J., Gu, C., Lin, Y., Zhu, H., Cao, X., Zhang, L., & Yao, Y. (2024). *Relightable 3D Gaussians: Realistic Point Cloud Relighting with BRDF Decomposition and Ray Tracing*. ECCV 2024.
3. Huang, B., Yu, Z., Chen, A., Geiger, A., & Gao, S. (2024). *2D Gaussian Splatting for Geometrically Accurate Radiance Fields*. SIGGRAPH 2024.
4. Karis, B. (2013). *Real Shading in Unreal Engine 4*. SIGGRAPH 2013 Course: Physically Based Shading in Theory and Practice.