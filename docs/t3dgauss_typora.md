# 受控光照下的高斯材质反演与交互式重光照

**T3DGauss · 基于可微 PBR 与两阶段 3DGS**

廖彦滨（组长，WP2） · 宋剑君（WP1） · 袁嘉怡（WP3） · 李萍（WP4）

2026-12-08

<img src="../records/final/2026-12-06/still_life_lightA.png" alt="右前方向光" width="210"> <img src="../records/final/2026-12-06/still_life_lightB.png" alt="左后方向光" width="210">

同一份三物体资产在右前光和左后光下的渲染结果。

<div style="page-break-after:always"></div>

# 从视角相关颜色到可重光照材质

普通 3DGS 用球谐函数（SH）拟合训练光照下随视角变化的颜色。本项目显式存储 Albedo、Roughness 和 Normal，换灯时用 Lambert 漫反射与 GGX 镜面反射重新着色。

**实验范围**　静态、不透明介电材质，已知相机与方向光，在线性空间训练，固定正入射反射率 $F_0=0.04$。

1. 冻结几何与法线后，线性 RGB 能将逐高斯材质恢复到什么程度？
2. 多光照监督能否改善未见光照下的渲染和 Albedo 恢复？
3. 学习 Roughness 相比固定 0.5 有什么收益？

<div style="page-break-after:always"></div>

# 系统流程与工程接口

**Blender 多层 EXR → 线性 NPZ 与相机校验 → 几何重建 → 材质反演 → 物理资产 → 留出评测与交互查看**

| 工作 | 实现 |
|---|---|
| 小组开发 | 数据导出与审计、v1.0.0 数据和物理资产契约、两阶段训练、消融脚本、DearPyGUI 查看器、CUDA 12.8 适配 |
| 底层复用 | Relightable3DGaussian 的光栅化、GGX、SSIM、平滑项、KNN/BVH，以及 nvdiffrast |

数据使用线性浮点 NPZ 与 manifest。物理资产通过 `asset.json`、`gaussians.npz` 和物理 PBR PLY 交付，审计使用 SHA-256 指纹核对输入。

<div style="page-break-after:always"></div>

# 三物体场景与数据校验

**256 × 256 · 16 机位 × 8 方向光 · 128 帧**

| 物体 | 真值 Albedo | 真值 Roughness |
|---|---|---:|
| 光滑红球 | `[0.65, 0.14, 0.10]` | 0.18 |
| 中等蓝柱 | `[0.14, 0.36, 0.62]` | 0.45 |
| 哑光黄绿球 | `[0.52, 0.48, 0.16]` | 0.82 |

机位和方向光各自划分训练、验证与测试。8 帧验证与测试交叉组合标为 `unused`，其余 120 帧用于训练及各划分评测。

<img src="../records/datasets/2026-12-06/camera_contact_sheet.png" alt="16 个机位预览" width="390">

全量中位重投影误差为 **0.0337 px**，校验阈值为 0.75 px。

<div style="page-break-after:always"></div>

# 可微 PBR 与两阶段反演

$$
L_o=\left(\frac{\boldsymbol{\rho}}{\pi}+f_{\mathrm{GGX}}\right)
\odot L_i\max(\mathbf n\cdot\mathbf l,0)
$$

- **先训几何**。从 6144 个随机点初始化，使用单光照训练 2000 步，联合 RGB、掩码与深度伪法线监督。
- **再训材质**。冻结几何和法线，用 48 帧多光照前景线性 RGB 的 L1 损失优化 Albedo 与 Roughness。
- **约束参数范围**。用 Sigmoid 将 Albedo 映射到 0–1、Roughness 映射到 0.05–1。GGX 使用 $\alpha=r^2$。

<img src="../records/materials/2026-11-25/comparison.png" alt="解析半球材质反演对比" width="400">

解析半球的留出光照 L1 为 **0.000382**，通过 float64 有限差分梯度检查。

<div style="page-break-after:always"></div>

# RTX 5060 Ti 适配与实测耗时

Windows / VS2022 · RTX 5060 Ti 16 GB · PyTorch 2.7.1+cu128 · CUDA 12.8.1

BVH 扩展的两个设备端 lambda 补充显式返回类型，补丁保存于 `patches/r3dg-cuda128.patch`。KNN、BVH、可微光栅化与 nvdiffrast 算子通过验收。

| 256 × 256 主场景 | 墙钟耗时 |
|---|---:|
| 几何重建 · 2000 步 | 52.79 s |
| 材质反演 · 1600 / 3200 步 | 30.29 / 43.58 s |
| 120 帧评测与出图 | 23.46–41.65 s |

<div style="page-break-after:always"></div>

# 多光照改善留出光照表现

三组共用 6144 高斯几何、数据与实现，均训练 3200 步，`smooth=0`。各组保留 GGX。

| 划分 · 配置 | PSNR ↑ | RGB MAE ↓ | Albedo MAE ↓ | Roughness MAE ↓ |
|---|---:|---:|---:|---:|
| 光照 · 多光照 / 学习 | 27.45 | 0.00857 | 0.0550 | 0.2028 |
| 光照 · 单光照 / 学习 | 25.21 | 0.02080 | 0.1277 | 0.2083 |
| 光照 · 多光照 / 固定 0.5 | 27.58 | 0.00866 | 0.0540 | 0.2257 |
| 联合 · 多光照 / 学习 | 27.23 | 0.00807 | 0.0547 | 0.2108 |
| 联合 · 单光照 / 学习 | 25.37 | 0.02135 | 0.1219 | 0.2054 |
| 联合 · 多光照 / 固定 0.5 | 27.25 | 0.00835 | 0.0537 | 0.2207 |

材质有效覆盖率为 93.3%–93.4%。留出光照下，多光照较单光照提升 **2.24 dB**。在多光照下学习 Roughness 将其 MAE 从 **0.2257 降至 0.2028**，PSNR 略降。

<div style="page-break-after:always"></div>

# 固定资产的交互式换光

<img src="../records/final/2026-12-06/still_life_lightA.png" alt="右前光下的三物体" width="210"> <img src="../records/final/2026-12-06/still_life_lightB.png" alt="左后光下的三物体" width="210">

**右前光 `[1, -1, 1.5]`　／　左后光 `[-1, 1, 1.5]`**

- 调节方向光方位角、仰角、颜色和强度，支持相机环绕。
- 切换 Beauty、Albedo、Roughness、Normal 与 Depth 五种视图。
- 换灯时复用同一物理资产重算着色，支持无窗口导出 PNG、线性 NPZ 和元数据。

<div style="page-break-after:always"></div>

# 粗糙度误差与失败定位

- **法线偏差**。三物体平均法线角误差约 10°–13.5°，会使光滑红球的窄高光偏离目标位置。
- **投射阴影**。参考图含物体间遮挡，当前前向直接光使用无遮挡假设，阴影残差会进入材质优化。
- **平滑项跨边界**。背景置零后参与平滑会拉低前景粗糙度。关闭该项后，留出光照的 Roughness MAE 从 **0.3090 降至 0.2028**。

<img src="../records/training/2026-12-06/main/evaluation/c000_l006_debug.png" alt="主模型诊断图" width="455">
<img src="../records/training/2026-12-06/v2/evaluation/c000_l006_debug.png" alt="v2 平滑项诊断图" width="455">

同一留出帧的诊断结果，上为主模型，下为开启平滑的 v2。

<div style="page-break-after:always"></div>

# 团队分工与下一步

| 成员 | 分工 |
|---|---|
| 宋剑君 · WP1 | Blender 导出、数据划分、场景审计与官方数据适配 |
| 廖彦滨 · WP2 | 物理接口、可微 PBR、梯度验证、两阶段反演与诊断 |
| 袁嘉怡 · WP3 | CUDA 12.8 适配、训练续跑校验与消融审计 |
| 李萍 · WP4 | 交互查看器、重光照展示与报告整合 |

**后续实验**　接入 BVH 评估方向光遮挡，改进几何和法线精度，在有效前景像素对上计算平滑，并校准 Blender 与训练着色器的辐射响应。

实验记录见[最终消融与交互展示报告](10_最终消融与交互展示报告.md)。
