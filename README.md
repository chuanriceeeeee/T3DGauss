# T3DGauss

受控光照下的高斯重建、材质反演与 Python 查看器。仓库提供 64×64 球体回归样例、128 帧 256×256 三物体数据、冻结几何和三组正式消融的归档。

## 快速检查

在项目根目录，用独立的 Python 3.11 环境安装 CPU 检查所需依赖。这两项检查无需 CUDA 或 Blender。

```powershell
python -m pip install numpy==1.26.4 plyfile==1.1
python -m unittest discover -s tests -v
python -c "from t3dgs.data import Dataset; print(Dataset('data/still_life_256_v1').validate())"
```

## GPU 环境与演示

在 Windows x64 上按 [环境复原说明](logs.md) 安装工具链、固定版本的 PyTorch 和第三方 CUDA 扩展。第三方源码和虚拟环境按说明在本机安装。非 RTX 5060 Ti 的机器在构建前将 `TORCH_CUDA_ARCH_LIST` 设为自己 GPU 的 Compute Capability。

```powershell
. .\scripts\activate.ps1
python scripts/check_shade_gradients.py
python scripts/view_asset.py --asset records/final/2026-12-06/still_life_256_main_v3/asset --dataset data/still_life_256_v1 --gui
.\scripts\run_pipeline.ps1 -Dataset fixtures/sphere_smoke_v1/dataset -Run outputs/reproduce_fixture
```

交互查看器支持光照方向和强度，以及 Beauty、Albedo、Roughness、Normal 和 Depth 五种视图。球体流水线可以直接使用随仓库提供的 fixture。三物体训练和评测直接使用标准 NPZ 数据。若要重新渲染原始 EXR，请使用 `configs/still_life_256_v1.json`，并通过 `run_pipeline.ps1` 指定新的 `-Dataset` 路径和本机 Blender 路径。

## 复验 256×256 消融

```powershell
. .\scripts\activate.ps1
python scripts/audit_ablation_runs.py --archive
.\scripts\reproduce_ablation.ps1
```

第一条 Python 命令复核归档中的三组实验，重算每组两帧的 RGB 指标，并将表格写入 `outputs/ablation_audit`。训练脚本复用同一份 6144 高斯几何，以相同步数和损失重跑三组材质实验，输出到 `outputs/reproduce_256`。用 `-RebuildGeometry` 可从随机初始化重训 2000 步几何。用 `-RunRoot` 可指定新的输出目录。

[接口规范 v1](docs/06_流水线与接口规范_v1.md) · [消融表](records/final/2026-12-06/ablation-table.md) · [失败分析](docs/09_三物体主模型训练与失败分析.md) · [最终报告](docs/10_最终消融与交互展示报告.md)

报告中的图像与材质指标来自一个合成场景。当前着色器使用直接方向光，材质误差与覆盖率需和 RGB 指标一起看。
