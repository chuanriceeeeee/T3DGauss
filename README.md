# T3DGauss

T3DGauss 是一个 3D Gaussian Splatting 课程项目。给定多视角、多光照的合成图像，先重建高斯几何，再固定几何拟合每个高斯的 Albedo 和 Roughness。导出的资产可以在 Python 查看器里换光照，也可以单独查看材质、法线和深度。光栅化后端基于 [Relightable3DGaussian](https://github.com/NJU-3DV/Relightable3DGaussian)。

仓库附带两套数据。64×64 球体用于检查流水线，256×256 三物体场景用于消融实验，共 128 帧。三物体的预训练资产和实验记录位于 [归档目录](records/final/2026-12-06/)。

## 先检查数据

克隆后进入仓库根目录。下面的检查只需要 Python 3.11，可以在没有 GPU 的机器上运行。

```powershell
git clone https://github.com/chuanriceeeeee/T3DGauss.git
cd T3DGauss
python -m pip install numpy==1.26.4 plyfile==1.1
python -m unittest discover -s tests -v
python -c "from t3dgs.data import Dataset; print(Dataset('data/still_life_256_v1').validate())"
```

正常情况下会通过 7 项测试，三物体数据校验会报告 128 帧。

## 打开预训练模型

先按 [SETUP.md](SETUP.md) 配置 Windows 上的 PyTorch 和 CUDA 扩展，然后运行：

```powershell
. .\scripts\activate.ps1
python scripts/view_asset.py --asset records/final/2026-12-06/still_life_256_main_v3/asset --dataset data/still_life_256_v1 --gui
```

打开后可以改变光照方向和强度，或切换到 Albedo、Roughness、Normal 和 Depth 视图。

## 训练与评测

第一次跑训练建议从球体开始。这个命令会跑完几何训练、材质训练和评测，最后把渲染结果写到 `outputs/reproduce_fixture/viewer/default.png`。

```powershell
.\scripts\run_pipeline.ps1 -Dataset fixtures/sphere_smoke_v1/dataset -Run outputs/reproduce_fixture
```

用仓库里的标准 NPZ 数据可以直接复跑三物体实验。下面第一条命令从归档预测中抽查每组两帧，并在 `outputs/ablation_audit/` 生成指标表。第二条命令复用同一份 6144 高斯几何，让每组材质各训练 3200 步，结果写到 `outputs/reproduce_256/`。

```powershell
python scripts/audit_ablation_runs.py --archive
.\scripts\reproduce_ablation.ps1
```

如果也想从随机初始化重训几何，使用 `-RebuildGeometry`。重新运行时可以用 `-RunRoot` 指定新的输出目录。重新从 Blender 生成输入数据的步骤见 [SETUP.md](SETUP.md)，生成后可按 [数据与资产协议](contracts/) 检查文件。

## 换光结果

下表来自正式归档的 `test_light`，含 24 帧。三组共享几何，所以材质覆盖率相同。

| 材质训练 | PSNR ↑ (dB) | RGB MAE ↓ | Albedo MAE ↓ | Roughness MAE ↓ | 材质覆盖率 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 多光照，学习 Roughness | 27.45 | 0.00857 | 0.05499 | 0.20276 | 93.32% |
| 单光照，学习 Roughness | 25.21 | 0.02080 | 0.12768 | 0.20833 | 93.32% |
| 多光照，固定 Roughness 为 0.5 | 27.58 | 0.00866 | 0.05405 | 0.22566 | 93.32% |

在这个场景里，多光照组的换光图像误差和 Albedo 误差低于单光照组。固定 Roughness 组的 PSNR 略高，但粗糙度误差也更大。当前着色器只计算直接方向光，表中结果限于这个合成场景。

## 复现自适应 KNN 粗糙度实验

先按上面的默认命令运行 `reproduce_ablation.ps1`，生成带有几何和材质的基线目录。下面的命令固定基线材质，微调法线 400 步，再重新拟合材质。两组使用同一份微调后的几何。

```powershell
$dataset = 'data/still_life_256_v1'
$base = 'outputs/reproduce_256/still_life_256_main_v3'
$fixed = 'outputs/knn_fixed_005'
$adaptive = 'outputs/knn_adaptive_005'
python scripts/refine_normals.py --dataset $dataset --base $base --run $fixed --steps 400
New-Item -ItemType Directory -Path $adaptive
Copy-Item "$fixed/geometry" "$adaptive/geometry" -Recurse
python scripts/pipeline.py materials --dataset $dataset --run $fixed --steps 3200 --knn-smooth 0.05
python scripts/pipeline.py materials --dataset $dataset --run $adaptive --steps 3200 --knn-smooth 0.05 --adaptive-knn
foreach ($run in @($fixed, $adaptive)) {
    python scripts/pipeline.py evaluate --dataset $dataset --run $run
    python scripts/analyze_material_run.py --dataset $dataset --run $run --output "$run/material_diagnostics.json"
}
```

每组的整体指标在 `evaluation/metrics.json`，分物体误差在 `material_diagnostics.json`。要比较其他权重，请换用新目录。续训时保持原来的平滑参数。

## 本地实验看板

在项目根目录运行 `python scripts/serve_dashboard.py`，浏览器打开 [本地看板](http://127.0.0.1:8765/)，可查看归档基线的换光结果和材质图。新 KNN 实验的指标请直接查看上述输出文件。
