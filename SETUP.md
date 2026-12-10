# Windows GPU 环境复原

需要 PowerShell 7、Git for Windows、支持 CUDA 12.8 的 NVIDIA 驱动，以及 Visual Studio 2022 C++ Build Tools（MSVC v143 和 Windows SDK）。重新生成数据时需要 Blender，记录使用 Blender 4.5.3 LTS。使用仓库附带的 NPZ 数据时可以直接训练。

## 固定第三方源码

在仓库根目录执行。

```powershell
git clone --recursive https://github.com/NJU-3DV/Relightable3DGaussian.git external/Relightable3DGaussian
git -C external/Relightable3DGaussian checkout a102f14c7e34b7bd5e421990e6f1593d39ebab83
git -C external/Relightable3DGaussian submodule update --init --recursive
git clone --branch v0.3.3 --depth 1 https://github.com/NVlabs/nvdiffrast.git external/nvdiffrast
git -C external/nvdiffrast rev-parse HEAD
```

nvdiffrast 的预期提交为 `729261dc64c4241ea36efda84fbf532cc8b425b8`。在首次构建前，对参考源码应用随仓库提供的补丁。

```powershell
$patchFile = (Resolve-Path patches/r3dg-cuda128.patch).Path
git -C external/Relightable3DGaussian apply --check $patchFile
git -C external/Relightable3DGaussian apply $patchFile
```

## 安装 Python 与编译依赖

```powershell
New-Item -ItemType Directory -Force .tools | Out-Null
Invoke-WebRequest https://github.com/astral-sh/uv/releases/download/0.9.5/uv-x86_64-pc-windows-msvc.zip -OutFile .tools/uv.zip
Expand-Archive .tools/uv.zip -DestinationPath .tools/uv -Force

$env:UV_PYTHON_INSTALL_DIR = Join-Path $PWD '.tools/python'
$env:UV_CACHE_DIR = Join-Path $PWD '.tools/uv-cache'
.tools/uv/uv.exe python install 3.11.14 --no-bin
.tools/uv/uv.exe venv --python 3.11.14 .venv
.tools/uv/uv.exe pip install --python .venv/Scripts/python.exe torch==2.7.1 torchvision==0.22.1 --index-url https://download.pytorch.org/whl/cu128
.tools/uv/uv.exe pip install --python .venv/Scripts/python.exe -r requirements-windows-repro.txt --index-url https://pypi.org/simple

.\scripts\setup_cuda.ps1
$env:TORCH_CUDA_ARCH_LIST = & .venv/Scripts/python.exe -c "import torch; print('.'.join(map(str, torch.cuda.get_device_capability())))"
.\scripts\build_extensions.ps1
```

如需手动指定 MSVC 入口，可给 `build_extensions.ps1` 传入 `-VcVars64`。更换 GPU 后按新架构重新编译扩展。

## 验证 GPU 入口

```powershell
. .\scripts\activate.ps1
python -m unittest discover -s tests -v
python scripts/pipeline.py validate --dataset data/still_life_256_v1
```

如需从 Blender 重新生成 256×256 数据，给 `scripts/run_pipeline.ps1` 传入 `-Config configs/still_life_256_v1.json`、新的 `-Dataset` 和 `-Run` 路径，以及本机的 `-Blender` 路径。原有标准数据、归档核对和消融命令见 [README](README.md)。
