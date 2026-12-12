"""从 NVIDIA Conda 安装包中提取 CUDA 开发头文件与库文件到指定目录。"""

from pathlib import Path, PurePosixPath, PureWindowsPath
import shutil
import sys
import tarfile
import tempfile
import zipfile

import zstandard

CUDA_SUBDIRS = {
    ('Library', 'include'): ('include',),
    ('Library', 'lib'): ('lib', 'x64'),
}


def extract_cuda_package(archive_path, destination_dir):
    """解压 zip 内的 tar.zst 载荷，并将 include/lib 映射到本地 CUDA 目录。"""
    destination_dir = destination_dir.resolve()
    extracted = 0
    with zipfile.ZipFile(archive_path) as package:
        payloads = [
            name for name in package.namelist()
            if name.startswith('pkg-') and name.endswith('.tar.zst')
        ]
        if len(payloads) != 1:
            raise ValueError(f'{archive_path.name}: 应恰好包含一个 pkg-*.tar.zst')

        decompressor = zstandard.ZstdDecompressor()
        with package.open(payloads[0]) as payload, decompressor.stream_reader(payload) as raw_stream:
            with tarfile.open(fileobj=raw_stream, mode='r|') as tar:
                for member in tar:
                    parts = PurePosixPath(member.name).parts
                    subdir = CUDA_SUBDIRS.get(parts[:2])
                    relative_parts = parts[2:]
                    if not member.isfile() or subdir is None or not relative_parts:
                        continue
                    if any(
                        part == '..' or '\\' in part or ':' in part
                        or part.endswith(('.', ' ')) or PureWindowsPath(part).is_reserved()
                        for part in relative_parts
                    ):
                        continue

                    target = destination_dir.joinpath(*subdir, *relative_parts)
                    if not target.resolve().is_relative_to(destination_dir):
                        raise ValueError(f'CUDA 文件路径超出目标目录: {member.name}')
                    target.parent.mkdir(parents=True, exist_ok=True)
                    # 解压完整后再替换，避免把旧头文件或库截断。
                    with tempfile.TemporaryDirectory(prefix='cuda_extract_', dir=target.parent) as directory:
                        staged = Path(directory) / target.name
                        with tar.extractfile(member) as src, staged.open('wb') as dst:
                            shutil.copyfileobj(src, dst)
                        staged.replace(target)
                    extracted += 1

    if not extracted:
        raise ValueError(f'{archive_path.name}: 未找到可提取的 CUDA 开发文件')


def main():
    if len(sys.argv) != 3:
        raise SystemExit('用法: python scripts/extract_cuda_dev.py <archive.conda> <cuda_root>')

    archive_path = Path(sys.argv[1])
    destination_dir = Path(sys.argv[2])
    extract_cuda_package(archive_path, destination_dir)
    print(f'Extracted development files from {archive_path.name}')


if __name__ == '__main__':
    main()
