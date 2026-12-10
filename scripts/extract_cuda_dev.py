"""Extract NVIDIA Conda development headers/libs into project CUDA root."""
from pathlib import Path, PurePosixPath
import io
import shutil
import tarfile
import zipfile
import zstandard
import sys

archive, destination = map(Path, sys.argv[1:])
with zipfile.ZipFile(archive) as package:
    payload = next(n for n in package.namelist() if n.startswith('pkg-') and n.endswith('.tar.zst'))
    with zstandard.ZstdDecompressor().stream_reader(io.BytesIO(package.read(payload))) as stream:
        with tarfile.open(fileobj=stream, mode='r|') as tar:
            for member in tar:
                parts = PurePosixPath(member.name).parts
                if '..' in parts or not member.isfile():
                    continue
                if parts[:2] == ('Library', 'include'):
                    target = destination.joinpath('include', *parts[2:])
                elif parts[:2] == ('Library', 'lib'):
                    target = destination.joinpath('lib', 'x64', *parts[2:])
                else:
                    continue
                target.parent.mkdir(parents=True, exist_ok=True)
                with tar.extractfile(member) as src, target.open('wb') as dst:
                    shutil.copyfileobj(src, dst)
print(f'Extracted development files from {archive.name}')
