"""从流水线产物提供只读的本地实验页面。"""

import argparse
from collections import Counter
import hashlib
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
import re
from statistics import fmean
from urllib.parse import parse_qs, urlsplit

PROJECT_ROOT = Path(__file__).resolve().parents[1]
WEB_ROOT = PROJECT_ROOT / 'web'
ARCHIVE = Path('records/final/2026-12-06')

SCENES = {
    'still_life_256_v1': {
        'label': '三物体场景',
        'manifests': ('data/still_life_256_v1/manifest.json',),
        'runs': {
            'still_life_256_main_v3': '多光照 · 学习粗糙度',
            'still_life_256_single_light': '单光照 · 学习粗糙度',
            'still_life_256_fix_r05': '多光照 · 固定粗糙度',
        },
        'archive': ARCHIVE,
    },
    'sphere_smoke_v1': {
        'label': '球体样例',
        'manifests': (
            'data/sphere_smoke_v1/manifest.json',
            'fixtures/sphere_smoke_v1/dataset/manifest.json',
        ),
        'runs': {
            'pipeline_smoke': '多光照 · 学习粗糙度',
            'ablation_single_light': '单光照 · 学习粗糙度',
            'ablation_fix_r05': '多光照 · 固定粗糙度',
        },
        'archive': None,
    },
}

STATIC = {
    '/': ('index.html', 'text/html; charset=utf-8'),
    '/dashboard.css': ('dashboard.css', 'text/css; charset=utf-8'),
    '/dashboard.js': ('dashboard.js', 'text/javascript; charset=utf-8'),
}
PREVIEW_KINDS = ('prediction', 'reference', 'debug')
FRAME_ID = re.compile(r'[a-zA-Z0-9_-]+')


def read_json(path):
    try:
        with path.open(encoding='utf-8') as stream:
            document = json.load(stream)
            updated = path.stat().st_mtime_ns // 1_000_000
        return document, updated
    except (OSError, ValueError):
        return None, None


def read_manifest(root, scene):
    for relative in scene['manifests']:
        path = root / relative
        manifest, _ = read_json(path)
        if manifest is not None:
            return manifest, relative
    return None, None


def run_sources(root, scene, run):
    yield root / 'outputs' / run, 'local'
    if scene['archive'] is not None:
        yield root / scene['archive'] / run, 'archive'


def preview_images(evaluation):
    # 枚举已经写完的预览图。正式归档通常只保留少量调试拼图。
    images = {}
    for path in sorted(evaluation.glob('*.png')):
        frame, _, kind = path.stem.rpartition('_')
        if FRAME_ID.fullmatch(frame) and kind in PREVIEW_KINDS:
            try:
                stamp = path.stat().st_mtime_ns // 1_000_000
            except OSError:
                continue
            images.setdefault(frame, {})[kind] = stamp
    return images


def read_run(root, scene, run, label, dataset_sha):
    history, history_time = None, None
    summary, per_frame, images = {}, {}, {}
    evaluation_source, evaluation_time, metrics_path = None, None, None

    for folder, source in run_sources(root, scene, run):
        if history is None:
            record, stamp = read_json(folder / 'materials/run.json')
            if record and record.get('dataset_sha256') == dataset_sha:
                history, history_time = record, stamp
        if evaluation_source is not None:
            continue
        path = folder / 'evaluation/metrics.json'
        metrics, stamp = read_json(path)
        if not metrics or metrics.get('dataset_sha256') != dataset_sha:
            continue
        evaluation_source, evaluation_time = source, stamp
        metrics_path = path.relative_to(root).as_posix()
        per_frame = metrics['per_frame']
        for split, stats in metrics['summary'].items():
            coverage = [item['material_coverage'] for item in per_frame.get(split, [])]
            summary[split] = {
                **stats,
                'material_coverage': stats.get('material_coverage', fmean(coverage) if coverage else None),
            }
        images = preview_images(path.parent)

    if history is None and evaluation_source is None:
        return None
    return {
        'id': run,
        'label': label,
        'source': evaluation_source,
        'metrics_path': metrics_path,
        'updated_at': max(stamp for stamp in (evaluation_time, history_time) if stamp is not None),
        'steps': history['args']['steps'] if history else None,
        'history': history['history'] if history else [],
        'summary': summary,
        'per_frame': per_frame,
        'previews': images,
    }


def dashboard(root, scene_id):
    scene = SCENES[scene_id]
    manifest, relative = read_manifest(root, scene)
    if manifest is None:
        return None
    dataset_sha = hashlib.sha256((root / relative).read_bytes()).hexdigest()
    camera = next(iter(manifest['cameras'].values()))
    return {
        'scenes': [
            {'id': key, 'label': value['label']}
            for key, value in SCENES.items()
            if any((root / path).is_file() for path in value['manifests'])
        ],
        'dataset': {
            'id': scene_id,
            'label': scene['label'],
            'manifest': relative,
            'width': camera['width'],
            'height': camera['height'],
            'frames': len(manifest['frames']),
            'cameras': len(manifest['cameras']),
            'lights': len(manifest['lights']),
            'splits': dict(Counter(frame['split'] for frame in manifest['frames'])),
        },
        'runs': [
            result
            for run, label in scene['runs'].items()
            if (result := read_run(root, scene, run, label, dataset_sha)) is not None
        ],
    }


class DashboardHandler(BaseHTTPRequestHandler):
    def send_bytes(self, body, content_type, status=HTTPStatus.OK, conditional=False):
        etag = f'"{hashlib.sha256(body).hexdigest()}"' if conditional else None
        if etag and self.headers.get('If-None-Match') == etag:
            self.send_response(HTTPStatus.NOT_MODIFIED)
            self.send_header('ETag', etag)
            self.end_headers()
            return
        self.send_response(status)
        self.send_header('Content-Type', content_type)
        self.send_header('Content-Length', str(len(body)))
        self.send_header('Cache-Control', 'no-cache')
        if etag:
            self.send_header('ETag', etag)
        self.end_headers()
        self.wfile.write(body)

    def send_json(self, payload, status=HTTPStatus.OK):
        body = json.dumps(payload, ensure_ascii=False, allow_nan=False).encode('utf-8')
        self.send_bytes(body, 'application/json; charset=utf-8', status, conditional=status == HTTPStatus.OK)

    def do_GET(self):
        request = urlsplit(self.path)
        params = parse_qs(request.query)
        root = self.server.project_root
        if request.path in STATIC:
            name, mime = STATIC[request.path]
            self.send_bytes((WEB_ROOT / name).read_bytes(), mime)
        elif request.path == '/api/dashboard':
            requested = params.get('scene')
            scene_id = requested[0] if requested else next(
                (key for key, scene in SCENES.items()
                 if any((root / path).is_file() for path in scene['manifests'])),
                None,
            )
            payload = dashboard(root, scene_id) if scene_id in SCENES else None
            if payload is None:
                self.send_json({'error': 'Scene manifest not found'}, HTTPStatus.NOT_FOUND)
            else:
                self.send_json(payload)
        elif request.path == '/api/preview':
            self.send_preview(root, params.get('scene', [''])[0], params)
        else:
            self.send_json({'error': 'Route not found'}, HTTPStatus.NOT_FOUND)

    def send_preview(self, root, scene_id, params):
        scene = SCENES.get(scene_id)
        run = params.get('run', [''])[0]
        frame = params.get('frame', [''])[0]
        kind = params.get('kind', [''])[0]
        requested_source = params.get('source', [''])[0]
        if (
            scene is not None and run in scene['runs']
            and FRAME_ID.fullmatch(frame) and kind in PREVIEW_KINDS
        ):
            for folder, source in run_sources(root, scene, run):
                if source != requested_source:
                    continue
                try:
                    body = (folder / 'evaluation' / f'{frame}_{kind}.png').read_bytes()
                except OSError:
                    break
                self.send_bytes(body, 'image/png', conditional=True)
                return
        self.send_json({'error': 'Preview not found'}, HTTPStatus.NOT_FOUND)

    def log_message(self, format, *args):
        # 周期轮询不刷屏，错误请求仍由默认日志记录。
        if len(args) < 2 or str(args[1]) not in ('200', '304'):
            super().log_message(format, *args)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--port', type=int, default=8765)
    parser.add_argument('--root', type=Path, default=PROJECT_ROOT, help='数据和实验产物所在的项目目录')
    args = parser.parse_args()

    with ThreadingHTTPServer(('127.0.0.1', args.port), DashboardHandler) as server:
        server.project_root = args.root.resolve()
        print(f'T3DGauss dashboard: http://127.0.0.1:{server.server_port}/', flush=True)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass


if __name__ == '__main__':
    main()
