import argparse
from collections import Counter
import hashlib
import json
import math
import os
from pathlib import Path
import shutil
import struct
import sys
import zipfile


NAMES = ['person', 'car', 'train', 'rider', 'truck', 'motorcycle', 'bicycle', 'bus']
PACKAGES = {
    'source': ('confmix_cityscapes_train_labels.zip',
               '1bwnNJraKO7ui1Kvl1kPVKdW6xafy1-sr',
               'd259b0f503568fe5b09c5a2eca45b933ffef08dafa29eefdb3d75a6ddfdd82ea'),
    'val': ('confmix_foggy_val_labels.zip',
            '1TzhNtONK1xAVB_B7MG1Al72XIxJ89eTz',
            '39ead3d0cba5af04d7b80d643f494a41cca62b3fc1b84bcb6e744868e9dba738'),
}
EXPECTED = {'source': 2975, 'target': 2975, 'val': 500}
FOGGY_SUFFIX = '_leftImg8bit_foggy_beta_0.02'


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


def sha256(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


def load_labels(archives, kind):
    name, file_id, expected_hash = PACKAGES[kind]
    path = archives / name
    if not path.exists():
        try:
            import gdown
        except ImportError:
            raise RuntimeError('Install the downloader: python -m pip install gdown')
        archives.mkdir(parents=True, exist_ok=True)
        temp = path.with_suffix('.zip.download')
        print('Downloading official labels: ' + name, flush=True)
        url = 'https://drive.google.com/file/d/' + file_id + '/view'
        try:
            result = gdown.download(id=file_id, output=str(temp), quiet=False,
                                    use_cookies=False)
        except Exception as exc:
            raise RuntimeError('Download failed. Open ' + url + ' in your browser, '
                               'save the ZIP as ' + str(path) + ', then rerun.\n' + str(exc))
        require(result and temp.is_file(), 'Download incomplete: ' + url)
        require(sha256(temp) == expected_hash,
                'Label archive differs from the inspected official version: ' + str(temp))
        os.replace(str(temp), str(path))
    require(sha256(path) == expected_hash,
            'Label archive is incomplete or changed: ' + str(path))
    labels = {}
    with zipfile.ZipFile(str(path)) as z:
        for entry in z.infolist():
            if entry.is_dir() or not entry.filename.endswith('.txt'):
                continue
            key = Path(entry.filename).stem
            require(key not in labels, 'Duplicate label name: ' + key)
            text = z.read(entry).decode('utf-8-sig')
            labels[key] = '\n'.join(text.splitlines()) + ('\n' if text.strip() else '')
    print('{}: {} label files verified'.format(name, len(labels)))
    return labels


def validate_label(text, name):
    counts = Counter()
    for line in text.splitlines():
        if not line.strip():
            continue
        values = [float(x) for x in line.split()]
        require(len(values) == 5 and all(math.isfinite(x) for x in values),
                'Invalid YOLO row in ' + name)
        cls, x, y, w, h = values
        require(cls.is_integer() and 0 <= cls < len(NAMES), 'Invalid class in ' + name)
        require(all(0 <= v <= 1 for v in (x, y, w, h)) and w > 0 and h > 0,
                'Invalid normalized box in ' + name)
        counts[int(cls)] += 1
    return counts


def image_key(path):
    stem = path.stem
    suffix = FOGGY_SUFFIX if stem.endswith(FOGGY_SUFFIX) else '_leftImg8bit'
    require(stem.endswith(suffix), 'Unexpected image name: ' + path.name)
    return stem[:-len(suffix)]


def confirm_background(raw, image, split):
    """Never silently treat a missing supervised label as a background image."""
    annotation = raw / 'gtFine' / split / image.parent.name / (image_key(image) + '_gtFine_polygons.json')
    require(annotation.is_file(), 'Need gtFine to check an omitted label: ' + str(annotation))
    data = json.loads(annotation.read_text(encoding='utf-8'))
    require('objects' in data and 'imgWidth' in data and 'imgHeight' in data,
            'Invalid gtFine JSON: ' + str(annotation))
    found = []
    for obj in data['objects']:
        if obj.get('deleted', False) or obj.get('label') not in NAMES:
            continue
        points = obj.get('polygon', [])
        if len(points) < 3:
            continue
        xs, ys = zip(*points)
        width = min(max(xs), data['imgWidth'] - 1) - max(min(xs), 0)
        height = min(max(ys), data['imgHeight'] - 1) - max(min(ys), 0)
        if width > 0 and height > 0:
            found.append(obj['label'])
    require(not found, 'Official YOLO label missing but gtFine has objects: {} {}. '
            'Stopped; no empty label was substituted.'.format(image.name, sorted(set(found))))


def png_dimensions(path):
    with path.open('rb') as f:
        header = f.read(24)
    require(len(header) == 24 and header[:8] == b'\x89PNG\r\n\x1a\n'
            and header[12:16] == b'IHDR', 'Invalid PNG header: ' + str(path))
    return struct.unpack('>II', header[16:24])


def plan_dataset(raw, out, label_sets, expected=None):
    expected = EXPECTED if expected is None else expected
    groups = {
        'source': (raw / 'leftImg8bit' / 'train', '*_leftImg8bit.png', 'Cityscapes', 'train'),
        'target': (raw / 'leftImg8bit_foggy' / 'train', '*' + FOGGY_SUFFIX + '.png', 'FoggyCityscapes', 'train'),
        'val': (raw / 'leftImg8bit_foggy' / 'val', '*' + FOGGY_SUFFIX + '.png', 'FoggyCityscapes', 'val'),
    }
    records, summary, keys = [], {}, {}
    for kind, (folder, pattern, domain, split) in groups.items():
        require(folder.is_dir(), 'Missing image folder: ' + str(folder))
        images = sorted(folder.rglob(pattern))
        require(len(images) == expected[kind], '{}: expected {} images, found {}'.format(kind, expected[kind], len(images)))
        keys[kind] = {image_key(p) for p in images}
        require(len(keys[kind]) == len(images), 'Duplicate image keys in ' + kind)
        available = label_sets.get(kind, {})
        require(not (set(available) - {p.stem for p in images}), 'Labels without matching images in ' + kind)
        counts, backgrounds = Counter(), []
        for src in images:
            require(png_dimensions(src) == (2048, 1024), 'Unexpected image dimensions: ' + str(src))
            if kind == 'target':
                label = ''  # Never use target train ground truth.
            elif src.stem in available:
                label = available[src.stem]
                counts.update(validate_label(label, src.name))
            else:
                confirm_background(raw, src, split)
                label = ''
                backgrounds.append(src.name)
            rel = src.relative_to(folder)
            dst = out / domain / 'images' / split / rel
            txt = out / domain / 'labels' / split / rel.with_suffix('.txt')
            records.append((src, dst, txt, label))
        summary[kind] = {
            'images': len(images), 'label_files': len(images),
            'objects_per_class': {name: counts[i] for i, name in enumerate(NAMES)},
            'omitted_labels_confirmed_as_background': backgrounds,
            'target_training_labels_intentionally_empty': kind == 'target',
        }
        print('{}: {} images, {} checked background omissions'.format(kind, len(images), len(backgrounds)), flush=True)
    require(keys['source'] == keys['target'], 'Source/target training image pairs do not match')
    require(not (keys['source'] & keys['val']), 'Training/validation overlap detected')
    return records, summary


def yaml_text(out):
    paths = {
        'train': out / 'Cityscapes' / 'images' / 'train',
        'val': out / 'FoggyCityscapes' / 'images' / 'val',
        'uda': out / 'FoggyCityscapes' / 'images' / 'train',
    }
    lines = ['# Official ConfMix 8-class labels; target train labels are empty.']
    for key, path in paths.items():
        lines.append(key + ': ' + json.dumps(path.as_posix()))
    lines.extend(['test:', 'nc: 8', 'names: ' + json.dumps(NAMES), 'download:', ''])
    return '\n'.join(lines)


def verify_existing(path, data):
    if path.exists():
        require(path.is_file() and path.read_bytes() == data,
                'Existing file differs; preserving it and stopping: ' + str(path))


def save_bytes(path, data):
    if path.exists():
        verify_existing(path, data)
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('xb') as f:
        f.write(data)


def materialize(records, copy_images=False):
    for index, (src, dst, txt, label) in enumerate(records, 1):
        dst.parent.mkdir(parents=True, exist_ok=True)
        if not dst.exists():
            if copy_images:
                shutil.copy2(str(src), str(dst))
            else:
                try:
                    os.link(str(src), str(dst))
                except OSError as exc:
                    raise RuntimeError('Hard link failed: {}. If the filesystem does not support '
                                       'hard links, rerun with --copy after checking disk space. {}'.format(dst, exc))
        save_bytes(txt, label.encode('utf-8'))
        if index % 500 == 0 or index == len(records):
            print('Prepared {}/{} images'.format(index, len(records)), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=Path.cwd(), help='ConfMix project directory')
    parser.add_argument('--copy', action='store_true', help='Copy images instead of making hard links')
    args = parser.parse_args()
    root = args.root.resolve()
    require((root / 'data' / 'Cityscapes2Foggy.yaml').is_file(), 'Not a ConfMix project: ' + str(root))
    raw = root / 'datasets' / 'raw'
    out = root / 'datasets' / 'confmix_city2foggy'
    cfg = root / 'data' / 'Cityscapes2Foggy_windows.yaml'
    archives = root / 'datasets' / 'archives'
    label_sets = {kind: load_labels(archives, kind) for kind in ('source', 'val')}
    records, summary = plan_dataset(raw, out, label_sets)
    config = yaml_text(out).encode('utf-8')
    verify_existing(cfg, config)
    for src, dst, txt, label in records:
        verify_existing(txt, label.encode('utf-8'))
        if dst.exists():
            require(dst.is_file(), 'Output image path is not a file: ' + str(dst))
            require(os.path.samefile(str(src), str(dst)) or
                    (src.stat().st_size == dst.stat().st_size and sha256(src) == sha256(dst)),
                    'Existing output image differs; stopped: ' + str(dst))
    # Reject extra files from an unrelated preparation, particularly target GT.
    expected_images = {dst for _, dst, _, _ in records}
    expected_labels = {txt for _, _, txt, _ in records}
    if out.exists():
        actual_images = {p for p in out.rglob('*') if p.is_file() and 'images' in p.relative_to(out).parts}
        actual_labels = {p for p in out.rglob('*.txt') if 'labels' in p.relative_to(out).parts}
        require(not (actual_images - expected_images), 'Unexpected images in output; use a clean output folder')
        require(not (actual_labels - expected_labels), 'Unexpected labels in output; use a clean output folder')
    if args.copy:
        need = sum(src.stat().st_size for src, dst, _, _ in records if not dst.exists())
        free = shutil.disk_usage(str(root)).free
        require(free >= need + 512 * 1024 * 1024, 'Insufficient disk space for --copy')
    materialize(records, args.copy)
    # Prevent old training caches from bypassing the prepared label files.
    if out.exists():
        for cache in out.rglob('*.cache'):
            if 'labels' in cache.relative_to(out).parts:
                cache.unlink()
    save_bytes(cfg, config)
    report = {'classes': NAMES, 'splits': summary,
              'annotation_source': 'https://github.com/giuliomattolin/ConfMix',
              'target_ground_truth_in_training_labels': False,
              'image_content_check': 'PNG headers only; not a full image decode or training test'}
    save_bytes(out / 'preparation_report.json', (json.dumps(report, indent=2) + '\n').encode('utf-8'))
    print('\nDATASET PREPARATION COMPLETE')
    print('YAML: ' + str(cfg))
    print('Report: ' + str(out / 'preparation_report.json'))
    print('Class IDs: ' + ', '.join('{}={}'.format(i, n) for i, n in enumerate(NAMES)))
    print('Target TRAIN labels: 2975 empty files. Target VAL labels: official ground truth.')
    print('Next: use --data data/Cityscapes2Foggy_windows.yaml with the 8-class model.')
    print('Dataset preparation does not validate your modified training code or checkpoints.')


if __name__ == '__main__':
    try:
        main()
    except (RuntimeError, OSError, ValueError, zipfile.BadZipFile) as exc:
        print('\nERROR: ' + str(exc), file=sys.stderr)
        sys.exit(1)
