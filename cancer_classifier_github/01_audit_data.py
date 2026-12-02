"""Check image integrity, identify exact duplicates and record dataset splits."""

import csv
import hashlib
import io
import json
from collections import Counter
from datetime import datetime, timezone

from PIL import Image
from settings import DATA_DIR, RESULTS_DIR


def main():
    output = RESULTS_DIR / 'data_audit'
    if output.exists():
        raise SystemExit('Audit already exists. Move it aside before making a new audit.')
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    for split in ['train', 'val', 'test']:
        if not (DATA_DIR / split).is_dir():
            raise SystemExit(f'Missing dataset folder: {DATA_DIR / split}. Set DATA_DIR in settings.py.')
    classes = sorted(p.name for p in (DATA_DIR / 'train').iterdir() if p.is_dir())
    if not classes:
        raise SystemExit('No training class folders found. Check DATA_DIR in settings.py.')
    for split in ['val', 'test']:
        names = sorted(p.name for p in (DATA_DIR / split).iterdir() if p.is_dir())
        if names != classes:
            raise SystemExit(f'{split} classes do not match the training classes.')

    output.mkdir()

    rows, seen, conflicts = [], {}, []
    counts = Counter()
    # Keep the earliest copy: train first, then validation, then test.
    for split in ['train', 'val', 'test']:
        for class_name in classes:
            for path in sorted((DATA_DIR / split / class_name).iterdir()):
                if not path.is_file() or path.suffix.lower() not in {'.jpg', '.jpeg', '.png', '.bmp', '.tif', '.tiff'}:
                    continue
                row = dict(split=split, class_name=class_name,
                           relative_path=path.relative_to(DATA_DIR).as_posix(),
                           bytes=path.stat().st_size, width='', height='',
                           file_sha256='', pixel_sha256='', included=True, reason='')
                # A file-access failure stops the audit; it is not treated as a bad image.
                content = path.read_bytes()
                row['file_sha256'] = hashlib.sha256(content).hexdigest()
                try:
                    with Image.open(io.BytesIO(content)) as image:
                        image = image.convert('RGB')
                        image.load()  # Decode the pixels to detect damaged image data.
                        row['width'], row['height'] = image.size
                        pixels = str(image.size).encode() + image.tobytes()
                        row['pixel_sha256'] = hashlib.sha256(pixels).hexdigest()
                    previous = seen.get(row['pixel_sha256'])
                    if previous:
                        row['included'] = False
                        row['reason'] = 'duplicate_of:' + previous['relative_path']
                        if previous['class_name'] != class_name:
                            conflicts.append([previous['relative_path'], row['relative_path']])
                    else:
                        seen[row['pixel_sha256']] = row
                except Exception as error:
                    row['included'] = False
                    row['reason'] = 'unreadable:' + str(error)
                rows.append(row)
                counts[(split, class_name, 'before')] += 1
                counts[(split, class_name, 'after')] += int(row['included'])
                if len(rows) % 100 == 0:
                    print(f'Checked {len(rows):,} images', flush=True)

    if not rows:
        raise SystemExit('No supported images found. Check the dataset folders.')

    with (output / 'manifest.csv').open('w', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    with (output / 'class_counts.csv').open('w', newline='') as handle:
        writer = csv.writer(handle)
        writer.writerow(['split', 'class_name', 'before', 'after'])
        for split in ['train', 'val', 'test']:
            for name in classes:
                writer.writerow([split, name, counts[(split, name, 'before')], counts[(split, name, 'after')]])
    empty_classes = [f'{s}/{c}' for s in ['train', 'val', 'test'] for c in classes
                     if counts[(s, c, 'after')] == 0]
    summary = {
        'created_utc': datetime.now(timezone.utc).isoformat(),
        'class_names': classes,
        'images_checked': len(rows),
        'images_included': sum(row['included'] for row in rows),
        'duplicates_excluded': sum(row['reason'].startswith('duplicate_of:') for row in rows),
        'unreadable_excluded': sum(row['reason'].startswith('unreadable:') for row in rows),
        'cross_label_conflicts': conflicts, 'empty_classes': empty_classes,
        'ready_for_training': not conflicts and not empty_classes,
        'split_origin': 'Existing folders; original splitting method and seed unknown.',
        'duplicate_policy': 'Identical decoded RGB pixels, including dimensions; retain first copy in train, val, test order. Original files untouched.',
        'limitation': 'Exact duplicates only. Patient/slide separation and related augmented images cannot be verified without source identifiers.',
    }
    (output / 'summary.json').write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == '__main__':
    main()
