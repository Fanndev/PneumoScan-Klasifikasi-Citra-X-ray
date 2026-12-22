"""Read-only dataset audit. Filename groups are hints, not verified patient IDs."""
import hashlib
import json
import re
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path

from PIL import Image

BASE = Path(__file__).resolve().parent


def filename_group(path):
    name = path.stem
    match = re.match(r'(person\d+)_', name, re.IGNORECASE)
    if match:
        return 'pneumonia:' + match[1].lower()
    match = re.match(r'((?:NORMAL2-)?IM-\d+)-', name, re.IGNORECASE)
    if match:
        return 'normal:' + match[1].lower()
    return None


def main():
    manifest = json.loads((BASE / 'reports' / 'training-densenet-20261221T220743Z' / 'split_manifest.json').read_text())
    fingerprints = defaultdict(list)
    groups = defaultdict(list)
    counts = {}
    invalid = []
    unmatched = 0
    total_bytes = 0
    for subset in ['train', 'selection', 'calibration', 'test']:
        labels = Counter()
        for filename, label in manifest[subset]:
            path = Path(filename)
            labels[['NORMAL', 'PNEUMONIA'][label]] += 1
            content = path.read_bytes()
            total_bytes += len(content)
            fingerprints[hashlib.sha256(content).hexdigest()].append({'subset': subset, 'file': path.name, 'label': label})
            try:
                with Image.open(path) as image:
                    image.load()
            except Exception as error:
                invalid.append({'subset': subset, 'file': path.name, 'error': str(error)})
            group = filename_group(path)
            if group:
                groups[group].append({'subset': subset, 'file': path.name, 'label': label})
            else:
                unmatched += 1
        counts[subset] = dict(labels)
        print(f'AUDITED {subset}: {sum(labels.values())}', flush=True)
    duplicates = [entries for entries in fingerprints.values() if len(entries) > 1]
    cross_split = [entries for entries in duplicates if len({item['subset'] for item in entries}) > 1]
    cross_groups = {key: entries for key, entries in groups.items() if len({item['subset'] for item in entries}) > 1}
    test_groups = {key: entries for key, entries in cross_groups.items() if any(item['subset'] == 'test' for item in entries)}
    report = {
        'created_at': datetime.now(timezone.utc).isoformat(),
        'source_manifest': 'training-densenet-20261221T220743Z/split_manifest.json',
        'counts': counts, 'images_audited': sum(sum(values.values()) for values in counts.values()),
        'bytes_read': total_bytes, 'unreadable_images': invalid,
        'exact_duplicate_groups': len(duplicates), 'cross_split_exact_duplicate_groups': len(cross_split),
        'cross_split_exact_duplicate_combinations': dict(Counter('+'.join(sorted({item['subset'] for item in entries})) for entries in cross_split)),
        'cross_split_exact_duplicate_groups_involving_test': sum(any(item['subset'] == 'test' for item in entries) for entries in cross_split),
        'cross_split_exact_duplicates': cross_split,
        'filename_grouping_rule': 'person<number>_ prefix for pneumonia; IM-<number>- or NORMAL2-IM-<number>- prefix for NORMAL; hints only, not clinically verified patient identity',
        'unmatched_filename_count': unmatched, 'cross_split_filename_groups': len(cross_groups),
        'cross_split_filename_groups_involving_test': len(test_groups),
        'filename_group_details': cross_groups,
        'limitations': 'Byte hashes do not detect recompressed, cropped, or otherwise similar images. Filename prefixes do not prove or exclude shared patients. Labels are folder labels, not radiologist-reviewed by this project.',
    }
    (BASE / 'reports' / 'dataset_audit.json').write_text(json.dumps(report, indent=2), encoding='utf-8')
    print(json.dumps({key: value for key, value in report.items() if key not in ['filename_group_details', 'cross_split_exact_duplicates']}, indent=2), flush=True)


if __name__ == '__main__':
    main()
