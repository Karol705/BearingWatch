"""Download two official CWRU recordings for exploration, not model evaluation."""
import hashlib
import json
from pathlib import Path
from urllib.request import urlopen

from scripts.inspect_signal import load_drive_end

ROOT = Path(__file__).resolve().parents[1]
SOURCE = 'https://engineering.case.edu/bearingdatacenter/12k-drive-end-bearing-fault-data'
EXAMPLES = [('105', 'inner_race'), ('118', 'ball')]


def main():
    directory = ROOT / 'data' / 'raw'
    directory.mkdir(parents=True, exist_ok=True)
    records = []
    for identifier, label in EXAMPLES:
        url = f'https://engineering.case.edu/sites/default/files/{identifier}.mat'
        path = directory / f'{identifier}.mat'
        if not path.exists():
            temporary = path.with_suffix('.part')
            try:
                with urlopen(url, timeout=30) as response:
                    temporary.write_bytes(response.read())
                load_drive_end(temporary)
                temporary.replace(path)
            finally:
                temporary.unlink(missing_ok=True)
        signal = load_drive_end(path)
        records.append(dict(recording_id=identifier, label=label, sample_rate_hz=12000,
                            motor_load_hp=0, fault_diameter_inch=0.007, channel='DE',
                            source_page=SOURCE, download_url=url, samples=len(signal),
                            sha256=hashlib.sha256(path.read_bytes()).hexdigest()))
        print(f'Validated: {path.name} ({label}, {len(signal)} samples)')
    (directory / 'manifest.json').write_text(json.dumps(records, indent=2), encoding='utf-8')


if __name__ == '__main__':
    main()
