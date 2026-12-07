"""Save a public MAL profile snapshot for local dataset-only development.

Uses MAL's website list endpoint, not a recommendation endpoint. This is an
undocumented public-web interface and may change. Nothing is sent to Git.
"""
import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import re
import time
from urllib.parse import quote

import requests

STATUSES = {1: 'watching', 2: 'completed', 3: 'on_hold', 4: 'dropped', 6: 'plan_to_watch'}


def import_profile(username, directory):
    if not re.fullmatch(r'[A-Za-z0-9_-]{2,16}', username):
        raise ValueError('Invalid MAL username')
    entries = {}
    url = f'https://myanimelist.net/animelist/{quote(username, safe="")}/load.json'
    for offset in range(0, 30000, 300):
        response = requests.get(url, params={'status': 7, 'offset': offset}, timeout=(5, 20))
        response.raise_for_status()
        rows = response.json()
        if not isinstance(rows, list):
            raise ValueError('MAL did not return a public anime list')
        for row in rows:
            aid = int(row['anime_id'])
            entries[aid] = {'id': aid, 'title': row['anime_title'], 'score': row.get('score', 0),
                            'status': STATUSES.get(row.get('status'), 'unknown'),
                            'updated_at': str(row.get('updated_at', ''))}
        if len(rows) < 300:
            break
        time.sleep(0.34)
    else:
        raise ValueError('Profile exceeds local import limit; refusing to save a partial list')
    if not entries:
        raise ValueError('No public entries found; existing snapshot was not replaced')
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / f'{username.casefold()}.json'
    snapshot = {'username': username, 'fetched_at': datetime.now(timezone.utc).isoformat(),
                'source_url': url, 'entries': list(entries.values())}
    temporary = path.with_suffix('.json.tmp')
    temporary.write_text(json.dumps(snapshot, ensure_ascii=False, indent=2))
    temporary.replace(path)
    return path, len(entries)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('username')
    parser.add_argument('--directory', type=Path,
                        default=Path(__file__).resolve().parents[1] / 'local_profiles')
    args = parser.parse_args()
    path, count = import_profile(args.username, args.directory)
    print(f'Saved {count} entries to {path}. Refresh with this command when your list changes.')
