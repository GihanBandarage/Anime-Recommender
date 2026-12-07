"""Run the local app with optional settings from the ignored .env.local file."""
import os
from pathlib import Path
import sys

BASE = Path(__file__).resolve().parents[1]
ALLOWED = {'MAL_CLIENT_ID', 'MAL_TOKEN', 'LOCAL_PROFILE_DIR', 'DB_PATH',
           'METADATA_CSV', 'TOKEN_FILE', 'MODEL_PATH', 'HOST', 'PORT'}


def run():
    config = BASE / '.env.local'
    if config.exists():
        for line in config.read_text().splitlines():
            key, separator, value = line.strip().partition('=')
            if separator and key in ALLOWED:
                value = value.strip()
                if len(value) >= 2 and value[0] == value[-1] and value[0] in ('"', "'"):
                    value = value[1:-1]
                os.environ.setdefault(key, value)
    host, port = os.environ.get('HOST', '127.0.0.1'), os.environ.get('PORT', '5022')
    os.execv(sys.executable, [sys.executable, '-m', 'gunicorn', '--chdir', str(BASE),
        '--bind', f'{host}:{port}', '--workers', '1', '--threads', '4', '--timeout', '180', 'main:app'])


if __name__ == '__main__':
    run()
