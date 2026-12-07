"""Prepare a compact, full-dataset model for serverless deployment."""
import argparse
import hashlib
from html.parser import HTMLParser
import json
from pathlib import Path
import shutil
import sys
import tempfile
from zipfile import ZipFile

import numpy as np
import requests

BASE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BASE))
from recommender import _load_model

ARCHIVE_ID = '1taEeNcN78G4cSR0fgpBYouTL4Dc4qL-o'
ARCHIVE_SHA256 = 'eb77e47187bf7c68e1e7f703c4fd3ed105929a33918f9d0a54b623d6f9377817'


class DownloadForm(HTMLParser):
    def __init__(self):
        super().__init__()
        self.params = {}

    def handle_starttag(self, tag, attrs):
        values = dict(attrs)
        if tag == 'input' and values.get('type') == 'hidden':
            self.params[values['name']] = values.get('value', '')


def download_database(directory):
    session = requests.Session()
    url = 'https://drive.usercontent.google.com/download'
    response = session.get(url, params={'id': ARCHIVE_ID, 'export': 'download'},
                           stream=True, timeout=(10, 60))
    response.raise_for_status()
    if 'text/html' in response.headers.get('Content-Type', ''):
        form = DownloadForm()
        form.feed(response.text)
        response.close()
        if form.params.get('id') != ARCHIVE_ID:
            raise RuntimeError('The archive download confirmation was unavailable')
        response = session.get(url, params=form.params, stream=True, timeout=(10, 60))
        response.raise_for_status()
    archive = directory / 'Archive.zip'
    digest = hashlib.sha256()
    with response, archive.open('wb') as target:
        for chunk in response.iter_content(1024 * 1024):
            digest.update(chunk)
            target.write(chunk)
    if digest.hexdigest() != ARCHIVE_SHA256:
        raise RuntimeError('The dataset archive checksum does not match the verified source')
    with ZipFile(archive) as zipped:
        # Never extract the archive's expired token or any executable content.
        with zipped.open('anime.db') as source, (directory / 'anime.db').open('wb') as target:
            shutil.copyfileobj(source, target)
    return directory / 'anime.db'


def pack_model(db, output):
    stat = db.stat()
    users, items, mask, centered, counts, norms = _load_model(str(db.resolve()), stat.st_mtime_ns, stat.st_size)
    output.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(output / 'ratings.npz', data=centered.data, indices=centered.indices,
        indptr=centered.indptr, shape=np.asarray(centered.shape), users=np.asarray(list(users)),
        items=np.asarray(list(items), dtype=np.int32), counts=counts, norms=norms)
    with (output / 'ratings.npz').open('rb') as model_file:
        model_checksum = hashlib.file_digest(model_file, 'sha256').hexdigest()
    info = {'format': 1, 'method': 'user_based_collaborative_filtering',
            'historical_users': len(users), 'anime': len(items), 'rating_pairs': int(mask.nnz),
            'source_archive_sha256': ARCHIVE_SHA256,
            'model_sha256': model_checksum}
    (output / 'manifest.json').write_text(json.dumps(info, indent=2))
    print(f'Prepared full dataset: {info["rating_pairs"]:,} rating pairs; '
          f'{info["historical_users"]:,} users; {len(items):,} anime. '
          f'Packed size: {(output / "ratings.npz").stat().st_size / 1024 / 1024:.1f} MiB.', flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--download', action='store_true')
    parser.add_argument('--db', type=Path, default=BASE / 'anime.db')
    parser.add_argument('--output', type=Path, default=BASE / 'packaged_model')
    args = parser.parse_args()
    if args.download and (args.output / 'ratings.npz').is_file():
        info = json.loads((args.output / 'manifest.json').read_text())
        with (args.output / 'ratings.npz').open('rb') as model_file:
            checksum = hashlib.file_digest(model_file, 'sha256').hexdigest()
        if info.get('format') != 1 or info.get('source_archive_sha256') != ARCHIVE_SHA256 or info.get('model_sha256') != checksum:
            raise RuntimeError('The prepared model did not match its verified manifest')
        print('Using the verified, prebuilt full-dataset model.', flush=True)
    elif args.download:
        with tempfile.TemporaryDirectory(prefix='anime-dataset-') as tmp:
            pack_model(download_database(Path(tmp)), args.output)
    else:
        pack_model(args.db, args.output)
    public = BASE / 'public'
    public.mkdir(exist_ok=True)
    for source in (BASE / 'static').iterdir():
        if source.is_file():
            shutil.copyfile(source, public / source.name)
