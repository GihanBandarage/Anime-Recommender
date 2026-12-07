"""Sparse, confidence-weighted collaborative filtering; no invented user ratings."""
from array import array
from contextlib import closing
from functools import lru_cache
from pathlib import Path
import sqlite3
import threading

import numpy as np
from scipy.sparse import csr_matrix


_model_lock = threading.Lock()


def rated_entries(entries):
    return {int(e['id']): float(e['score']) for e in entries
            if e.get('id') and 0 < float(e.get('score') or 0) <= 10
            and e.get('status') != 'plan_to_watch'}


@lru_cache(maxsize=1)
def _load_model(path, mtime, size):
    # Read-only mode must never silently create an empty database.
    users, items = {}, {}
    row_ids, column_ids, scores = array('I'), array('I'), array('f')
    # Stream into compact numeric buffers. A Python list of 19 million tuples
    # would consume several GB before we even construct the sparse matrix.
    with closing(sqlite3.connect(Path(path).as_uri() + '?mode=ro', uri=True)) as conn:
        cursor = conn.execute('''SELECT lower(username), anime_id, AVG(score)
            FROM animelists WHERE score BETWEEN 1 AND 10
            AND username IS NOT NULL AND anime_id > 0
            GROUP BY lower(username), anime_id''')
        for name, aid, score in cursor:
            aid = int(aid)
            row_ids.append(users.setdefault(name, len(users)))
            column_ids.append(items.setdefault(aid, len(items)))
            scores.append(score)
    matrix = csr_matrix((np.frombuffer(scores, dtype=np.float32),
                         (np.frombuffer(row_ids, dtype=np.uint32),
                          np.frombuffer(column_ids, dtype=np.uint32))),
                        shape=(len(users), len(items)))
    counts = np.diff(matrix.indptr)
    means = np.asarray(matrix.sum(axis=1)).ravel() / np.maximum(counts, 1)
    centered = matrix.copy()
    centered.data -= np.repeat(means, counts)
    norms = np.sqrt(np.asarray(centered.multiply(centered).sum(axis=1)).ravel())
    mask = matrix.astype(bool)
    return users, items, mask, centered, counts, norms


def collaborative(entries, username, db_path, limit=40):
    """Require 3 shared ratings and 3 supporting neighbors per prediction.

    Keep the historical matrix sparse and cache it until the database changes.
    The live user is a separate vector, never merged with their historical row.
    """
    path = Path(db_path).resolve()
    if not path.is_file() and not (path / 'ratings.npz').is_file():
        return []
    ratings = rated_entries(entries)
    if len(ratings) < 3:
        return []
    source = path / 'ratings.npz' if path.is_dir() else path
    stat = source.stat()
    with _model_lock:
        loader = _load_packed_model if path.is_dir() else _load_model
        users, items, mask, centered, counts, norms = loader(
            str(path), stat.st_mtime_ns, stat.st_size)
    known = [(items[aid], score) for aid, score in ratings.items() if aid in items]
    if len(known) < 3:
        return []
    user_mean = float(np.mean(list(ratings.values())))
    cols, scores = zip(*known)
    vector = csr_matrix(([s - user_mean for s in scores], ([0] * len(cols), cols)),
                        shape=(1, len(items)))
    norm = np.linalg.norm(vector.data)
    if norm < 1e-8:
        return []
    overlap = np.asarray(mask[:, list(cols)].sum(axis=1)).ravel()
    similarity = (centered @ vector.T).toarray().ravel() / np.maximum(norms * norm, 1e-8)
    weights = np.maximum(similarity, 0) * overlap / (overlap + 25)
    weights[(overlap < 3) | (counts < 4)] = 0
    if username.casefold() in users:
        weights[users[username.casefold()]] = 0
    neighbors = np.flatnonzero(weights > 0)
    neighbors = neighbors[np.argsort(weights[neighbors])[-100:]]
    if len(neighbors) < 3:
        return []
    w = weights[neighbors]
    denom = np.asarray(mask[neighbors].T @ w).ravel()
    support = np.asarray(mask[neighbors].sum(axis=0)).ravel()
    deviation = np.asarray(centered[neighbors].T @ w).ravel()
    # Shrink sparse evidence back toward the user's mean, rather than letting
    # one enthusiastic neighbor produce a perfect 10.
    predictions = user_mean + deviation / (denom + 0.5)
    excluded = {int(e['id']) for e in entries if e.get('id')}
    out = []
    for aid, col in items.items():
        if aid in excluded or support[col] < 3 or denom[col] <= 0:
            continue
        out.append({'anime_id': aid, 'score': round(float(np.clip(predictions[col], 1, 10)), 2),
                    'support': int(support[col]), 'source': 'similar_viewers',
                    'reason': f'{int(support[col])} viewers with similar taste rated this anime.'})
    return sorted(out, key=lambda x: (-x['score'], -x['support'], x['anime_id']))[:limit]


@lru_cache(maxsize=1)
def _load_packed_model(path, mtime, size):
    """Load the same full-dataset comparison model prepared at build time."""
    with np.load(Path(path) / 'ratings.npz', allow_pickle=False) as data:
        shape = tuple(int(value) for value in data['shape'])
        indices, indptr = data['indices'], data['indptr']
        centered = csr_matrix((data['data'], indices, indptr), shape=shape)
        mask = csr_matrix((np.ones(len(indices), dtype=bool), indices, indptr), shape=shape)
        users = {str(name): i for i, name in enumerate(data['users'])}
        items = {int(aid): i for i, aid in enumerate(data['items'])}
        return users, items, mask, centered, data['counts'], data['norms']
