from contextlib import closing, redirect_stdout
import io
from pathlib import Path
import sqlite3
import tempfile
from unittest import TestCase

from recommender import collaborative, _load_model, _load_packed_model
from scripts.build_model import pack_model
from test_recommender import entry


class PackedModelTests(TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.db = Path(self.temp.name) / 'ratings.db'
        self.packed = Path(self.temp.name) / 'packed'
        with closing(sqlite3.connect(self.db)) as conn, conn:
            conn.execute('CREATE TABLE animelists (username TEXT, anime_id INTEGER, score REAL)')
            for user in ('a', 'b', 'c'):
                conn.executemany('INSERT INTO animelists VALUES (?, ?, ?)',
                    [(user, aid, score) for aid, score in ((1, 10), (2, 8), (3, 2), (4, 9))])
        self.entries = [entry(1, 10), entry(2, 8), entry(3, 2)]
        with redirect_stdout(io.StringIO()):
            pack_model(self.db, self.packed)

    def tearDown(self):
        _load_packed_model.cache_clear()
        _load_model.cache_clear()
        self.temp.cleanup()

    def test_packed_predictions_match_sqlite_exactly(self):
        expected = collaborative(self.entries, 'me', self.db)
        self.assertTrue(expected)
        self.assertEqual(collaborative(self.entries, 'me', self.packed), expected)
        self.assertTrue((self.packed / 'manifest.json').is_file())

    def test_packed_model_excludes_unrated_watchlist(self):
        entries = self.entries + [entry(4, 0, 'plan_to_watch')]
        self.assertEqual(collaborative(entries, 'me', self.packed), [])
