import csv
import json
from pathlib import Path
import tempfile
from unittest import TestCase
from unittest.mock import Mock, patch

import main
from scripts.import_public_profile import import_profile


class LocalModeTests(TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.directory = Path(self.temp.name)
        self.addCleanup(self.temp.cleanup)
        self.addCleanup(main._metadata_rows.cache_clear)
        self.snapshot = {'username': 'tester', 'fetched_at': '2026-11-11T12:00:00+00:00',
                         'entries': [{'id': 1, 'title': 'Favorite', 'score': 9, 'status': 'completed'}]}
        (self.directory / 'tester.json').write_text(json.dumps(self.snapshot))
        self.client = main.app.test_client()

    def test_snapshot_profile_works_without_any_api_call(self):
        with patch.object(main, 'LOCAL_PROFILE_DIR', str(self.directory)), \
                patch.object(main, 'mal_get') as api:
            response = self.client.get('/api/animelist?username=Tester')
            self.assertEqual(response.status_code, 200)
            self.assertEqual(response.json['list'], self.snapshot['entries'])
            api.assert_not_called()

    def test_snapshot_identity_must_match_requested_profile(self):
        self.snapshot['username'] = 'different-user'
        (self.directory / 'tester.json').write_text(json.dumps(self.snapshot))
        with patch.object(main, 'LOCAL_PROFILE_DIR', str(self.directory)):
            self.assertEqual(self.client.get('/api/animelist?username=tester').status_code, 422)

    def test_missing_snapshot_is_an_explicit_error(self):
        with patch.object(main, 'LOCAL_PROFILE_DIR', str(self.directory)), \
                patch.object(main, 'mal_get') as api:
            response = self.client.get('/api/animelist?username=missing')
            self.assertEqual(response.status_code, 422)
            api.assert_not_called()

    def test_metadata_is_local_and_missing_numeric_values_are_json_safe(self):
        path = self.directory / 'metadata.csv'
        with path.open('w', newline='') as out:
            writer = csv.DictWriter(out, fieldnames=['anime_id', 'title', 'image_url', 'score', 'genre', 'related'])
            writer.writeheader()
            writer.writerow({'anime_id': 2, 'title': 'Dataset title',
                'image_url': 'https://myanimelist.cdn-dena.com/images/anime/1/example.jpg',
                'score': 'nan', 'genre': 'Action, Drama',
                'related': "{'Prequel': [{'type': 'anime', 'mal_id': 1}]}"})
        with patch.object(main, 'LOCAL_PROFILE_DIR', str(self.directory)), \
                patch.object(main, 'METADATA_CSV', str(path)), patch.object(main, 'mal_get') as api:
            metadata = main.mal_one(2)
            self.assertEqual(metadata['title'], 'Dataset title')
            self.assertIsNone(metadata['mean'])
            self.assertEqual(metadata['related_anime'][0]['node']['id'], 1)
            self.assertIn('cdn.myanimelist.net', metadata['main_picture']['large'])
            api.assert_not_called()

    def test_recommendation_response_labels_snapshot_and_uses_dataset_only(self):
        candidate = {'anime_id': 2, 'score': 8.5, 'support': 10,
                     'source': 'similar_viewers', 'reason': 'Ten similar viewers rated this anime.'}
        with patch.object(main, 'LOCAL_PROFILE_DIR', str(self.directory)), \
                patch.object(main, 'DB_PATH', __file__), \
                patch.object(main, 'collaborative', return_value=[candidate]), \
                patch.object(main, 'dataset_metadata', return_value={'id': 2, 'title': 'Dataset pick'}), \
                patch.object(main, 'mal_get') as api:
            response = self.client.get('/api/recommendations?username=tester')
            self.assertEqual(response.status_code, 200)
            self.assertEqual(response.json['profile']['source'], 'local_snapshot')
            self.assertEqual(response.json['profile']['fetched_at'], self.snapshot['fetched_at'])
            self.assertEqual(response.json['recommendations'][0]['score'], 8.5)
            self.assertEqual(response.json['method'], 'similar_viewers')
            api.assert_not_called()

    def test_importer_preserves_existing_snapshot_on_empty_response(self):
        original = (self.directory / 'tester.json').read_text()
        response = Mock()
        response.json.return_value = []
        with patch('scripts.import_public_profile.requests.get', return_value=response):
            with self.assertRaises(ValueError):
                import_profile('tester', self.directory)
        self.assertEqual((self.directory / 'tester.json').read_text(), original)
