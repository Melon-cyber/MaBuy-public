import os
import unittest
from unittest.mock import patch
from fastapi.testclient import TestClient
from src.presentation.api.main import app

TEST_TOKEN = "unit-test-token"

class TestMobileGateway(unittest.TestCase):

    def setUp(self):
        env = patch.dict(os.environ, {"MABUY_MOBILE_AUTH_TOKEN": TEST_TOKEN})
        env.start()
        self.addCleanup(env.stop)
        self.client = TestClient(app)
        self.token = TEST_TOKEN
        self.auth_headers = {"Authorization": f"Bearer {self.token}"}

    def test_missing_token_rejected(self):
        """The lounge must reject unauthenticated requests with 401."""
        response = self.client.get("/api/v1/mobile/media/radio")
        self.assertEqual(response.status_code, 401)

    def test_invalid_token_rejected(self):
        """The lounge must reject wrong tokens with 401."""
        response = self.client.get(
            "/api/v1/mobile/media/radio",
            headers={"Authorization": "Bearer wrong-token-xyz"}
        )
        self.assertEqual(response.status_code, 401)

    def test_api_is_closed_without_a_configured_token(self):
        """No token, or one published in the repository, means the mobile API is off."""
        for value in ("", "mabuy-dev-token", "generate_a_random_32_character_hex_secret_here"):
            with self.subTest(token=value), patch.dict(os.environ, {"MABUY_MOBILE_AUTH_TOKEN": value}):
                response = self.client.get(
                    "/api/v1/mobile/media/radio", headers={"Authorization": f"Bearer {value}"}
                )
                self.assertEqual(response.status_code, 503)

    def test_cinema_vault_catalog(self):
        """Returns curated cinema vault catalog."""
        response = self.client.get(
            "/api/v1/mobile/media/cinema",
            headers=self.auth_headers
        )
        self.assertEqual(response.status_code, 200)
        data = response.json()
        self.assertEqual(data["status"], "success")
        self.assertGreaterEqual(len(data["movies"]), 1)
        self.assertIn("embed_url", data["movies"][0])

    def test_cyber_radio_stations(self):
        """Returns 24/7 lossless cyber radio stations."""
        response = self.client.get(
            "/api/v1/mobile/media/radio",
            headers=self.auth_headers
        )
        self.assertEqual(response.status_code, 200)
        data = response.json()
        self.assertEqual(data["status"], "success")
        self.assertGreaterEqual(len(data["stations"]), 1)
        self.assertIn("stream_url", data["stations"][0])

    def test_spotify_playlist(self):
        """Returns Creator's official Spotify playlist."""
        response = self.client.get(
            "/api/v1/mobile/media/spotify",
            headers=self.auth_headers
        )
        self.assertEqual(response.status_code, 200)
        data = response.json()
        self.assertEqual(data["status"], "success")
        self.assertEqual(data["playlist_id"], "2jXNXmksAPecZ3aNgilBu8")
        self.assertIn("embed_url", data)

    def test_mobile_page_served(self):
        """Serves the Web/PWA mobile client on GET and HEAD /mobile."""
        get_res = self.client.get("/mobile")
        self.assertEqual(get_res.status_code, 200)
        self.assertIn("MABUY CITADEL", get_res.text)

        head_res = self.client.head("/mobile")
        self.assertEqual(head_res.status_code, 200)

    def test_empty_music_search(self):
        """An empty query returns no tracks."""
        res_empty = self.client.get("/api/v1/mobile/media/search-music?q=", headers=self.auth_headers)
        self.assertEqual(res_empty.status_code, 200)
        self.assertEqual(res_empty.json()["tracks"], [])


if __name__ == "__main__":
    unittest.main()

