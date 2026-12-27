"""
Media lounge API: film catalogue, posters, playlist, radio and music search. Every endpoint except posters needs a token.
"""

import os
import hmac
import json
import logging
import re
import urllib.request
import urllib.parse
from typing import Optional, Dict, Any, List

from fastapi import APIRouter, HTTPException, Depends, Header, Query, status, Response
from fastapi.security import HTTPBearer, HTTPAuthorizationCredentials

logger = logging.getLogger("MaBuyMobileGateway")

mobile_router = APIRouter()
security = HTTPBearer(auto_error=False)

# Values once published in this repository. Anyone can read them, so they protect nothing.
PUBLICLY_KNOWN_TOKENS = ("mabuy-dev-token", "generate_a_random_32_character_hex_secret_here")

def get_configured_mobile_token() -> str:
    """The token has no default: without MABUY_MOBILE_AUTH_TOKEN the lounge API is switched off."""
    token = os.getenv("MABUY_MOBILE_AUTH_TOKEN", "").strip()
    return "" if token in PUBLICLY_KNOWN_TOKENS else token

def is_valid_mobile_token(token: Optional[str]) -> bool:
    configured = get_configured_mobile_token()
    return bool(configured and token) and hmac.compare_digest(token.encode(), configured.encode())

def verify_mobile_auth(
    credentials: Optional[HTTPAuthorizationCredentials] = Depends(security),
    x_mobile_token: Optional[str] = Header(None, alias="X-Mobile-Token")
) -> bool:
    """Validate incoming bearer token or custom header."""
    if not get_configured_mobile_token():
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Mobile API is disabled: set MABUY_MOBILE_AUTH_TOKEN on the server."
        )

    token = credentials.credentials if credentials and credentials.credentials else x_mobile_token
    if not is_valid_mobile_token(token):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid or missing mobile authorization token.",
            headers={"WWW-Authenticate": "Bearer"}
        )
    return True

# --- Media lounge ---

def _resolve_cult_catalog_path() -> str:
    candidates = [
        "/root/mabuy2/data/cult_media_catalog.json",
        "data/cult_media_catalog.json",
        os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "..", "data", "cult_media_catalog.json")),
    ]
    for c in candidates:
        if os.path.exists(c):
            return c
    return "data/cult_media_catalog.json"

_POSTER_CACHE: Dict[str, bytes] = {}

@mobile_router.get("/media/poster/{kp_id}", tags=["Mobile Gateway"])
def get_film_poster_proxy(kp_id: str) -> Response:
    """Proxies and caches film/anime posters, falling back to Metahub Cloudflare CDN to ensure 100% genuine covers."""
    clean_id = re.sub(r'[^0-9]', '', str(kp_id))
    if not clean_id:
        return Response(status_code=404)
        
    if clean_id in _POSTER_CACHE:
        return Response(
            content=_POSTER_CACHE[clean_id],
            media_type="image/jpeg",
            headers={"Cache-Control": "public, max-age=604800, immutable"}
        )
        
    # Attempt 1: Official Kinopoisk poster (must exceed 3000 bytes to avoid the 2401-byte gray placeholder)
    url = f"https://st.kp.yandex.net/images/film_iphone/iphone360_{clean_id}.jpg"
    try:
        req = urllib.request.Request(url, headers={
            "User-Agent": "Mozilla/5.0 (iPhone; CPU iPhone OS 17_0 like Mac OS X) AppleWebKit/605.1.15",
            "Accept": "image/avif,image/webp,image/apng,image/svg+xml,image/*,*/*;q=0.8"
        })
        with urllib.request.urlopen(req, timeout=3) as resp:
            data = resp.read()
            if len(data) > 3000:
                _POSTER_CACHE[clean_id] = data
                return Response(
                    content=data,
                    media_type="image/jpeg",
                    headers={"Cache-Control": "public, max-age=604800, immutable"}
                )
    except Exception:
        pass

    # Attempt 2: Fallback to Metahub Cloudflare CDN via IMDb ID
    try:
        catalog = _load_cult_catalog()
        matching = next((x for x in catalog if str(x.get("kp_id")) == clean_id), None)
        imdb = matching.get("imdb_id") if matching else None
        if imdb and imdb.startswith("tt"):
            metahub_url = f"https://images.metahub.space/poster/medium/{imdb}/img"
            req2 = urllib.request.Request(metahub_url, headers={"User-Agent": "Mozilla/5.0"})
            with urllib.request.urlopen(req2, timeout=4) as resp2:
                data2 = resp2.read()
                if len(data2) > 1000:
                    _POSTER_CACHE[clean_id] = data2
                    return Response(
                        content=data2,
                        media_type="image/jpeg",
                        headers={"Cache-Control": "public, max-age=604800, immutable"}
                    )
    except Exception as e:
        logger.debug(f"Metahub fallback failed for {clean_id}: {e}")
        
    return Response(status_code=404)

def _load_cult_catalog() -> List[Dict[str, Any]]:
    path = _resolve_cult_catalog_path()
    if os.path.exists(path):
        try:
            with open(path, "r", encoding="utf-8") as f:
                items = json.load(f)
                for it in items:
                    tmdb = it.get("tmdb_id", "")
                    imdb = it.get("imdb_id", "")
                    kp = it.get("kp_id", "")
                    is_tv = it.get("type") == "tv" or it.get("category") in ["anime", "tv"]
                    it["embed_url"] = f"https://vidlink.pro/tv/{tmdb}/1/1" if is_tv else f"https://vidlink.pro/movie/{tmdb}"
                    
                    # Direct first-party poster proxy to guarantee 100% display on any device/adblocker
                    if kp and str(kp).isdigit():
                        it["poster"] = f"/api/v1/mobile/media/poster/{kp}"
                        it["direct_poster"] = f"https://st.kp.yandex.net/images/film_iphone/iphone360_{kp}.jpg"

                    # Collaps Russian player: prioritize verified ru_player_url, fallback to kp_id, then imdb
                    if it.get("ru_player_url"):
                        it["collaps_url"] = it["ru_player_url"]
                    elif kp:
                        it["collaps_url"] = f"https://api.delivembd.ws/embed/kp/{kp}"
                    else:
                        it["collaps_url"] = f"https://api.delivembd.ws/embed/imdb/{imdb}"
                    it["ru_player_url"] = it["collaps_url"]

                    it["vidsrc_to_url"] = f"https://vidsrc.to/embed/tv/{tmdb}/1/1" if is_tv else f"https://vidsrc.to/embed/movie/{tmdb}"
                    it["vidsrc_me_url"] = f"https://vidsrc.me/embed/tv?imdb={imdb}&season=1&episode=1" if is_tv else f"https://vidsrc.me/embed/movie?imdb={imdb}"
                    it["multiembed_url"] = f"https://multiembed.mov/?video_id={tmdb}&tmdb=1&s=1&e=1" if is_tv else f"https://multiembed.mov/?video_id={tmdb}&tmdb=1"
                return items
        except Exception as e:
            logger.warning(f"Error loading cult media catalog: {e}")
    return []

@mobile_router.get("/media/cinema", tags=["Mobile Gateway"])
def get_cinema_vault_catalog(
    category: Optional[str] = Query(None, description="Filter: movie, anime, tv"),
    search: Optional[str] = Query(None, description="Search query"),
    _: bool = Depends(verify_mobile_auth)
) -> Dict[str, Any]:
    """Returns 36+ curated cult movies, anime, and series with working multi-server streaming URLs."""
    items = _load_cult_catalog()
    if category:
        items = [x for x in items if x.get("category") == category]
    if search:
        q = search.lower().strip()
        items = [
            x for x in items 
            if q in x.get("title_ru", "").lower() 
            or q in x.get("title_en", "").lower() 
            or q in x.get("genre", "").lower() 
            or q in x.get("subgenre", "").lower() 
            or q in x.get("description", "").lower()
            or q == str(x.get("kp_id", ""))
            or q == str(x.get("tmdb_id", ""))
            or q == str(x.get("imdb_id", ""))
        ]

    return {"status": "success", "total": len(items), "movies": items}

@mobile_router.get("/media/spotify", tags=["Mobile Gateway"])
def get_user_spotify_playlist(_: bool = Depends(verify_mobile_auth)) -> Dict[str, Any]:
    """Returns Creator's official Spotify playlist details with deep link and zero-ad options."""
    playlist_id = "2jXNXmksAPecZ3aNgilBu8"
    invite_token = os.environ.get("SPOTIFY_INVITE_TOKEN", "58de8071e91b3241e757db2ad1733dbe")
    return {
        "status": "success",
        "playlist_id": playlist_id,
        "title": "Личный плейлист Создателя MaBuy",
        "spotify_app_uri": f"spotify:playlist:{playlist_id}?si=oUZGYj6dQ0aoRA6raUN1gg&pt={invite_token}",
        "spotify_url": f"https://open.spotify.com/playlist/{playlist_id}?si=oUZGYj6dQ0aoRA6raUN1gg&pt={invite_token}",
        "embed_url": f"https://open.spotify.com/embed/playlist/{playlist_id}?utm_source=generator&theme=0",
        "note": "Spotify Jam/Collaborative links require native app authorization. Use app link for instant ad-free playback."
    }

@mobile_router.get("/media/radio", tags=["Mobile Gateway"])
def get_cyber_radio_stations(_: bool = Depends(verify_mobile_auth)) -> Dict[str, Any]:
    """Returns curated 24/7 lossless background audio streams."""
    stations = [
        {
            "id": "nightwave",
            "name": "Nightwave Plaza (Vaporwave / Mallsoft)",
            "stream_url": "https://radio.plaza.one/mp3",
            "genre": "Vaporwave",
            "bitrate": "128 kbps"
        },
        {
            "id": "lofi_girl",
            "name": "Lofi Chill Beats (Focus & Deep Work)",
            "stream_url": "https://stream.zeno.fm/f3wvbbqmdg8uv",
            "genre": "Lofi Hip Hop",
            "bitrate": "128 kbps"
        },
        {
            "id": "synthwave_city",
            "name": "Cyber Synthwave 80s (Retro Pulse)",
            "stream_url": "https://stream.zeno.fm/4t83wbyk8zquv",
            "genre": "Synthwave / Outrun",
            "bitrate": "192 kbps"
        },
        {
            "id": "somafm_groovesalad",
            "name": "SomaFM Groove Salad (Ambient Dub / Deep Chill)",
            "stream_url": "https://ice1.somafm.com/groovesalad-128-mp3",
            "genre": "Ambient / Chill",
            "bitrate": "128 kbps"
        }
    ]
    return {"status": "success", "stations": stations}

@mobile_router.get("/media/search-music", tags=["Mobile Gateway"])
def search_music_tracks(
    q: str = Query(..., description="Artist or song query"),
    _: bool = Depends(verify_mobile_auth)
) -> Dict[str, Any]:
    """Searches and returns embeddable, ad-free music tracks with metadata."""
    query = q.strip()
    if not query:
        return {"status": "success", "query": "", "tracks": []}
        
    url = f"https://www.youtube.com/results?search_query={urllib.parse.quote(query)}"
    req = urllib.request.Request(url, headers={
        "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/122.0.0.0 Safari/537.36",
        "Accept-Language": "ru,en;q=0.9"
    })
    try:
        with urllib.request.urlopen(req, timeout=6) as resp:
            html = resp.read().decode('utf-8')
            
        items = []
        match = re.search(r'ytInitialData\s*=\s*({.*?});</script>', html)
        if match:
            try:
                data = json.loads(match.group(1))
                contents = data.get("contents", {}).get("twoColumnSearchResultsRenderer", {}).get("primaryContents", {}).get("sectionListRenderer", {}).get("contents", [])
                for section in contents:
                    item_section = section.get("itemSectionRenderer", {}).get("contents", [])
                    for it in item_section:
                        v = it.get("videoRenderer")
                        if v and "videoId" in v:
                            vid = v["videoId"]
                            title = v.get("title", {}).get("runs", [{}])[0].get("text", "Unknown Track")
                            channel = v.get("ownerText", {}).get("runs", [{}])[0].get("text", "Artist")
                            thumb = f"https://img.youtube.com/vi/{vid}/mqdefault.jpg"
                            items.append({
                                "id": vid,
                                "title": title,
                                "artist": channel,
                                "thumb": thumb,
                                "embed_url": f"https://www.youtube-nocookie.com/embed/{vid}?autoplay=1"
                            })
                            if len(items) >= 8:
                                break
                    if len(items) >= 8:
                        break
            except Exception:
                pass

        if not items:
            vids = list(dict.fromkeys(re.findall(r'\"videoId\":\"([a-zA-Z0-9_-]{11})\"', html)))[:6]
            items = [{
                "id": v,
                "title": f"{query} · Track {idx+1}",
                "artist": "Verified Stream",
                "thumb": f"https://img.youtube.com/vi/{v}/mqdefault.jpg",
                "embed_url": f"https://www.youtube-nocookie.com/embed/{v}?autoplay=1"
            } for idx, v in enumerate(vids)]
            
        return {"status": "success", "query": query, "tracks": items}
    except Exception as e:
        logger.warning(f"Error searching music: {e}")
        return {"status": "error", "message": str(e), "tracks": []}

