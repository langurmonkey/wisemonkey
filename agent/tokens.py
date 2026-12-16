"""Token counting for chat memory accounting.

Uses tiktoken (already a dependency of the vector store) for exact counts
with the OpenAI o200k encoding, which is a good approximation for
OpenAI-compatible endpoints and Claude-family models alike (within a few
percent for English and code). Falls back to a chars/4 estimate when
tiktoken is unavailable, so the agent still works in minimal installs.
"""

from __future__ import annotations

# Chars-per-token used by the fallback estimate and for legacy config
# conversion (agent.max_chat_history was defined in characters).
import logging
import os
import sys
import time
from pathlib import Path

from xdg_base_dirs import xdg_cache_home

CHARS_PER_TOKEN = 4

# Bound on the download of a tiktoken encoding. tiktoken's own request has
# no timeout, so a stalled link would hang start-up indefinitely; this turns
# it into an exception the caller degrades from (chars/4 estimate).
FETCH_TIMEOUT = 10

log = logging.getLogger(__name__)

_encoding = None
_encoding_loaded = False
_downloads_noticed = False


def cache_dir() -> Path:
    """Where tiktoken encodings are cached (persistent, not /tmp)."""
    env = os.environ.get("TIKTOKEN_CACHE_DIR")
    if env:
        return Path(env)
    return xdg_cache_home() / "wisemonkey" / "tiktoken"


def configure_cache_dir() -> Path:
    """Point tiktoken at a persistent cache under the XDG cache directory.

    tiktoken defaults to ``/tmp/data-gym-cache``, which a reboot wipes; the
    next start then re-downloads several MB. Setting ``TIKTOKEN_CACHE_DIR``
    before any tiktoken import keeps the encodings across reboots. An
    already-set variable (the container image sets one) wins.
    """
    path = cache_dir()
    os.environ.setdefault("TIKTOKEN_CACHE_DIR", str(path))
    try:
        path.mkdir(parents=True, exist_ok=True)
    except OSError:
        pass
    return path


# Configure at import time: tiktoken is only imported lazily (in
# ``load_encoding``/``notice_downloads``), so this always precedes it.
configure_cache_dir()


def notice_downloads() -> None:
    """Print a line while tiktoken fetches an encoding it has not cached.

    tiktoken caches its encodings in the system temp directory by default
    (``/tmp/data-gym-cache``), which a reboot wipes. The next run then
    re-downloads a few MB through an HTTP request that has **no timeout and
    prints nothing**, so start-up stalls for several seconds (longer on a
    slow link) with no clue why. Replacing ``tiktoken.load.read_file`` -- the
    single function the cache falls back to on a miss -- makes that visible
    while it happens, on stderr so a ``-p`` answer stays clean, and gives the
    fetch a timeout so a stalled link cannot hang start-up forever.

    Installed once per process; safe to call before every ``get_encoding()``.
    """
    global _downloads_noticed
    if _downloads_noticed:
        return
    try:
        import tiktoken.load as tl
        original = tl.read_file
    except (ImportError, AttributeError):
        return
    _downloads_noticed = True

    def read_file(blobpath: str) -> bytes:
        if not blobpath.startswith(("http://", "https://")):
            return original(blobpath)
        name = blobpath.rsplit("/", 1)[-1].removesuffix(".tiktoken")
        print(
            f"Fetching tiktoken encoding '{name}' (not cached)...",
            file=sys.stderr,
            flush=True,
        )
        started = time.monotonic()
        # Fetch with a timeout: tiktoken's own request has none, so a
        # stalled link would hang start-up. On timeout this raises, and the
        # caller (``_get_encoding``) falls back to the chars/4 estimate.
        import requests

        resp = requests.get(blobpath, timeout=FETCH_TIMEOUT)
        resp.raise_for_status()
        data = resp.content
        print(
            f"  got '{name}' ({len(data) / 1e6:.1f} MB in "
            f"{time.monotonic() - started:.1f}s)",
            file=sys.stderr,
            flush=True,
        )
        return data

    setattr(tl, "read_file", read_file)


def load_encoding(name: str):
    """``tiktoken.get_encoding(name)``, announcing any download it needs."""
    import tiktoken

    configure_cache_dir()
    notice_downloads()
    return tiktoken.get_encoding(name)


def _get_encoding():
    """Load and cache the tiktoken encoding (None if unavailable)."""
    global _encoding, _encoding_loaded
    if not _encoding_loaded:
        _encoding_loaded = True
        try:
            _encoding = load_encoding("o200k_base")
        except ImportError:
            _encoding = None
        except Exception:
            # Usually the encoding file could not be fetched (offline, or the
            # download timed out). Counts become estimates; say so once.
            log.warning("tiktoken encoding unavailable; using chars/4 estimate", exc_info=True)
            _encoding = None
    return _encoding


def count_tokens(text: str) -> int:
    """Count tokens in text, exactly if tiktoken is available.

    Falls back to the chars/4 estimate otherwise. Empty/None input costs 0.
    """
    if not text:
        return 0
    enc = _get_encoding()
    if enc is not None:
        try:
            return len(enc.encode(text, disallowed_special=()))
        except (ValueError, TypeError):
            # Only encode() failures on odd input fall back; anything else
            # is a bug and propagates.
            pass
    return max(1, len(text) // CHARS_PER_TOKEN)
