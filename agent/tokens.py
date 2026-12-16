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
import sys
import time

CHARS_PER_TOKEN = 4

log = logging.getLogger(__name__)

_encoding = None
_encoding_loaded = False
_downloads_noticed = False


def notice_downloads() -> None:
    """Print a line while tiktoken fetches an encoding it has not cached.

    tiktoken caches its encodings in the system temp directory by default
    (``/tmp/data-gym-cache``), which a reboot wipes. The next run then
    re-downloads a few MB through an HTTP request that has **no timeout and
    prints nothing**, so start-up stalls for several seconds (longer on a
    slow link) with no clue why. Wrapping ``tiktoken.load.read_file`` -- the
    single function the cache falls back to on a miss -- makes that visible
    while it happens, on stderr so a ``-p`` answer stays clean.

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
        if "://" not in blobpath:
            return original(blobpath)
        name = blobpath.rsplit("/", 1)[-1].removesuffix(".tiktoken")
        print(
            f"Fetching tiktoken encoding '{name}' (not cached)...",
            file=sys.stderr,
            flush=True,
        )
        started = time.monotonic()
        data = original(blobpath)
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
            # Usually the encoding file could not be fetched (offline).
            # Counts become estimates; say so once rather than per call.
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
