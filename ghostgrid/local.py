"""Where things are on this machine. Asked in this order: the environment (``GHOSTGRID_DATA``, ``GHOSTGRID_FILMS`` ...), ``local.json`` beside the README
(not in the repository; ``local.example.json`` shows it), a default. ``python3 -m ghostgrid.local films`` prints one of them for a shell script."""
import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DEFAULT = dict(data=str(ROOT / "work"),            # everything large: videos, maps, pictures, the timing feed's files
               films=None,                          # finished films; <data>/films
               assetto_corsa="assettocorsa",        # the installed game: only read
               game=None,                           # our own copy of it, which films; <data>/ac
               steam_user="",                       # whose Steam is logged in, if it is another account (sudo without a password)
               steam=str(Path.home() / ".local/share/Steam"),
               proton="compatibilitytools.d/GE-Proton9-20/proton",         # inside the Steam folder
               display=":0")


def get(key):
    f = ROOT / "local.json"
    v = os.environ.get(f"GHOSTGRID_{key.upper()}") or (json.loads(f.read_text()).get(key) if f.exists() else None) or DEFAULT[key]
    return v if v is not None else str(Path(get("data")) / dict(films="films", game="ac")[key])


def path(key):
    return Path(get(key))


if __name__ == "__main__":
    print(get(sys.argv[1]))
