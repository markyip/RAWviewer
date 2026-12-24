"""Write src/place_names.py's tables as the file the Android and iPad apps read.

    python scripts/export_place_names.py ../rawviewer-android/app/src/main/assets/cjk_places.txt
"""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
import place_names as p

SECTIONS = (
    ("same", p._SAME_CHARACTER),
    ("countries", p._COUNTRIES),
    ("regions", p._REGIONS),
    ("spots", p._SPOTS),
    ("whole", " ".join(sorted(p._WHOLE_ONLY))),
    ("nottowns", " ".join(sorted(p._NOT_TOWNS))),
)
text = "".join(f"#{name}\n{table.strip()}\n" for name, table in SECTIONS)
for path in sys.argv[1:]:
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        f.write(text)
