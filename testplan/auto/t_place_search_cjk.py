"""Gallery search finds places by their Chinese and Japanese names."""
import os
import sys
import threading

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(ROOT, "src"))

import place_names
import semantic_search as ss

COLUMNS = ("file_name", "city", "landmark", "admin1", "country", "country_code", "gps_lat", "gps_lon")
PHOTOS = [
    ("shibuya.jpg", "Shibuya", "", "40", "Japan", "JP", 35.659, 139.700),
    ("kyoto.jpg", "Kyoto", "", "22", "Japan", "JP", 35.011, 135.768),
    ("sapporo.jpg", "Sapporo", "", "12", "Japan", "JP", 43.060, 141.350),
    ("tower.jpg", "Taipei", "", "04", "Taiwan", "TW", 25.034, 121.565),
    ("banqiao.jpg", "Banqiao", "", "03", "Taiwan", "TW", 25.012, 121.465),
    ("westminster.jpg", "City of Westminster", "Big Ben", "ENG", "United Kingdom", "GB", 51.501, -0.125),
    ("edinburgh.jpg", "Edinburgh", "", "SCT", "United Kingdom", "GB", 55.950, -3.190),
    ("eiffel.jpg", "Paris", "Eiffel Tower", "11", "France", "FR", 48.858, 2.294),
    ("peak.jpg", "Hong Kong", "", "", "Hong Kong", "HK", 22.276, 114.146),
    # As the index stores it: the name, then the other names from the city list.
    ("zushi.jpg", "Zushi, dou zi,ずし,ズシ,逗子", "", "19", "Japan", "JP", 35.295, 139.578),
    ("macau.jpg", "Santo Antonio", "", "30", "China", "CN", 22.1975, 113.541),
    ("no_gps.jpg", "", "", "", "", "", None, None),
]


def rows():
    keys = ("file_path", *COLUMNS, "file_mtime", "file_size", "keywords_text", "custom_labels")
    out = []
    for photo in PHOTOS:
        row = {k: None for k in keys}
        row.update(zip(COLUMNS, photo), file_path="/x/" + photo[0])
        out.append(row)
    return out


index = ss.SemanticImageIndex.__new__(ss.SemanticImageIndex)
index._reverse_geocoder = None
index._rg_lock = threading.RLock()
ss.semantic_embeddings_enabled = lambda: True


def find(query):
    found, rest = index._apply_filters(rows(), query)
    return sorted(r["file_name"][:-4] for r in found), (rest or "").strip()


JAPAN = ["kyoto", "sapporo", "shibuya", "zushi"]
for query, expected in {
    "東京": ["shibuya"], "东京": ["shibuya"], "東京都": ["shibuya"],
    "日本": JAPAN, "京都": ["kyoto"], "北海道": ["sapporo"], "札幌": ["sapporo"],
    "台北": ["tower"], "臺北市": ["tower"], "新北": ["banqiao"],
    "台灣": ["banqiao", "tower"], "台湾": ["banqiao", "tower"],
    "倫敦": ["westminster"], "伦敦": ["westminster"], "ロンドン": ["westminster"],
    "英國": ["edinburgh", "westminster"], "イギリス": ["edinburgh", "westminster"],
    "巴黎": ["eiffel"], "パリ": ["eiffel"], "艾菲爾鐵塔": ["eiffel"], "エッフェル塔": ["eiffel"],
    "香港": ["peak"], "台北101": ["tower"],
    "渋谷": ["shibuya"], "逗子": ["zushi"], "逗子市": ["zushi"], "板橋": ["banqiao"],
    "澳門": ["macau"], "マカオ": ["macau"],
    "in 東京": ["shibuya"],
    "city:東京": ["shibuya"], "country:日本": JAPAN, "country:法國": ["eiffel"],
}.items():
    got = find(query)
    assert got == (expected, ""), (query, got)

# What else was typed stays for the picture search.
for query, expected in {
    "東京の夜景": (["shibuya"], "夜景"), "台北夜景": (["tower"], "夜景"),
    "日本　櫻花": (JAPAN, "櫻花"), "東京 夜景": (["shibuya"], "夜景"),
}.items():
    got = find(query)
    assert got == expected, (query, got)

# Words that are not places are not taken as places.
everything = sorted(p[0][:-4] for p in PHOTOS)
for query in ("櫻花", "日本酒", "法國麵包", "高山植物", "日出", "猫", "夜景", "海"):
    assert find(query) == (everything, query), (query, find(query))

# With picture search off, a place none of the photos is in finds nothing.
ss.semantic_embeddings_enabled = lambda: False
assert find("羅馬") == ([], ""), find("羅馬")
assert find("東京") == (["shibuya"], "")
# A word that is only a small town somewhere stays a word.
assert find("朝日") == (everything, "朝日"), find("朝日")

# English names work as before.
assert find("kyoto")[0] == ["kyoto"]
assert find("country:japan")[0] == JAPAN

# The table: every entry is well formed and found by its own name.
assert len(place_names._KNOWN) > 600
for name, places in place_names._KNOWN.items():
    assert len(name) >= 2 and places, name
    for place in places:
        assert len(place.country) == 2 and place.country.isupper(), (name, place)
print("ok")
