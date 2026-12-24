"""Left/Right follow the order the gallery shows, also right after re-sorting."""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "src"))
os.environ["RAWVIEWER_NAV_COALESCE_MS"] = "0"

from main import RAWImageViewer as V

FAILURES = []


def check(name, ok, detail=""):
    print(f"{'PASS' if ok else 'FAIL'}  {name}{('  ' + str(detail)) if detail else ''}")
    if not ok:
        FAILURES.append(name)


A, B, C, D, E = (f"/photos/{n}.NEF" for n in "abcde")


class Host:
    """The parts of the window that sorting and arrow keys touch."""

    view_mode = "single"
    current_folder = "/photos"
    _gallery_bookmark_filter_active = False
    _gallery_rating_filter_min = 0
    _semantic_search_backup_files = None
    _semantic_search_result_paths = None
    _semantic_search_corpus_files = None
    _last_semantic_query = ""

    def __init__(self, files, current):
        self.image_files = list(files)
        self.current_file_path = current
        self.current_file_index = self.image_files.index(current)
        self.ratings = {}
        self.resorts = 0

    def press(self, delta):
        self._schedule_coalesced_navigation(delta)
        return os.path.basename(self.current_file_path)[0]

    def _go(self, step):
        self.current_file_index = (self.current_file_index + step) % len(self.image_files)
        self.current_file_path = self.image_files[self.current_file_index]

    def navigate_to_next_image(self):
        self._go(1)

    def navigate_to_previous_image(self):
        self._go(-1)

    def _gallery_path_rating(self, p):
        return self.ratings.get(p, 0)

    def can_navigate(self):
        return True

    def resort_current_folder(self):
        self.resorts += 1

    def get_sort_preference(self):
        return True

    def _nothing(self, *a, **k):
        return None

    _capture_nav_zoom_state_before_load = _bump_gallery_rating_presence_epoch = _nothing
    update_status_bar = _sync_gallery_to_folder_files = _refresh_image_counter = _nothing
    _sync_filmstrip_to_folder = _rebuild_burst_groups = _nothing


for name in (
    "_schedule_coalesced_navigation", "_flush_coalesced_navigation", "_apply_folder_resort",
    "_apply_folder_sort_refinement", "_is_semantic_search_filter_active", "_navigation_files",
    "_filter_paths_to_min_rating", "_navigation_steps_for_filter", "_reorder_photo_lists",
):
    if hasattr(V, name):
        setattr(Host, name, getattr(V, name))


def resort(host, before, result, in_gallery=True):
    host._folder_resort_generation = 1
    host._folder_resort_context = {
        "token": 1, "current_file": before, "old_index": 0, "in_gallery": in_gallery, "anchor_file": None,
    }
    host._apply_folder_resort(1, list(result), {})


# 1. A photo opened while the sort was still running stays the current one.
h = Host([A, B, C, D, E], A)
h.current_file_path, h.current_file_index = C, 2
resort(h, A, [E, D, C, B, A])
check("the opened photo stays open", h.current_file_path == C, h.current_file_path)
check("Right goes to the photo shown after it", h.press(1) == "b", h.current_file_path)
check("Left goes back", h.press(-1) == "c", h.current_file_path)

# 2. With a search on, its results are re-sorted too, and so is what comes back after it.
h = Host([A, C, E], C)
h._last_semantic_query = "nikon"
h._semantic_search_backup_files = [A, B, C, D, E]
h._semantic_search_corpus_files = [A, B, C, D, E]
h._semantic_search_result_paths = [A, C, E]
resort(h, C, [E, D, C, B, A])
check("the search keeps only its results", h.image_files == [E, C, A], h.image_files)
check("the result list has the new order", h._semantic_search_result_paths == [E, C, A])
check("so has the folder behind it", h._semantic_search_corpus_files == [E, D, C, B, A]
      and h._semantic_search_backup_files == [E, D, C, B, A])
check("Right follows the new order", h.press(1) == "a", h.current_file_path)

# 3. A photo removed while the sort ran does not come back, a new one is kept.
h = Host([A, B, D], A)
resort(h, A, [C, B, A])
check("removed stays removed, new stays", h.image_files == [B, A, D], h.image_files)

# 4. With a star filter on, the arrows skip what the gallery hides.
h = Host([A, B, C, D, E], A)
h._gallery_rating_filter_min = 3
h.ratings = {A: 3, D: 5}
check("Right skips hidden photos", h.press(1) == "d", h.current_file_path)
check("Right wraps to the first shown", h.press(1) == "a", h.current_file_path)
check("Left wraps to the last shown", h.press(-1) == "d", h.current_file_path)
h.ratings = {A: 3, C: 1, E: 3}
h.current_file_path, h.current_file_index = C, 2
check("from a photo that just left the filter", h.press(1) == "e", h.current_file_path)
h.ratings = {C: 5}
h.current_file_path, h.current_file_index = C, 2
check("the only photo shown stays", h.press(1) == "c", h.current_file_path)

# 5. The folder's own capture-time sort, begun before the order was changed, does not win.
h = Host([A, B, C], B)
h._folder_load_generation = 1
h._folder_sort_refinement_newest = False
h._apply_folder_sort_refinement(1, [A, B, C], {})
check("a sort with the old setting is done again", h.resorts == 1)

print(f"\n{len(FAILURES)} failure(s)")
sys.exit(1 if FAILURES else 0)
