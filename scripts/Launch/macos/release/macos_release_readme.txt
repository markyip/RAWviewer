RAWviewer for macOS — START HERE
================================

Requires macOS 15 Sequoia or newer.

INSTALL
-------

1. Extract this zip.

2. Open **Terminal** (Applications → Utilities → Terminal).

3. Go to this folder — type `cd ` (with a space), drag this folder
   onto Terminal, press Return.

4. Run:

   bash install_macos_app.sh

5. Click **Install**, then **Open** in the dialogs.

After that, open RAWviewer from **Applications** like any other app.


CLEAR CACHE (keep the app — recommended after upgrades)
-------------------------------------------------------

Use this when thumbnails, search, or gallery feel wrong/slow after an
upgrade. It does **not** delete your photos, XMP sidecars, or the app
in Applications.

What it removes:
  • Thumbnails, the search index and downloaded search models (these
    download again when needed)
  • App logs, map tiles and all preferences

What it keeps:
  • Your looks (LUTs), presets, names given to people and the export
    signature picture

Steps:

1. Quit RAWviewer if it is open.

2. Easiest: double-click **Clear Cache.command**
   (if macOS blocks it: right-click → Open → Open).

   Or in Terminal (from this extracted folder):

   bash clear_macos_cache.sh

3. Open RAWviewer again from Applications. The first folder open may
   rebuild thumbnails — that is normal.


UNINSTALL
---------

Dragging RAWviewer to the Trash alone is **not** enough — cache and
preferences stay on your Mac. Use the uninstall script below.

What it removes:
  • RAWviewer.app / RAWviewer_Lite.app from Applications
  • Thumbnails, the search index, downloaded AI models, map tiles and logs

It then asks whether to delete your own content too (the answer is Keep
unless you choose Delete):
  • Looks (LUTs) and presets you imported or saved
  • AI models you added and saved camera profiles
  • Names given to people and the export signature picture
  • Your settings

Keep this extracted folder (or re-download the zip from GitHub Releases)
so you can uninstall later.

Steps:

1. Quit RAWviewer if it is open.

2. Easiest: double-click **Uninstall RAWviewer.command**
   (if macOS blocks it: right-click → Open → Open).

   Or in Terminal (from this extracted folder):

   bash uninstall_macos_app.sh

3. Click **Uninstall**, then **Keep** or **Delete** for your own content.

4. A message says what was removed, and names anything that could not be.
   Your photo files are never deleted.

Optional: if you already dragged the app to Trash, still run the
uninstall script once to clear leftover caches.


CLEAR CACHE vs UNINSTALL
------------------------

  Clear Cache     Keep app, looks and presets; wipe cache and preferences
  Uninstall       Remove app and cache; you choose about looks, presets
                  and preferences


SEARCHING PHOTOS BY WHAT THEY SHOW (first use)
----------------------------------------------

The first time you use gallery search, RAWviewer asks to download the AI
model it needs (~150 MB, once, needs internet). After that, searching works
offline and your photos stay on your Mac.


RUN FROM THIS FOLDER (no Applications copy)
-------------------------------------------

  bash remove_macos_quarantine.sh


More help: https://github.com/markyip/RAWviewer
