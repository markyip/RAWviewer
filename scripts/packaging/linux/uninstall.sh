#!/bin/bash
# Uninstall RAWviewer with its caches and logs. Asks first, and asks separately
# before deleting the user's own looks, presets, AI models, people names,
# signature and settings.
set -u

if [ -z "${HOME:-}" ] || [ "${HOME}" = "/" ] || [ ! -d "${HOME}" ]; then
    echo "Could not find your home folder. Nothing was removed."
    exit 1
fi

DATA="${XDG_DATA_HOME:-${HOME}/.local/share}"
CONFIG="${XDG_CONFIG_HOME:-${HOME}/.config}"

echo "Remove RAWviewer from this computer?"
echo "This removes the app, downloaded AI models, thumbnails, the search index and map tiles."
echo "Your photos and their XMP files are not touched. [y/N]"
read -r ans || ans=""
[[ "${ans}" =~ ^[yY] ]] || { echo "Uninstall cancelled. Nothing was removed."; exit 0; }

echo "Also delete your own content? Looks and presets you imported or saved, AI models you added,"
echo "camera profiles, names given to people, your signature picture and your settings."
echo "This cannot be undone. Answer no if you may install RAWviewer again. [y/N]"
read -r ans || ans=""
PERSONAL=0
if [[ "${ans}" =~ ^[yY] ]]; then PERSONAL=1; fi

NOT_REMOVED=()
remove() {
    [ -e "$1" ] || [ -L "$1" ] || return 0
    rm -rf "$1" 2>/dev/null
    if [ -e "$1" ] || [ -L "$1" ]; then NOT_REMOVED+=("$1"); fi
}

pkill -x RAWviewer 2>/dev/null || true
sleep 1

remove "${HOME}/.local/opt/RAWviewer"
# Only our own link: another program may use the name.
case "$(readlink "${HOME}/.local/bin/rawviewer" 2>/dev/null)" in
    "${HOME}/.local/opt/RAWviewer/"*) remove "${HOME}/.local/bin/rawviewer" ;;
esac
remove "${DATA}/applications/rawviewer.desktop"
remove "${DATA}/icons/hicolor/512x512/apps/rawviewer.png"
update-desktop-database "${DATA}/applications" >/dev/null 2>&1 || true

CACHE_DIR="${HOME}/.rawviewer_cache"
if [ "${PERSONAL}" -eq 1 ]; then
    remove "${CACHE_DIR}"
elif [ -d "${CACHE_DIR}" ]; then
    # Names given to people and the signature picture live in the same folder.
    find "${CACHE_DIR}/" -mindepth 1 -maxdepth 1 \
        ! -name 'people_clusters.sqlite3*' ! -name 'export_signature.png' \
        -exec rm -rf {} + 2>/dev/null
    rmdir "${CACHE_DIR}" 2>/dev/null || true
fi
remove "${HOME}/.cache/rawviewer"
remove "${DATA}/RAWviewer/logs"
remove "${TMPDIR:-/tmp}/rawviewer_ai_share"
# A source checkout may have the same name.
if [ ! -e "${HOME}/RAWviewer/.git" ]; then
    remove "${HOME}/RAWviewer/logs"
    rmdir "${HOME}/RAWviewer" 2>/dev/null || true
fi

if [ "${PERSONAL}" -eq 1 ]; then
    remove "${DATA}/RAWviewer"
    remove "${CONFIG}/RAWviewer"
    remove "${HOME}/.rawviewer"
else
    rmdir "${DATA}/RAWviewer" 2>/dev/null || true
fi

if [ "${#NOT_REMOVED[@]}" -gt 0 ]; then
    echo "Some items could not be removed. Quit RAWviewer, then delete these yourself:"
    printf '%s\n' "${NOT_REMOVED[@]}"
    exit 1
fi
if [ "${PERSONAL}" -eq 1 ]; then
    echo "RAWviewer was removed. Your looks, presets and settings were deleted too."
else
    echo "RAWviewer was removed. Your looks, presets and settings were kept."
fi
