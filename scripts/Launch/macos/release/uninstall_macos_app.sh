#!/bin/bash
# Uninstall RAWviewer.app / RAWviewer_Lite.app with its caches and logs.
# Asks first, and asks separately before deleting the user's own looks, presets,
# AI models, people names, signature and settings.
# End users: open Terminal in the extracted zip folder and run: bash uninstall_macos_app.sh
# Or double-click "Uninstall RAWviewer.command"

set -u

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]:-$0}")" && pwd)"

# Every path below is built from HOME.
if [ -z "${HOME:-}" ] || [ "${HOME}" = "/" ] || [ ! -d "${HOME}" ]; then
    echo "Could not find your home folder. Nothing was removed."
    exit 1
fi

# Allow running from quarantined folders
xattr -cr "${SCRIPT_DIR}" 2>/dev/null || true

confirm_uninstall() {
    if command -v osascript >/dev/null 2>&1; then
        osascript >/dev/null <<'EOF'
display dialog "Remove RAWviewer from this Mac?

This removes the app, downloaded AI models, thumbnails, the search index and map tiles. Your photos and their XMP files are not touched." with title "RAWviewer Uninstaller" buttons {"Cancel", "Uninstall"} default button "Uninstall" cancel button "Cancel" with icon caution
EOF
        return $?
    fi
    echo "Remove RAWviewer from this Mac? Your photos are not touched. [y/N]"
    read -r ans
    [[ "${ans}" =~ ^[yY] ]]
}

# Succeeds only for a clear yes; anything else keeps the files.
confirm_delete_personal() {
    if command -v osascript >/dev/null 2>&1; then
        local answer
        answer="$(osascript <<'EOF'
display dialog "Also delete your own content?

Looks and presets you imported or saved, AI models you added, camera profiles, names given to people, your signature picture and your settings. This cannot be undone.

Choose Keep if you may install RAWviewer again." with title "RAWviewer Uninstaller" buttons {"Delete", "Keep"} default button "Keep" with icon caution
EOF
)" || return 1
        [ "${answer}" = "button returned:Delete" ]
        return $?
    fi
    echo "Also delete your looks, presets, own AI models, people names, signature and settings? [y/N]"
    read -r ans
    [[ "${ans}" =~ ^[yY] ]]
}

show_message() {
    echo "$1"
    if command -v osascript >/dev/null 2>&1; then
        osascript - "$1" >/dev/null 2>&1 <<'EOF' || true
on run argv
    display dialog (item 1 of argv) with title "RAWviewer Uninstaller" buttons {"OK"} default button "OK" with icon note
end run
EOF
    fi
}

NOT_REMOVED=()
remove() {
    [ -e "$1" ] || [ -L "$1" ] || return 0
    rm -rf "$1" 2>/dev/null
    if [ -e "$1" ] || [ -L "$1" ]; then
        NOT_REMOVED+=("$1")
        return 1
    fi
}

confirm_uninstall || { echo "Uninstall cancelled. Nothing was removed."; exit 0; }
PERSONAL=0
if confirm_delete_personal; then PERSONAL=1; fi

echo "Closing RAWviewer if running..."
killall RAWviewer 2>/dev/null || true
killall RAWviewer_Lite 2>/dev/null || true
sleep 1

echo "Removing the app..."
APPS_REMOVED=0
for folder in "/Applications" "${HOME}/Applications"; do
    for name in RAWviewer.app RAWviewer_Lite.app; do
        [ -d "${folder}/${name}" ] || continue
        if remove "${folder}/${name}"; then APPS_REMOVED=$((APPS_REMOVED + 1)); fi
    done
done

echo "Removing thumbnails, search index and downloaded models..."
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
# Search models left by the Hugging Face downloader of older versions
remove "${HOME}/.cache/huggingface/hub/models--plhery--mobileclip2-onnx"
remove "${HOME}/.cache/huggingface/hub/models--apple--coreml-mobileclip"

echo "Removing map tiles, logs and temporary files..."
SUPPORT_DIR="${HOME}/Library/Application Support/RAWviewer"
remove "${HOME}/Library/Caches/RAWviewer"
remove "${HOME}/Library/Logs/RAWviewer"
remove "${SUPPORT_DIR}/logs"
for id in com.markyip.rawviewer com.markyip.rawviewer.lite; do
    remove "${HOME}/Library/Caches/${id}"
    remove "${HOME}/Library/HTTPStorages/${id}"
    remove "${HOME}/Library/Saved Application State/${id}.savedState"
done
remove "${TMPDIR:-/tmp}/rawviewer_ai_share"
# A source checkout may have the same name.
if [ ! -e "${HOME}/RAWviewer/.git" ]; then
    remove "${HOME}/RAWviewer/logs"
    rmdir "${HOME}/RAWviewer" 2>/dev/null || true
fi

if [ "${PERSONAL}" -eq 1 ]; then
    echo "Removing looks, presets, own models and settings..."
    remove "${SUPPORT_DIR}"
    remove "${HOME}/.rawviewer"
    for domain in com.rawviewer.RAWviewer com.RAWviewer.RAWviewer RAWviewer \
        com.markyip.rawviewer com.markyip.rawviewer.lite; do
        defaults delete "${domain}" >/dev/null 2>&1 || true
        remove "${HOME}/Library/Preferences/${domain}.plist"
    done
else
    rmdir "${SUPPORT_DIR}" 2>/dev/null || true
fi

if [ "${#NOT_REMOVED[@]}" -gt 0 ]; then
    show_message "Some items could not be removed. Quit RAWviewer, then move these to the Trash in Finder:

$(printf '%s\n' "${NOT_REMOVED[@]}")"
    exit 1
fi
MESSAGE="RAWviewer has been removed."
if [ "${APPS_REMOVED}" -eq 0 ]; then
    MESSAGE="RAWviewer was not in the Applications folder. Its caches and logs were removed."
fi
if [ "${PERSONAL}" -eq 1 ]; then
    MESSAGE="${MESSAGE} Your looks, presets and settings were deleted too."
else
    MESSAGE="${MESSAGE} Your looks, presets and settings were kept."
fi
show_message "${MESSAGE}"
