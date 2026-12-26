#!/bin/bash
# Install RAWviewer for the current user. Needs no administrator password.
#   bash install.sh
set -eu

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
if [ -z "${HOME:-}" ] || [ "${HOME}" = "/" ] || [ ! -d "${HOME}" ]; then
    echo "Could not find your home folder. Nothing was installed."
    exit 1
fi
case "${HOME}" in
    *[\"\`\$\\%]*)
        echo "Your home folder's name has a character that application menus cannot use."
        echo "You can still start RAWviewer/RAWviewer from this folder."
        exit 1 ;;
esac
if [ ! -x "${HERE}/RAWviewer/RAWviewer" ]; then
    echo "The RAWviewer folder is missing next to this script. Unpack the whole archive, then try again."
    exit 1
fi

DATA="${XDG_DATA_HOME:-${HOME}/.local/share}"
APP="${HOME}/.local/opt/RAWviewer"
mkdir -p "${HOME}/.local/opt" "${HOME}/.local/bin" "${DATA}/applications" "${DATA}/icons/hicolor/512x512/apps"

# Copy first, then swap, so a full disk leaves the old version working.
rm -rf "${APP}.new"
cp -a "${HERE}/RAWviewer" "${APP}.new"
cp "${HERE}/uninstall.sh" "${APP}.new/uninstall.sh"
rm -rf "${APP}"
mv "${APP}.new" "${APP}"
ln -sf "${APP}/RAWviewer" "${HOME}/.local/bin/rawviewer"

EXEC="${APP}/RAWviewer"
while IFS= read -r line; do
    if [ "${line}" = "Exec=@EXEC@ %f" ]; then line="Exec=\"${EXEC}\" %f"; fi
    printf '%s\n' "${line}"
done < "${HERE}/rawviewer.desktop" > "${DATA}/applications/rawviewer.desktop"
cp "${HERE}/rawviewer.png" "${DATA}/icons/hicolor/512x512/apps/rawviewer.png"
update-desktop-database "${DATA}/applications" >/dev/null 2>&1 || true
gtk-update-icon-cache -q -t "${DATA}/icons/hicolor" >/dev/null 2>&1 || true

echo "RAWviewer is installed. Open it from your applications menu."
echo "To remove it:  bash ~/.local/opt/RAWviewer/uninstall.sh"
