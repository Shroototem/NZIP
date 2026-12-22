#!/usr/bin/env bash
# Installs nzip for this user (no root needed) and opens .nz archives with it when they are
# double-clicked in a file manager.
#   scripts/install-linux.sh [nzip]     the program to install (default: target/release/nzip)
#   scripts/install-linux.sh --remove   takes everything it installed away again
set -euo pipefail
BIN="${XDG_BIN_HOME:-$HOME/.local/bin}/nzip"
DATA="${XDG_DATA_HOME:-$HOME/.local/share}"
APP="$DATA/applications/nzip.desktop"
MIME="$DATA/mime/packages/nzip.xml"

refresh() {
    # (without these tools the desktop finds the files at its next start)
    if [ -d "$DATA/mime/packages" ] && command -v update-mime-database >/dev/null; then update-mime-database "$DATA/mime"; fi
    if command -v update-desktop-database >/dev/null; then update-desktop-database -q "$DATA/applications" || true; fi
}

if [ "${1:-}" = --remove ]; then
    rm -f -- "$BIN" "$APP" "$MIME"
    refresh
    echo "removed nzip"
    exit
fi

FROM="${1:-$(dirname "$0")/../target/release/nzip}"
[ -f "$FROM" ] || { echo "no program at $FROM: build it first (cargo build --release)" >&2; exit 1; }
mkdir -p "$(dirname "$BIN")" "$(dirname "$APP")" "$(dirname "$MIME")"
install -m 755 -- "$FROM" "$BIN"
cat > "$APP" <<END
[Desktop Entry]
Type=Application
Name=nzip
Comment=Open and make .nz archives
Exec="$BIN" %f
Icon=package-x-generic
Terminal=false
Categories=Utility;Archiving;Compression;
MimeType=application/x-nzip;
END
cat > "$MIME" <<'END'
<?xml version="1.0" encoding="UTF-8"?>
<mime-info xmlns="http://www.freedesktop.org/standards/shared-mime-info">
  <mime-type type="application/x-nzip">
    <comment>nzip archive</comment>
    <generic-icon name="package-x-generic"/>
    <magic priority="60"><match type="string" offset="0" value="NZIP"/></magic>
    <glob pattern="*.nz"/>
  </mime-type>
</mime-info>
END
refresh
echo "installed $BIN; .nz files open with it"
case ":$PATH:" in *":$(dirname "$BIN"):"*) ;; *) echo "(to type just nzip in a terminal, add $(dirname "$BIN") to PATH)" ;; esac
