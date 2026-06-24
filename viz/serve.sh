#!/usr/bin/env bash
# serve.sh — open the 3D event display in a browser.
#
# Browsers block fetch() of local files over file:// (CORS), so the viewer's
# auto-load of event_view.json only works over http. This starts a tiny static
# server rooted at the output dir (where event_view.json + viewer.html live, via
# a symlink) and prints the URL.
#
# Usage:   bash serve.sh [port]      (default 8000)
# Then open the printed URL.  Ctrl-C to stop.
set -e
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
OUT="$(cd "${HERE}/../output" && pwd)"
PORT="${1:-8000}"

# expose viewer.html alongside the data so its relative fetch('event_view.json') works
ln -sf "${HERE}/viewer.html" "${OUT}/viewer.html"

echo "Serving ${OUT} at:"
echo
echo "    http://localhost:${PORT}/viewer.html"
echo
echo "(open that in a browser; Ctrl-C to stop)"
cd "${OUT}"
exec python3 -m http.server "${PORT}"
