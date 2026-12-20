#!/bin/sh
# Builds report.pdf from report.md: pandoc (HTML) then a headless Chromium browser (PDF).
set -e
cd "$(dirname "$0")"
pandoc report.md --columns=400 -s --css style.css --embed-resources --resource-path=. -o report.html
BROWSER="${BROWSER:-/Applications/Microsoft Edge.app/Contents/MacOS/Microsoft Edge}"
"$BROWSER" --headless --disable-gpu --no-pdf-header-footer --print-to-pdf="$PWD/report.pdf" "file://$PWD/report.html" 2>/dev/null
echo "wrote report.pdf"
