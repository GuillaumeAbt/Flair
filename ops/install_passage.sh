#!/bin/sh
# Installs (or reinstalls) the launchd agent that starts a pass every N hours (default 2).
#   sh ops/install_passage.sh            install, every 2 hours
#   sh ops/install_passage.sh 3          install, every 3 hours
#   sh ops/install_passage.sh uninstall  uninstall
# The agent runs ops/passage.sh from this checkout; the checkout must be outside ~/Desktop, ~/Documents and
# ~/Downloads, which macOS forbids to launchd jobs.
set -e
LABEL="com.flair.passage"
ROOT=$(cd "$(dirname "$0")/.." && pwd)
PLIST="$HOME/Library/LaunchAgents/$LABEL.plist"
DOMAIN="gui/$(id -u)"
STATE="$HOME/.local/state/flair"

launchctl bootout "$DOMAIN/$LABEL" 2>/dev/null || true
if [ "${1:-}" = "uninstall" ]; then
    rm -f "$PLIST"
    echo "automatic passes uninstalled"
    exit 0
fi
case "$ROOT/" in
    "$HOME/Desktop/"* | "$HOME/Documents/"* | "$HOME/Downloads/"*)
        echo "$ROOT is in a protected folder: launchd is not allowed to read it." >&2
        echo "Move the project (to ~/projects, for instance) and run this script again." >&2
        exit 1
        ;;
esac

hours="${1:-2}"
mkdir -p "$STATE" "$HOME/Library/LaunchAgents"
cat > "$PLIST" <<EOF
<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0">
<dict>
    <key>Label</key><string>$LABEL</string>
    <key>ProgramArguments</key>
    <array><string>/bin/sh</string><string>$ROOT/ops/passage.sh</string></array>
    <key>WorkingDirectory</key><string>$ROOT</string>
    <key>StartInterval</key><integer>$((hours * 3600))</integer>
    <key>StandardOutPath</key><string>$STATE/launchd.out</string>
    <key>StandardErrorPath</key><string>$STATE/launchd.out</string>
</dict>
</plist>
EOF
launchctl bootstrap "$DOMAIN" "$PLIST"
echo "automatic passes installed ($PLIST), every $hours h; log: $STATE/passages.log"
