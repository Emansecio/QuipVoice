#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
export PATH="$HOME/.blood/bin:$PATH"

APP_DIR="$ROOT/dist/Quip.app"
BIN_OUT="$ROOT/.build/quip-voice"

mkdir -p "$ROOT/.build" "$APP_DIR/Contents/MacOS" "$APP_DIR/Contents/Resources/models"

if [ ! -f "$ROOT/assets/AppIcon.icns" ] || [ "$ROOT/scripts/generate_icon.swift" -nt "$ROOT/assets/AppIcon.icns" ]; then
    echo "==> Generating Quip macOS AppIcon.icns..."
    swift "$ROOT/scripts/generate_icon.swift" "$ROOT/assets/AppIcon.png" "$ROOT/assets/AppIcon.icns"
fi

NO_RELAUNCH="${QUIP_NO_RELAUNCH:-0}"
NO_DOCK="${QUIP_NO_DOCK:-0}"
for arg in "$@"; do
    case "$arg" in
        --no-relaunch) NO_RELAUNCH=1 ;;
        --no-dock) NO_DOCK=1 ;;
    esac
done

echo "==> Checking & building Quip Voice (Blood release, -O3 + ThinLTO)..."
cd "$ROOT"
blood build quip_voice.main --release --opt 3 --lto thin -o "$BIN_OUT"

# Detect live instance state (window open vs closed in menu-bar Accessory mode) and stop cleanly
# BEFORE replacing & re-signing the Mach-O binary on Apple Silicon.
WAS_RUNNING=0
WAS_TRAY=0
OLD_PIDS="$(pgrep -x quip-voice 2>/dev/null || true)"
if [ -n "$OLD_PIDS" ]; then
    WAS_RUNNING=1
    APP_TYPE="$(lsappinfo info -only ApplicationType "Quip" 2>/dev/null || true)"
    if printf '%s' "$APP_TYPE" | grep -q 'UIElement'; then
        WAS_TRAY=1
    elif ps -o command= -p $OLD_PIDS 2>/dev/null | grep -q -- '--tray'; then
        WAS_TRAY=1
    fi
    echo "==> Stopping running Quip instance (tray=$WAS_TRAY) before updating bundle..."
    kill $OLD_PIDS 2>/dev/null || true
    for _ in 1 2 3 4 5 6 7 8 9 10; do
        pgrep -x quip-voice >/dev/null 2>&1 || break
        sleep 0.15
    done
fi

cp "$BIN_OUT" "$APP_DIR/Contents/MacOS/quip-voice"
chmod +x "$APP_DIR/Contents/MacOS/quip-voice"
cp "$ROOT/assets/models/"*.gz "$APP_DIR/Contents/Resources/models/"
cp "$ROOT/assets/AppIcon.icns" "$APP_DIR/Contents/Resources/AppIcon.icns"

cat > "$APP_DIR/Contents/Info.plist" <<'PLIST'
<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0">
<dict>
    <key>CFBundleDevelopmentRegion</key>
    <string>pt_BR</string>
    <key>CFBundleDisplayName</key>
    <string>Quip</string>
    <key>CFBundleExecutable</key>
    <string>quip-voice</string>
    <key>CFBundleIconFile</key>
    <string>AppIcon</string>
    <key>CFBundleIdentifier</key>
    <string>io.emansec.quipvoice</string>
    <key>CFBundleInfoDictionaryVersion</key>
    <string>6.0</string>
    <key>CFBundleName</key>
    <string>Quip</string>
    <key>CFBundlePackageType</key>
    <string>APPL</string>
    <key>CFBundleShortVersionString</key>
    <string>0.2.3</string>
    <key>CFBundleVersion</key>
    <string>5</string>
    <key>LSMinimumSystemVersion</key>
    <string>15.0</string>
    <key>NSHighResolutionCapable</key>
    <true/>
    <key>NSMicrophoneUsageDescription</key>
    <string>O Quip precisa acessar o microfone para transcrever sua voz localmente com o TinyASR.</string>
</dict>
</plist>
PLIST

# Sign with a stable Keychain identity so macOS TCC preserves Microphone, Accessibility,
# and Input Monitoring across rebuilds instead of invalidating ad-hoc CDHash every time.
SIGN_ID="${QUIP_SIGN_IDENTITY:-}"
if [ -z "$SIGN_ID" ]; then
    SIGN_ID="$(security find-identity -v -p codesigning 2>/dev/null | sed -n 's/.*"\([^"]*\)".*/\1/p' | head -n 1 || true)"
fi
if [ -n "$SIGN_ID" ]; then
    echo "==> Signing with stable Keychain identity: $SIGN_ID"
    codesign --force --deep --sign "$SIGN_ID" --identifier "io.emansec.quipvoice" "$APP_DIR"
else
    echo "==> Warning: no Keychain codesigning identity found; falling back to ad-hoc."
    codesign --force --deep --sign - --identifier "io.emansec.quipvoice" "$APP_DIR"
fi

codesign -dv --verbose=2 "$APP_DIR" 2>&1 | grep -E 'Identifier=|Authority=|Signature=|CDHash=' || true
# Refresh LaunchServices & Finder icon metadata cache so macOS drops any stale blank icon.
touch "$APP_DIR" "$APP_DIR/Contents/Info.plist"
/System/Library/Frameworks/CoreServices.framework/Frameworks/LaunchServices.framework/Support/lsregister -f "$APP_DIR" >/dev/null 2>&1 || true

# Ensure Quip.app is pinned in the macOS Dock automatically (idempotent: no duplicates on rebuilds).
if [ "$NO_DOCK" != "1" ]; then
    if ! defaults read com.apple.dock persistent-apps 2>/dev/null | grep -Fq "$APP_DIR"; then
        echo "==> Pinning Quip.app to macOS Dock..."
        defaults write com.apple.dock persistent-apps -array-add \
            "<dict><key>tile-data</key><dict><key>file-data</key><dict><key>_CFURLString</key><string>file://$APP_DIR/</string><key>_CFURLStringType</key><integer>15</integer></dict></dict></dict>"
        killall Dock >/dev/null 2>&1 || true
    fi
fi

echo "==> Bundle pronto em: $APP_DIR"
ls -lh "$APP_DIR/Contents/MacOS/quip-voice"

if [ "$NO_RELAUNCH" != "1" ]; then
    if [ "$WAS_RUNNING" = "1" ] && [ "$WAS_TRAY" = "1" ]; then
        echo "==> Relaunching Quip in menu-bar standby mode (--tray)..."
        open -a "$APP_DIR" --args --tray
    else
        echo "==> Launching updated Quip.app..."
        open "$APP_DIR"
    fi
fi
