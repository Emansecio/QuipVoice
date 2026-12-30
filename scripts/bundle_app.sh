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

echo "==> Checking & building Quip Voice (Blood release)..."
cd "$ROOT"
blood check
blood build quip_voice.main --release -o "$BIN_OUT"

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
    <string>0.1.0</string>
    <key>CFBundleVersion</key>
    <string>1</string>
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
echo "==> Bundle pronto em: $APP_DIR"
ls -lh "$APP_DIR/Contents/MacOS/quip-voice"
