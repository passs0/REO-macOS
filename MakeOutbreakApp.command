#!/bin/zsh
set -eu

DIR="$(cd "$(dirname "$0")" && pwd)"
cd "$DIR"

# Ensure Homebrew tools are in PATH
if [[ -f "/opt/homebrew/bin/brew" ]]; then
    eval "$(/opt/homebrew/bin/brew shellenv)"
elif [[ -f "/usr/local/bin/brew" ]]; then
    eval "$(/usr/local/bin/brew shellenv)"
fi

APP_DIR="$DIR/build-macos/Outbreak Compiler.app"
APP_BIN="$APP_DIR/Contents/MacOS/OutbreakCompiler"
SWIFT_SRC="$DIR/tools/macos/OutbreakCompilerApp.swift"

if [[ ! -x "$APP_BIN" || "$SWIFT_SRC" -nt "$APP_BIN" ]]; then
    echo "Building native Swift Outbreak Compiler..."
    mkdir -p "$APP_DIR/Contents/MacOS" "$APP_DIR/Contents/Resources"
    swiftc -parse-as-library -Osize -Xlinker -dead_strip -target arm64-apple-macosx14.0 \
        -framework SwiftUI -framework AppKit -framework CryptoKit -framework UniformTypeIdentifiers \
        "$SWIFT_SRC" -o "$APP_BIN"
    strip -rSTx "$APP_BIN" 2>/dev/null || true

    cat > "$APP_DIR/Contents/Info.plist" <<PLIST
<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0">
<dict>
    <key>CFBundleIdentifier</key>
    <string>net.ninjacornix.reo.compiler</string>
    <key>CFBundleName</key>
    <string>Outbreak Compiler</string>
    <key>CFBundleDisplayName</key>
    <string>Outbreak Compiler</string>
    <key>CFBundleExecutable</key>
    <string>OutbreakCompiler</string>
    <key>CFBundlePackageType</key>
    <string>APPL</string>
    <key>CFBundleShortVersionString</key>
    <string>1.0.21</string>
    <key>CFBundleVersion</key>
    <string>1.0.21</string>
    <key>NSHighResolutionCapable</key>
    <true/>
    <key>REORepoRoot</key>
    <string>${DIR}</string>
</dict>
</plist>
PLIST
    codesign -s - --force --deep "$APP_DIR" >/dev/null 2>&1 || true
fi

if (( $# > 0 )); then
    REO_REPO_ROOT="$DIR" exec "$APP_BIN" "$@"
fi

exec /usr/bin/open "$APP_DIR"
