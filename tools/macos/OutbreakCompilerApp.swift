import SwiftUI
import AppKit
import CryptoKit
import UniformTypeIdentifiers

@main
enum MainEntry {
    static func main() {
        let args = Array(CommandLine.arguments.dropFirst())
        if !args.isEmpty {
            let code = CLIRunner.run(args: args)
            exit(code)
        } else {
            OutbreakCompilerApp.main()
        }
    }
}

struct OutbreakCompilerApp: App {
    @NSApplicationDelegateAdaptor(AppDelegate.self) var appDelegate

    var body: some Scene {
        WindowGroup("RE: Outbreak — Mac App Compiler") {
            ContentView()
                .frame(minWidth: 560, idealWidth: 580, maxWidth: 680, minHeight: 600, idealHeight: 690)
        }
        .windowResizability(.contentSize)
    }
}

final class AppDelegate: NSObject, NSApplicationDelegate {
    func applicationShouldTerminateAfterLastWindowClosed(_ sender: NSApplication) -> Bool {
        true
    }
}

// MARK: - Game Metadata & Options

struct GameProfile {
    let key: String
    let elfName: String
    let title: String
    let appName: String
    let bundleID: String
    let sha256: String
    let binaryName: String
    let localIconRel: String
}

let gameProfiles: [String: GameProfile] = [
    "file1": GameProfile(
        key: "file1",
        elfName: "SLUS_207.65",
        title: "Resident Evil Outbreak",
        appName: "Resident Evil Outbreak.app",
        bundleID: "net.ninjacornix.reo.file1",
        sha256: "06bd5fd7243144cd30cdd0c0023763a369738cb91b177b35e85f6a4782b4ca46",
        binaryName: "reo_recomp",
        localIconRel: "media/icons/file1-icon.jpg"
    ),
    "file2": GameProfile(
        key: "file2",
        elfName: "SLUS_209.84",
        title: "Resident Evil Outbreak File #2",
        appName: "Resident Evil Outbreak - File #2.app",
        bundleID: "net.ninjacornix.reo.file2",
        sha256: "5c0411a26247ef9974cd94b844ac5aecbcbf4705db543f51814aeed89da0fd8d",
        binaryName: "reo_recomp_file2",
        localIconRel: "media/icons/file2-icon.jpg"
    ),
]

enum ResolutionOption: Int, CaseIterable, Identifiable {
    case x1 = 1
    case x2 = 2
    case x4 = 4
    var id: Int { rawValue }
    var label: String {
        switch self {
        case .x1: return "1× Native (480p)"
        case .x2: return "2× HD (960p)"
        case .x4: return "4× Ultra (4K)"
        }
    }
}

enum PostAAOption: String, CaseIterable, Identifiable {
    case smaa = "smaa"
    case fxaa = "fxaa"
    case none = "none"
    var id: String { rawValue }
    var label: String {
        switch self {
        case .smaa: return "SMAA (Crisp)"
        case .fxaa: return "FXAA (Soft)"
        case .none: return "Off"
        }
    }
}

struct BuildOptions {
    var resolution: ResolutionOption = .x4
    var postAA: PostAAOption = .smaa
    var linearFilter: Bool = true
    var fullscreen: Bool = true
    var modernControls: Bool = false
    var autoInstallDeps: Bool = true
    var cleanBuildAfter: Bool = true
    var customCover: URL? = nil
    var jobs: Int = max(1, ProcessInfo.processInfo.processorCount)
    var outputDir: URL
}

enum CompilerError: LocalizedError {
    case message(String)
    var errorDescription: String? {
        switch self {
        case .message(let text): return text
        }
    }
}

// MARK: - Native Swift Build & Packaging Engine

enum CompilerCore {
    static let requiredBrewPackages = [
        "cmake", "ninja", "glslang", "spirv-tools", "molten-vk", "vulkan-headers"
    ]

    static func resolveRepoRoot() -> URL {
        let envRoot = ProcessInfo.processInfo.environment["REO_REPO_ROOT"]
        let plistRoot = Bundle.main.infoDictionary?["REORepoRoot"] as? String
        if let root = envRoot ?? plistRoot {
            return URL(fileURLWithPath: root)
        }
        // Fallback: if running from build-macos/... or repo root
        let cwd = URL(fileURLWithPath: FileManager.default.currentDirectoryPath)
        if FileManager.default.fileExists(atPath: cwd.appendingPathComponent("tools/macos/OutbreakCompilerApp.swift").path) {
            return cwd
        }
        let exeDir = URL(fileURLWithPath: CommandLine.arguments[0]).deletingLastPathComponent()
        var probe = exeDir
        for _ in 0..<5 {
            if FileManager.default.fileExists(atPath: probe.appendingPathComponent("tools/macos/OutbreakCompilerApp.swift").path) {
                return probe
            }
            probe = probe.deletingLastPathComponent()
        }
        return cwd
    }

    static func defaultOutputDir() -> URL {
        let systemApps = URL(fileURLWithPath: "/Applications")
        if FileManager.default.isWritableFile(atPath: systemApps.path) {
            return systemApps
        }
        let userApps = FileManager.default.homeDirectoryForCurrentUser.appendingPathComponent("Applications")
        try? FileManager.default.createDirectory(at: userApps, withIntermediateDirectories: true)
        return userApps
    }

    static func sha256Hex(_ data: Data) -> String {
        SHA256.hash(data: data).map { String(format: "%02x", $0) }.joined()
    }

    static func inspectSource(_ url: URL) throws -> (profile: GameProfile, isAppUpdate: Bool) {
        let fm = FileManager.default
        var isDir: ObjCBool = false
        guard fm.fileExists(atPath: url.path, isDirectory: &isDir) else {
            throw CompilerError.message("Source not found at: \(url.path)")
        }

        if isDir.boolValue && url.pathExtension.lowercased() == "app" {
            let dataDir = url.appendingPathComponent("Contents/Resources/data")
            guard fm.fileExists(atPath: dataDir.path) else {
                throw CompilerError.message("Game data folder not found inside \(url.lastPathComponent)")
            }
            for profile in gameProfiles.values {
                let elfURL = dataDir.appendingPathComponent(profile.elfName)
                if fm.fileExists(atPath: elfURL.path) {
                    let elfData = try Data(contentsOf: elfURL)
                    let hash = sha256Hex(elfData)
                    guard hash == profile.sha256 else {
                        throw CompilerError.message("Found \(profile.title) (\(profile.elfName)), but SHA-256 hash does not match.")
                    }
                    return (profile, true)
                }
            }
            throw CompilerError.message("Could not find Outbreak File #1 (SLUS_207.65) or File #2 (SLUS_209.84) inside \(url.lastPathComponent)")
        }

        // ISO9660 inspection in native Swift
        let handle = try FileHandle(forReadingFrom: url)
        defer { try? handle.close() }
        let sectorSize = 2048

        var pvd: Data?
        for sector in 16..<80 {
            try handle.seek(toOffset: UInt64(sector * sectorSize))
            let buf = try handle.read(upToCount: sectorSize) ?? Data()
            if buf.count < sectorSize { continue }
            if buf[1..<7] != Data("CD001\u{01}".utf8) { continue }
            if buf[0] == 1 {
                pvd = buf
                break
            }
            if buf[0] == 255 { break }
        }
        guard let pvdData = pvd else {
            throw CompilerError.message("File is not a valid ISO9660 disc image: \(url.lastPathComponent)")
        }

        let rootExtent = pvdData.withUnsafeBytes { $0.loadUnaligned(fromByteOffset: 158, as: UInt32.self) }.littleEndian
        let rootSize = pvdData.withUnsafeBytes { $0.loadUnaligned(fromByteOffset: 166, as: UInt32.self) }.littleEndian

        try handle.seek(toOffset: UInt64(rootExtent) * UInt64(sectorSize))
        let rootDir = try handle.read(upToCount: Int(rootSize)) ?? Data()

        var pos = 0
        var matchedProfile: GameProfile?
        var elfLBA: UInt32 = 0
        var elfLen: UInt32 = 0

        while pos < rootDir.count {
            let length = Int(rootDir[pos])
            if length == 0 {
                pos = ((pos / sectorSize) + 1) * sectorSize
                continue
            }
            if pos + length > rootDir.count || length < 34 {
                pos += length
                continue
            }
            let record = rootDir[pos..<(pos + length)]
            pos += length
            let nameLen = Int(record[record.startIndex + 32])
            let nameEnd = record.startIndex + 33 + nameLen
            if nameEnd > record.endIndex { continue }
            let rawName = String(decoding: record[(record.startIndex + 33)..<nameEnd], as: UTF8.self)
            let cleanName = rawName.split(separator: ";", maxSplits: 1).first.map(String.init)?.trimmingCharacters(in: CharacterSet(charactersIn: ".")) ?? ""

            for profile in gameProfiles.values {
                if cleanName.uppercased() == profile.elfName.uppercased() {
                    matchedProfile = profile
                    elfLBA = record.withUnsafeBytes { $0.loadUnaligned(fromByteOffset: 2, as: UInt32.self) }.littleEndian
                    elfLen = record.withUnsafeBytes { $0.loadUnaligned(fromByteOffset: 10, as: UInt32.self) }.littleEndian
                    break
                }
            }
            if matchedProfile != nil { break }
        }

        guard let profile = matchedProfile else {
            throw CompilerError.message("Could not find Outbreak File #1 (SLUS_207.65) or File #2 (SLUS_209.84) in ISO.")
        }

        try handle.seek(toOffset: UInt64(elfLBA) * UInt64(sectorSize))
        let elfBytes = try handle.read(upToCount: Int(elfLen)) ?? Data()
        let actualHash = sha256Hex(elfBytes)
        guard actualHash == profile.sha256 else {
            throw CompilerError.message(
                "Found \(profile.title), but SHA-256 mismatch (only NTSC-U File #1 v2.00 and File #2 v1.05 are supported)."
            )
        }
        return (profile, false)
    }

    static func augmentedEnvironment() -> [String: String] {
        var env = ProcessInfo.processInfo.environment
        let extra = "/opt/homebrew/bin:/usr/local/bin"
        env["PATH"] = extra + ":" + (env["PATH"] ?? "/usr/bin:/bin")
        env["PYTHONUNBUFFERED"] = "1"
        return env
    }

    static func findExecutable(_ name: String, env: [String: String]) -> String? {
        let paths = (env["PATH"] ?? "").split(separator: ":").map(String.init)
        for dir in paths {
            let candidate = (dir as NSString).appendingPathComponent(name)
            if FileManager.default.isExecutableFile(atPath: candidate) {
                return candidate
            }
        }
        return nil
    }

    static func findMoltenVK(env: [String: String]) -> URL? {
        var candidates: [String] = []
        if let override = env["GRANITE_VULKAN_LIBRARY"], !override.isEmpty {
            candidates.append(override)
        }
        if let sdk = env["VULKAN_SDK"], !sdk.isEmpty {
            candidates.append("\(sdk)/lib/libMoltenVK.dylib")
        }
        candidates.append("/opt/homebrew/lib/libMoltenVK.dylib")
        candidates.append("/usr/local/lib/libMoltenVK.dylib")
        for path in candidates {
            if FileManager.default.fileExists(atPath: path) {
                return URL(fileURLWithPath: path).resolvingSymlinksInPath()
            }
        }
        return nil
    }

    static func runSync(_ executable: String, args: [String], cwd: URL? = nil, env: [String: String]? = nil, log: ((String) -> Void)? = nil) throws {
        let process = Process()
        process.executableURL = URL(fileURLWithPath: executable)
        process.arguments = args
        if let cwd { process.currentDirectoryURL = cwd }
        if let env { process.environment = env }

        let pipe = Pipe()
        process.standardOutput = pipe
        process.standardError = pipe
        pipe.fileHandleForReading.readabilityHandler = { handle in
            let data = handle.availableData
            guard !data.isEmpty, let chunk = String(data: data, encoding: .utf8) else { return }
            log?(chunk)
        }
        try process.run()
        process.waitUntilExit()
        pipe.fileHandleForReading.readabilityHandler = nil
        if process.terminationStatus != 0 {
            throw CompilerError.message("Command failed (\(executable)) with exit code \(process.terminationStatus)")
        }
    }

    static func ensureDependencies(autoInstall: Bool, log: @escaping (String) -> Void) throws -> URL {
        #if !arch(arm64)
        throw CompilerError.message("This port requires an Apple Silicon Mac (ARM64).")
        #endif

        let env = augmentedEnvironment()
        guard findExecutable("clang", env: env) != nil else {
            throw CompilerError.message("Xcode Command Line Tools not found. Run 'xcode-select --install' first.")
        }

        var missing: [String] = []
        for cmd in ["git", "cmake", "ninja", "glslangValidator", "spirv-val"] {
            if findExecutable(cmd, env: env) == nil {
                missing.append(cmd)
            }
        }
        var molten = findMoltenVK(env: env)
        if molten == nil { missing.append("libMoltenVK.dylib") }

        if !missing.isEmpty {
            log("Missing build prerequisites: \(missing.joined(separator: ", "))\n")
            guard let brew = findExecutable("brew", env: env) else {
                throw CompilerError.message("Homebrew is required to install missing dependencies (\(missing.joined(separator: ", "))).")
            }
            if !autoInstall {
                throw CompilerError.message("Install dependencies with: brew install \(requiredBrewPackages.joined(separator: " "))")
            }
            log("Installing via Homebrew: \(requiredBrewPackages.joined(separator: " "))...\n")
            try runSync(brew, args: ["install"] + requiredBrewPackages, env: env, log: log)
            molten = findMoltenVK(env: env)
        }

        guard let moltenURL = molten else {
            throw CompilerError.message("Could not locate libMoltenVK.dylib.")
        }
        return moltenURL
    }

    static func generateIcns(from imageURL: URL, to outputIcns: URL) throws {
        let fm = FileManager.default
        let tmpDir = fm.temporaryDirectory.appendingPathComponent("reo_icns_\(UUID().uuidString)")
        try fm.createDirectory(at: tmpDir, withIntermediateDirectories: true)
        defer { try? fm.removeItem(at: tmpDir) }

        let basePNG = tmpDir.appendingPathComponent("base.png")
        let squarePNG = tmpDir.appendingPathComponent("square.png")
        try runSync("/usr/bin/sips", args: ["-s", "format", "png", imageURL.path, "--out", basePNG.path])
        try runSync("/usr/bin/sips", args: ["-z", "1024", "1024", basePNG.path, "--out", squarePNG.path])

        let iconset = tmpDir.appendingPathComponent("AppIcon.iconset")
        try fm.createDirectory(at: iconset, withIntermediateDirectories: true)
        for size in [16, 32, 64, 128, 256, 512] {
            try runSync("/usr/bin/sips", args: ["-z", "\(size)", "\(size)", squarePNG.path, "--out", iconset.appendingPathComponent("icon_\(size)x\(size).png").path])
            try runSync("/usr/bin/sips", args: ["-z", "\(size * 2)", "\(size * 2)", squarePNG.path, "--out", iconset.appendingPathComponent("icon_\(size)x\(size)@2x.png").path])
        }
        try runSync("/usr/bin/iconutil", args: ["-c", "icns", iconset.path, "-o", outputIcns.path])
    }

    static func packageApp(
        profile: GameProfile,
        repoRoot: URL,
        executable: URL,
        dataDir: URL,
        moltenDylib: URL,
        options: BuildOptions,
        log: (String) -> Void
    ) throws -> URL {
        let fm = FileManager.default
        let outDir = options.outputDir
        try fm.createDirectory(at: outDir, withIntermediateDirectories: true)
        let appPath = outDir.appendingPathComponent(profile.appName)
        log("\nPackaging standalone macOS app: \(appPath.path)\n")

        // Preserve data/ when updating an existing .app in-place
        var preservedData: URL?
        let dataResolved = dataDir.resolvingSymlinksInPath().path
        let appResolved = appPath.resolvingSymlinksInPath().path
        if dataResolved == appResolved || dataResolved.hasPrefix(appResolved + "/") {
            let tempHolder = outDir.appendingPathComponent(".reo_updating_data_\(ProcessInfo.processInfo.processIdentifier)")
            if fm.fileExists(atPath: tempHolder.path) { try fm.removeItem(at: tempHolder) }
            try fm.moveItem(at: dataDir, to: tempHolder)
            preservedData = tempHolder
        }

        if fm.fileExists(atPath: appPath.path) {
            try fm.removeItem(at: appPath)
        }

        let contents = appPath.appendingPathComponent("Contents")
        let macos = contents.appendingPathComponent("MacOS")
        let frameworks = contents.appendingPathComponent("Frameworks")
        let resources = contents.appendingPathComponent("Resources")
        try fm.createDirectory(at: macos, withIntermediateDirectories: true)
        try fm.createDirectory(at: frameworks, withIntermediateDirectories: true)
        try fm.createDirectory(at: resources, withIntermediateDirectories: true)

        // 1. Executable & SPIR-V shaders
        let destExe = macos.appendingPathComponent(profile.binaryName)
        try fm.copyItem(at: executable, to: destExe)
        try fm.setAttributes([.posixPermissions: 0o755], ofItemAtPath: destExe.path)
        try? runSync("/usr/bin/strip", args: ["-rSTx", destExe.path])

        let shadersDir = executable.deletingLastPathComponent().appendingPathComponent("reo-gpu-present")
        if fm.fileExists(atPath: shadersDir.path) {
            try fm.copyItem(at: shadersDir, to: macos.appendingPathComponent("reo-gpu-present"))
        }

        // 2. MoltenVK
        try fm.copyItem(at: moltenDylib, to: frameworks.appendingPathComponent("libMoltenVK.dylib"))

        // 3. Game Assets (ISO-independent via REO_GAME_PAK=1)
        let resData = resources.appendingPathComponent("data")
        let importsPrefix = repoRoot.appendingPathComponent("build-macos/imports").resolvingSymlinksInPath().path + "/"
        if let preserved = preservedData {
            log("Reusing existing game assets in data...\n")
            try fm.moveItem(at: preserved, to: resData)
        } else if dataResolved.hasPrefix(importsPrefix) {
            log("Moving extracted game assets into data (zero duplicate copy)...\n")
            try fm.moveItem(at: dataDir, to: resData)
        } else {
            log("Bundling extracted game assets into data...\n")
            try fm.copyItem(at: dataDir, to: resData)
        }

        // 4. AppIcon.icns
        let icnsDest = resources.appendingPathComponent("AppIcon.icns")
        if let custom = options.customCover, fm.fileExists(atPath: custom.path) {
            try generateIcns(from: custom, to: icnsDest)
        } else {
            let localIcon = repoRoot.appendingPathComponent(profile.localIconRel)
            let fallbackIcon = repoRoot.appendingPathComponent("media/icons/app-icon.png")
            if fm.fileExists(atPath: localIcon.path) {
                try generateIcns(from: localIcon, to: icnsDest)
            } else if fm.fileExists(atPath: fallbackIcon.path) {
                try generateIcns(from: fallbackIcon, to: icnsDest)
            }
        }

        // 5. Launch Script
        let launchScript = """
        #!/bin/zsh
        set -eu

        app_contents="$(cd "$(dirname "$0")/.." && pwd)"
        user_data="$HOME/Library/Application Support/OutbreakRecomp"
        mkdir -p "$user_data/memory-cards/default/data"
        cd "$user_data"

        export GRANITE_VULKAN_LIBRARY="$app_contents/Frameworks/libMoltenVK.dylib"
        export REO_GAME_PAK="1"
        export REO_MC0_ROOT="${REO_MC0_ROOT:-$user_data/memory-cards/default/data}"
        export REO_MC1_ROOT="${REO_MC1_ROOT:-:none:}"

        # Graphics Quality & Anti-Aliasing
        : ${REO_INTERNAL_RESOLUTION:="\(options.resolution.rawValue)"}
        : ${REO_DISPLAY_FILTER:="\(options.linearFilter ? "linear" : "nearest")"}
        : ${REO_POST_AA:="\(options.postAA.rawValue)"}
        : ${REO_FULLSCREEN:="\(options.fullscreen ? "1" : "0")"}
        : ${REO_MODERN_CONTROLS:="\(options.modernControls ? "1" : "0")"}

        # Core engine settings
        : ${REO_NATURAL:="1"}
        : ${REO_TURBO:="1"}
        : ${REO_GS_BACKEND:="parallel"}
        : ${REO_GS_THREAD:="1"}
        : ${REO_GS_GPU_PRESENT:="1"}
        : ${REO_GS_DISPATCH_PACE:="2"}
        : ${REO_GS_SPRITE_DEPTH_PARALLEL:="1"}
        : ${REO_VIF1_GPU_RESIDENT:="0"}
        : ${REO_VIF1_ASYNC:="1"}
        : ${REO_DEBUG_PANEL:="0"}
        : ${REO_GPU_MOVIE:="0"}

        export REO_NATURAL REO_TURBO REO_GS_BACKEND REO_GS_THREAD REO_GS_GPU_PRESENT
        export REO_GS_DISPATCH_PACE REO_GS_SPRITE_DEPTH_PARALLEL REO_VIF1_GPU_RESIDENT
        export REO_VIF1_ASYNC REO_INTERNAL_RESOLUTION REO_DISPLAY_FILTER REO_POST_AA
        export REO_FULLSCREEN REO_MODERN_CONTROLS REO_DEBUG_PANEL REO_GPU_MOVIE

        data_dir="$app_contents/Resources/data"
        elf_file="$data_dir/\(profile.elfName)"

        exec "$app_contents/MacOS/\(profile.binaryName)" --game \(profile.key) --elf "$elf_file" --data "$data_dir"
        """
        let runner = macos.appendingPathComponent("Outbreak")
        try launchScript.write(to: runner, atomically: true, encoding: .utf8)
        try fm.setAttributes([.posixPermissions: 0o755], ofItemAtPath: runner.path)

        // 6. Info.plist & PkgInfo
        let plist: [String: Any] = [
            "CFBundleIdentifier": profile.bundleID,
            "CFBundleName": profile.title,
            "CFBundleDisplayName": profile.title,
            "CFBundleExecutable": "Outbreak",
            "CFBundleIconFile": "AppIcon",
            "CFBundlePackageType": "APPL",
            "CFBundleShortVersionString": "1.0.21",
            "CFBundleVersion": "1.0.21",
            "LSMinimumSystemVersion": "12.0",
            "NSHighResolutionCapable": true,
            "LSApplicationCategoryType": "public.app-category.games",
        ]
        let plistData = try PropertyListSerialization.data(fromPropertyList: plist, format: .xml, options: 0)
        try plistData.write(to: contents.appendingPathComponent("Info.plist"))
        try Data("APPL????".utf8).write(to: contents.appendingPathComponent("PkgInfo"))

        // 7. Ad-hoc codesign & Finder icon refresh
        try? runSync("/usr/bin/codesign", args: ["-s", "-", "--force", "--deep", appPath.path])
        try? runSync("/usr/bin/touch", args: [appPath.path])
        let lsregister = "/System/Library/Frameworks/CoreServices.framework/Frameworks/LaunchServices.framework/Support/lsregister"
        if fm.fileExists(atPath: lsregister) {
            try? runSync(lsregister, args: ["-f", appPath.path])
        }

        return appPath
    }

    static func cleanupAfterBuild(repoRoot: URL, fullClean: Bool, log: (String) -> Void) {
        let fm = FileManager.default
        let buildDir = repoRoot.appendingPathComponent("build-macos")
        guard fm.fileExists(atPath: buildDir.path) else { return }

        // Always remove ephemeral ISO imports and moltenvk-controls-* temp directories
        if let items = try? fm.contentsOfDirectory(at: buildDir, includingPropertiesForKeys: nil) {
            for item in items {
                let name = item.lastPathComponent
                if name == "Outbreak Compiler.app" { continue }
                if fullClean || name == "imports" || name.hasPrefix("moltenvk-controls-") {
                    try? fm.removeItem(at: item)
                }
            }
        }

        if fullClean {
            // Remove generated config symlinks so a future clean build starts fresh
            let configDir = repoRoot.appendingPathComponent("recomp/config")
            for linkName in ["output", "output_extra", "output_overlay", "output_ovl"] {
                let linkURL = configDir.appendingPathComponent(linkName)
                if let attrs = try? fm.attributesOfItem(atPath: linkURL.path),
                   attrs[.type] as? FileAttributeType == .typeSymbolicLink {
                    try? fm.removeItem(at: linkURL)
                }
            }
            log("Cleaned temporary build artifacts (minimum disk footprint).\n")
        }
    }

    private static let gsPin = "cc6184af7e0c03da603045ca371ffa5dae9b0655"
    private static let granitePin = "16e7395f6a4858c1783dbf6f521f90b9d5f82ac5"
    private static let elfioPin = "7d30a22fc5aac06adfe7887ae57f3701b6b5f913"
    private static let toml11Pin = "b389bbc4ebf90fa2fe7651de3046fb19f661ba3c"

    static func runCapture(
        _ executable: String,
        args: [String],
        cwd: URL? = nil,
        env: [String: String]? = nil,
        inputData: Data? = nil
    ) throws -> Data {
        let process = Process()
        process.executableURL = URL(fileURLWithPath: executable)
        process.arguments = args
        if let cwd { process.currentDirectoryURL = cwd }
        if let env { process.environment = env }

        let outPipe = Pipe()
        let errPipe = Pipe()
        process.standardOutput = outPipe
        process.standardError = errPipe

        if let inputData {
            let inPipe = Pipe()
            process.standardInput = inPipe
            try process.run()
            inPipe.fileHandleForWriting.write(inputData)
            try? inPipe.fileHandleForWriting.close()
        } else {
            try process.run()
        }

        let outData = outPipe.fileHandleForReading.readDataToEndOfFile()
        let errData = errPipe.fileHandleForReading.readDataToEndOfFile()
        process.waitUntilExit()
        if process.terminationStatus != 0 {
            let errText = String(data: errData, encoding: .utf8) ?? ""
            throw CompilerError.message("Command failed (\(executable) \(args.joined(separator: " "))): \(errText)")
        }
        return outData
    }

    static func runManaged(
        _ executable: String,
        args: [String],
        cwd: URL? = nil,
        env: [String: String]? = nil,
        log: @escaping (String) -> Void,
        registerProcess: ((Process?) -> Void)? = nil
    ) throws {
        log("+ \(URL(fileURLWithPath: executable).lastPathComponent) \(args.joined(separator: " "))\n")
        let process = Process()
        process.executableURL = URL(fileURLWithPath: executable)
        process.arguments = args
        if let cwd { process.currentDirectoryURL = cwd }
        if let env { process.environment = env }

        let pipe = Pipe()
        process.standardOutput = pipe
        process.standardError = pipe
        pipe.fileHandleForReading.readabilityHandler = { handle in
            let data = handle.availableData
            guard !data.isEmpty, let chunk = String(data: data, encoding: .utf8) else { return }
            log(chunk)
        }

        registerProcess?(process)
        try process.run()
        process.waitUntilExit()
        pipe.fileHandleForReading.readabilityHandler = nil
        registerProcess?(nil)

        if process.terminationStatus != 0 {
            throw CompilerError.message("Command failed (\(URL(fileURLWithPath: executable).lastPathComponent)) with exit code \(process.terminationStatus).")
        }
    }

    static func sourceStateHash(at repoDir: URL, patches: [URL], gitExe: String, env: [String: String]) throws -> String {
        var pathsSet = Set<String>()
        for patch in patches {
            if let text = try? String(contentsOf: patch, encoding: .utf8) {
                for line in text.split(omittingEmptySubsequences: false, whereSeparator: \.isNewline) {
                    if line.hasPrefix("+++ b/") {
                        pathsSet.insert(String(line.dropFirst(6)))
                    }
                }
            }
        }
        var buf = try runCapture(gitExe, args: ["diff", "--binary", "--ignore-submodules=dirty"], cwd: repoDir, env: env)
        for name in pathsSet.sorted() {
            buf.append(Data(name.utf8))
            let target = repoDir.appendingPathComponent(name)
            if let fileBytes = try? Data(contentsOf: target) {
                buf.append(fileBytes)
            } else {
                buf.append(Data("<deleted>".utf8))
            }
        }
        return sha256Hex(buf)
    }

    static func prepareDependency(
        at path: URL,
        url: String,
        pin: String,
        patchDir: URL? = nil,
        gitExe: String,
        env: [String: String],
        log: @escaping (String) -> Void,
        registerProcess: ((Process?) -> Void)? = nil
    ) throws {
        let fm = FileManager.default
        if !fm.fileExists(atPath: path.appendingPathComponent(".git").path) {
            if fm.fileExists(atPath: path.path),
               let contents = try? fm.contentsOfDirectory(atPath: path.path),
               !contents.isEmpty {
                throw CompilerError.message("Dependency directory is not empty: \(path.path)")
            }
            try runManaged(gitExe, args: ["clone", "--no-checkout", url, path.path], env: env, log: log, registerProcess: registerProcess)
            try runManaged(gitExe, args: ["checkout", "--detach", pin], cwd: path, env: env, log: log, registerProcess: registerProcess)
        }

        let actualData = try runCapture(gitExe, args: ["rev-parse", "HEAD"], cwd: path, env: env)
        let actual = String(decoding: actualData, as: UTF8.self).trimmingCharacters(in: .whitespacesAndNewlines)
        guard actual == pin else {
            throw CompilerError.message("Preserve \(path.path); expected revision \(pin), found \(actual)")
        }

        guard let patchDir, fm.fileExists(atPath: patchDir.path) else { return }
        let patches = (try fm.contentsOfDirectory(at: patchDir, includingPropertiesForKeys: nil))
            .filter { $0.pathExtension == "patch" }
            .sorted { $0.lastPathComponent < $1.lastPathComponent }
        if patches.isEmpty { return }

        let gitDirData = try runCapture(gitExe, args: ["rev-parse", "--absolute-git-dir"], cwd: path, env: env)
        let gitDir = URL(fileURLWithPath: String(decoding: gitDirData, as: UTF8.self).trimmingCharacters(in: .whitespacesAndNewlines))
        let receiptURL = gitDir.appendingPathComponent("reo-macos-patches.json")

        var patchBundle = Data()
        for patch in patches {
            patchBundle.append(Data(patch.lastPathComponent.utf8))
            patchBundle.append(try Data(contentsOf: patch))
        }
        let identity = sha256Hex(patchBundle)

        if let savedData = try? Data(contentsOf: receiptURL),
           let saved = try? JSONSerialization.jsonObject(with: savedData) as? [String: String],
           saved["patches"] == identity,
           saved["source"] == (try sourceStateHash(at: path, patches: patches, gitExe: gitExe, env: env)) {
            return
        }
        if fm.fileExists(atPath: receiptURL.path) {
            throw CompilerError.message("Dependency patches or sources changed in \(path.path); preserve it before preparing a fresh checkout.")
        }

        let statusData = try runCapture(gitExe, args: ["status", "--porcelain"], cwd: path, env: env)
        if !String(decoding: statusData, as: UTF8.self).trimmingCharacters(in: .whitespacesAndNewlines).isEmpty {
            throw CompilerError.message("Dependency has existing changes; preserved: \(path.path)")
        }

        for patch in patches {
            let raw = try Data(contentsOf: patch)
            let lf = Data(String(decoding: raw, as: UTF8.self).replacingOccurrences(of: "\r\n", with: "\n").utf8)
            _ = try runCapture(gitExe, args: ["apply", "--check", "-"], cwd: path, env: env, inputData: lf)
            _ = try runCapture(gitExe, args: ["apply", "-"], cwd: path, env: env, inputData: lf)
        }

        let receipt: [String: String] = [
            "patches": identity,
            "source": try sourceStateHash(at: path, patches: patches, gitExe: gitExe, env: env),
        ]
        let receiptBytes = try JSONSerialization.data(withJSONObject: receipt, options: [.prettyPrinted, .sortedKeys])
        try receiptBytes.write(to: receiptURL)
    }

    static func verifyGenerationRecord(generatedDir: URL, elfURL: URL, recompilerURL: URL, checkFiles: Bool) throws {
        let recordData = try Data(contentsOf: generatedDir.appendingPathComponent("generation.json"))
        guard let record = try JSONSerialization.jsonObject(with: recordData) as? [String: Any],
              let elfSha = record["elfSha256"] as? String,
              let recompSha = record["recompilerSha256"] as? String else {
            throw CompilerError.message("Invalid generation.json in \(generatedDir.path)")
        }
        let actualElfSha = sha256Hex(try Data(contentsOf: elfURL))
        let actualRecompSha = sha256Hex(try Data(contentsOf: recompilerURL))
        if elfSha != actualElfSha || recompSha != actualRecompSha {
            throw CompilerError.message("Generated sources belong to a different disc or recompiler; preserve them and use a fresh build directory.")
        }
        if checkFiles, let files = record["files"] as? [[String: Any]] {
            for item in files {
                guard let rel = item["path"] as? String, let expected = item["sha256"] as? String else { continue }
                let fileData = try Data(contentsOf: generatedDir.appendingPathComponent(rel))
                if sha256Hex(fileData) != expected {
                    throw CompilerError.message("Generated source changed: \(rel)")
                }
            }
        }
    }

    static func ensureSymlink(at link: URL, to target: URL) throws {
        let fm = FileManager.default
        if fm.fileExists(atPath: link.path) || (try? fm.attributesOfItem(atPath: link.path)) != nil {
            let resolved = link.resolvingSymlinksInPath().standardizedFileURL
            if resolved != target.standardizedFileURL {
                throw CompilerError.message("Existing generated directory preserved: \(link.path)")
            }
        } else {
            try fm.createSymbolicLink(at: link, withDestinationURL: target)
        }
    }

    static func syncFile2Project(
        repoRoot: URL,
        projectDir: URL,
        ps2Dir: URL,
        gitExe: String,
        env: [String: String],
        log: @escaping (String) -> Void
    ) throws {
        let fm = FileManager.default
        try fm.createDirectory(at: projectDir, withIntermediateDirectories: true)
        let rsync = findExecutable("rsync", env: env) ?? "/usr/bin/rsync"

        let lsFiles = try? runCapture(gitExe, args: ["ls-files", "-z"], cwd: repoRoot, env: env)
        if let lsFiles, !lsFiles.isEmpty {
            let entries = lsFiles.split(separator: 0).filter { !$0.isEmpty && Data($0) != Data("third_party/PS2Recomp".utf8) }
            var nulList = Data()
            for entry in entries {
                nulList.append(entry)
                nulList.append(0)
            }
            let proc = Process()
            proc.executableURL = URL(fileURLWithPath: rsync)
            proc.arguments = ["-a", "--from0", "--files-from=-", repoRoot.path + "/", projectDir.path]
            proc.environment = env
            let inPipe = Pipe()
            proc.standardInput = inPipe
            try proc.run()
            inPipe.fileHandleForWriting.write(nulList)
            try? inPipe.fileHandleForWriting.close()
            proc.waitUntilExit()
            if proc.terminationStatus != 0 {
                throw CompilerError.message("rsync failed while syncing File #2 workspace.")
            }
        } else {
            let excludes = [
                ".git/", ".DS_Store", "build/", "build-*/", "cmake-build-*/", "out/",
                "dist/", "deps/", "third_party/build/", "third_party/PS2Recomp/",
                "recomp_output/", "recomp/config/output*/", "tools/ps2_debug/overlay_dumps/",
                "iso/", "extracted/", "game_data*/", "resident-evil-outbreak-file-2/",
                "network-server/", "saves/", "data/", "gs_frames/", "*.app/",
                "*.iso", "*.ISO", "*.bin", "*.BIN", "*.elf", "*.ELF", "*.cue",
                "*.CUE", "*.zip", "*.7z", "*.dmp", "*.mcd", "*.sqlite", "*.sqlite3",
                "*.o", "*.obj", "*.exe", "*.dll", "*.so", "*.dylib", "*.lib", "*.a",
                "*.pdb", "*.ilk", "*.exp", "*.spv", "*.cache", "*.recomp.cpp",
                "*.tmp", "*.log", ".env", ".env.*", ".claude/", ".codex/", ".opencode/",
                "__pycache__/", ".venv/", "venv/", "bin/", "obj/", "artifacts/",
            ]
            var args = ["-a", "--include", ".env.example"]
            for pat in excludes { args.append(contentsOf: ["--exclude", pat]) }
            args.append(contentsOf: [repoRoot.path + "/", projectDir.path])
            try runManaged(rsync, args: args, env: env, log: log)
        }

        let ps2Dst = projectDir.appendingPathComponent("third_party/PS2Recomp")
        try fm.createDirectory(at: ps2Dst, withIntermediateDirectories: true)
        try runManaged(
            rsync,
            args: [
                "-a",
                "--exclude", "ps2xRuntime/src/lib/irq_cpu_original/",
                "--exclude", "ps2xRuntime/src/lib/local_source_catalogues/",
                ps2Dir.path + "/",
                ps2Dst.path + "/",
            ],
            env: env,
            log: log
        )
    }

    static func buildOne(
        source: URL,
        repoRoot: URL,
        options: BuildOptions,
        moltenDylib: URL,
        log: @escaping (String) -> Void,
        registerProcess: ((Process?) -> Void)? = nil
    ) throws -> URL {
        let (profile, isAppUpdate) = try inspectSource(source)
        log("Recognized: \(profile.title) (\(profile.elfName))\n")

        let fm = FileManager.default
        let env = augmentedEnvironment()
        guard let gitExe = findExecutable("git", env: env),
              let cmakeExe = findExecutable("cmake", env: env) else {
            throw CompilerError.message("Missing git or cmake in PATH.")
        }
        let python = findExecutable("python3", env: env) ?? "/usr/bin/python3"

        let buildDir = repoRoot.appendingPathComponent("build-macos")
        try fm.createDirectory(at: buildDir, withIntermediateDirectories: true)

        let ps2Dir = repoRoot.appendingPathComponent("third_party/PS2Recomp")
        let gsDir = buildDir.appendingPathComponent("parallel-gs-source")
        let elfioDir = buildDir.appendingPathComponent("elfio-source")
        let toml11Dir = buildDir.appendingPathComponent("ps2recomp/_deps/toml11-src")

        guard fm.fileExists(atPath: ps2Dir.appendingPathComponent("CMakeLists.txt").path) else {
            throw CompilerError.message("Missing vendored third_party/PS2Recomp.")
        }
        try prepareDependency(
            at: gsDir, url: "https://github.com/Arntzen-Software/parallel-gs.git", pin: gsPin,
            patchDir: repoRoot.appendingPathComponent("third_party/patches/parallel-gs"),
            gitExe: gitExe, env: env, log: log, registerProcess: registerProcess
        )
        try runManaged(gitExe, args: ["submodule", "update", "--init", "Granite"], cwd: gsDir, env: env, log: log, registerProcess: registerProcess)
        let graniteDir = gsDir.appendingPathComponent("Granite")
        try prepareDependency(
            at: graniteDir, url: "https://github.com/Themaister/Granite.git", pin: granitePin,
            patchDir: repoRoot.appendingPathComponent("third_party/patches/granite"),
            gitExe: gitExe, env: env, log: log, registerProcess: registerProcess
        )
        try runManaged(
            gitExe,
            args: ["submodule", "update", "--init", "third_party/khronos/vulkan-headers", "third_party/volk", "third_party/rapidjson", "third_party/stb/stb"],
            cwd: graniteDir, env: env, log: log, registerProcess: registerProcess
        )
        try prepareDependency(at: elfioDir, url: "https://github.com/serge1/ELFIO.git", pin: elfioPin, gitExe: gitExe, env: env, log: log, registerProcess: registerProcess)
        try prepareDependency(at: toml11Dir, url: "https://github.com/ToruNiina/toml11.git", pin: toml11Pin, gitExe: gitExe, env: env, log: log, registerProcess: registerProcess)

        let discDir: URL
        if isAppUpdate {
            discDir = source.appendingPathComponent("Contents/Resources/data")
        } else {
            let importsDir = buildDir.appendingPathComponent("imports")
            let pyCode = "import sys; sys.path.insert(0, sys.argv[1]); from import_iso import import_iso; print(import_iso(sys.argv[2], sys.argv[3], game=sys.argv[4]))"
            let out = try runCapture(
                python,
                args: ["-c", pyCode, repoRoot.appendingPathComponent("tools/local_build").path, source.path, importsDir.path, profile.key],
                cwd: repoRoot, env: env
            )
            let importedPath = String(decoding: out, as: UTF8.self).trimmingCharacters(in: .whitespacesAndNewlines).components(separatedBy: .newlines).last ?? ""
            discDir = URL(fileURLWithPath: importedPath)
        }

        let elfURL = discDir.appendingPathComponent(profile.elfName)
        let isFile2 = (profile.key == "file2")
        let workDir = isFile2 ? buildDir.appendingPathComponent("file2") : buildDir
        let projectRoot: URL
        let runtimeDir: URL
        let metadataDir: URL
        let ps2BuildDir = workDir.appendingPathComponent("ps2recomp")
        let graphicsBuildDir = buildDir.appendingPathComponent("graphics")
        let generatedDir: URL
        let configRoot: URL

        if isFile2 {
            projectRoot = workDir.appendingPathComponent("project")
            try syncFile2Project(repoRoot: repoRoot, projectDir: projectRoot, ps2Dir: ps2Dir, gitExe: gitExe, env: env, log: log)
            runtimeDir = projectRoot.appendingPathComponent("third_party/PS2Recomp")
            metadataDir = repoRoot.appendingPathComponent("recomp/config/file2")
            configRoot = projectRoot.appendingPathComponent("recomp/config")
            generatedDir = configRoot.appendingPathComponent("output_file2")
        } else {
            projectRoot = repoRoot
            runtimeDir = ps2Dir
            metadataDir = repoRoot.appendingPathComponent("recomp/config")
            configRoot = buildDir.appendingPathComponent("generated")
            generatedDir = configRoot
        }

        try runManaged(
            python,
            args: [
                repoRoot.appendingPathComponent("tools/local_build/generate_catalogues.py").path,
                "--elf", elfURL.path,
                "--manifest", metadataDir.appendingPathComponent("local_source_catalogues.json").path,
                "--output", runtimeDir.appendingPathComponent("ps2xRuntime/src/lib/local_source_catalogues").path,
            ],
            cwd: repoRoot, env: env, log: log, registerProcess: registerProcess
        )

        var ps2CmakeArgs = [
            "-Wno-deprecated", "-S", runtimeDir.path, "-B", ps2BuildDir.path, "-G", "Ninja",
            "-DCMAKE_BUILD_TYPE=Release", "-DPS2X_MACOS_METAL_PRESENT=ON",
            "-DPS2X_BUILD_RECOMP=ON", "-DPS2X_BUILD_RUNTIME=ON",
            "-DPS2X_BUILD_ANALYZER=OFF", "-DPS2X_BUILD_TEST=OFF", "-DPS2X_BUILD_STUDIO=OFF",
            "-DFETCHCONTENT_UPDATES_DISCONNECTED=ON",
            "-DFETCHCONTENT_SOURCE_DIR_ELFIO=\(elfioDir.path)",
            "-DFETCHCONTENT_SOURCE_DIR_TOML11=\(toml11Dir.path)",
        ]
        if isFile2 {
            ps2CmakeArgs.append(contentsOf: ["-DCMAKE_CXX_FLAGS=-DREO_GAME_FILE2", "-DCMAKE_C_FLAGS=-DREO_GAME_FILE2"])
        }
        try runManaged(cmakeExe, args: ps2CmakeArgs, cwd: repoRoot, env: env, log: log, registerProcess: registerProcess)
        try runManaged(cmakeExe, args: ["--build", ps2BuildDir.path, "--target", "ps2_recomp", "ps2_runtime", "--parallel", "\(options.jobs)"], cwd: repoRoot, env: env, log: log, registerProcess: registerProcess)

        try runManaged(
            cmakeExe,
            args: [
                "-Wno-deprecated", "-S", repoRoot.appendingPathComponent("tools/parallel_gs_check").path,
                "-B", graphicsBuildDir.path, "-G", "Ninja",
                "-DCMAKE_BUILD_TYPE=Release", "-DPARALLEL_GS_SOURCE=\(gsDir.path)",
            ],
            cwd: repoRoot, env: env, log: log, registerProcess: registerProcess
        )
        try runManaged(
            cmakeExe,
            args: ["--build", graphicsBuildDir.path, "--target", "parallel_gs_check", "macos_present_check", "--parallel", "\(options.jobs)"],
            cwd: repoRoot, env: env, log: log, registerProcess: registerProcess
        )

        var checkEnv = env
        checkEnv["GRANITE_VULKAN_LIBRARY"] = moltenDylib.path
        checkEnv["REO_PARALLEL_GS_DESCRIPTOR_BUFFER"] = "0"
        if !isFile2 {
            let controlsDir = buildDir.appendingPathComponent("moltenvk-controls-\(UUID().uuidString)")
            try fm.createDirectory(at: controlsDir, withIntermediateDirectories: true)
            defer { try? fm.removeItem(at: controlsDir) }
            try runManaged(graphicsBuildDir.appendingPathComponent("parallel_gs_check").path, args: [controlsDir.path], cwd: repoRoot, env: checkEnv, log: log, registerProcess: registerProcess)
        }

        let recompilerExe = ps2BuildDir.appendingPathComponent("ps2xRecomp/ps2_recomp")
        if !fm.fileExists(atPath: generatedDir.path) {
            try runManaged(
                python,
                args: [
                    repoRoot.appendingPathComponent("tools/local_build/generate_game.py").path,
                    "--recompiler", recompilerExe.path,
                    "--disc", discDir.path,
                    "--metadata", metadataDir.path,
                    "--output", generatedDir.path,
                    "--jobs", "\(options.jobs)",
                    "--game", profile.key,
                ],
                cwd: repoRoot, env: env, log: log, registerProcess: registerProcess
            )
        } else {
            try verifyGenerationRecord(generatedDir: generatedDir, elfURL: elfURL, recompilerURL: recompilerExe, checkFiles: !isFile2)
        }

        try runManaged(
            python,
            args: [
                repoRoot.appendingPathComponent("tools/local_build/source_recipes.py").path,
                "--elf", elfURL.path,
                "--generated", generatedDir.path,
                "--plan", metadataDir.appendingPathComponent("local_source_recipes.json").path,
                "--output", projectRoot.path,
            ],
            cwd: repoRoot, env: env, log: log, registerProcess: registerProcess
        )

        if !isFile2 {
            for linkName in ["output", "output_extra", "output_overlay", "output_ovl"] {
                try ensureSymlink(at: metadataDir.appendingPathComponent(linkName), to: generatedDir.appendingPathComponent(linkName))
            }
        }

        try runManaged(
            python,
            args: [
                repoRoot.appendingPathComponent("tools/local_build/generate_queue_control.py").path,
                "--elf", elfURL.path,
                "--plan", metadataDir.appendingPathComponent("local_queue_control.json").path,
                "--output", projectRoot.appendingPathComponent("tools/parallel_gs_backend/resident_geometry/upstream/queue_control_body.inc").path,
            ],
            cwd: repoRoot, env: env, log: log, registerProcess: registerProcess
        )

        let vuDir = workDir.appendingPathComponent("vu")
        if !fm.fileExists(atPath: vuDir.path) {
            try runManaged(
                python,
                args: [
                    repoRoot.appendingPathComponent("tools/local_build/reconstruct_vu.py").path,
                    "--elf", elfURL.path,
                    "--plan", metadataDir.appendingPathComponent("local_vu_images.json").path,
                    "--output", vuDir.path,
                ],
                cwd: repoRoot, env: env, log: log, registerProcess: registerProcess
            )
        }
        let wholeDir = vuDir.appendingPathComponent("whole-registered")
        if !fm.fileExists(atPath: wholeDir.path) {
            try runManaged(
                python,
                args: [
                    repoRoot.appendingPathComponent("tools/vu_whole_aot/generate.py").path,
                    "--collection", vuDir.path,
                    "--out", wholeDir.path,
                ],
                cwd: repoRoot, env: env, log: log, registerProcess: registerProcess
            )
        }

        let gameBuildDir = workDir.appendingPathComponent("game")
        var gameCmakeArgs = [
            "-S", projectRoot.path, "-B", gameBuildDir.path, "-G", "Ninja",
            "-DCMAKE_BUILD_TYPE=Release",
            "-DPS2RECOMP_BUILD=\(ps2BuildDir.path)",
            "-DREO_RECOMP_CONFIG_ROOT=\(configRoot.path)",
            "-DREO_BUILD_GPU_GS=ON",
            "-DREO_PARALLEL_GS_SOURCE=\(gsDir.path)",
            "-DREO_PARALLEL_GS_BUILD=\(graphicsBuildDir.path)",
            "-DREO_RECOMP_PCH=ON",
            "-DREO_VULKAN_SDK_MIN=1.4.304",
            "-DREO_VU_SPECIALIZED_SOURCE=\(vuDir.appendingPathComponent("specialized/reo_vu_specialized_generated.cpp").path)",
            "-DREO_VU_WHOLE_SOURCE=\(wholeDir.appendingPathComponent("reo_vu_whole_registered_generated.cpp").path)",
        ]
        if isFile2 {
            gameCmakeArgs.append(contentsOf: ["-DREO_BUILD_FILE1=OFF", "-DCMAKE_CXX_FLAGS=-DREO_GAME_FILE2", "-DCMAKE_C_FLAGS=-DREO_GAME_FILE2"])
        }
        try runManaged(cmakeExe, args: gameCmakeArgs, cwd: repoRoot, env: env, log: log, registerProcess: registerProcess)
        try runManaged(cmakeExe, args: ["--build", gameBuildDir.path, "--target", profile.binaryName, "--parallel", "\(options.jobs)"], cwd: repoRoot, env: env, log: log, registerProcess: registerProcess)

        try runManaged(
            graphicsBuildDir.appendingPathComponent("macos_present_check").path,
            args: [gameBuildDir.appendingPathComponent("recomp/reo-gpu-present").path],
            cwd: repoRoot, env: checkEnv, log: log, registerProcess: registerProcess
        )

        let builtExe = gameBuildDir.appendingPathComponent("recomp/\(profile.binaryName)")
        let recordURL = buildDir.appendingPathComponent("macos-build.json")
        var record: [String: Any] = (try? Data(contentsOf: recordURL)).flatMap { try? JSONSerialization.jsonObject(with: $0) as? [String: Any] } ?? ["format": 1]
        if isFile2 {
            record["file2Iso"] = isAppUpdate ? "" : source.path
            record["file2Data"] = discDir.path
            record["file2Executable"] = builtExe.path
            record["file2GameplayValidated"] = false
        } else {
            record["iso"] = isAppUpdate ? "" : source.path
            record["data"] = discDir.path
            record["executable"] = builtExe.path
            record["gameplayValidated"] = false
            record["performanceMeasured"] = false
        }
        let recordBytes = try JSONSerialization.data(withJSONObject: record, options: [.prettyPrinted, .sortedKeys])
        try recordBytes.write(to: recordURL)

        return try packageApp(
            profile: profile,
            repoRoot: repoRoot,
            executable: builtExe,
            dataDir: discDir,
            moltenDylib: moltenDylib,
            options: options,
            log: log
        )
    }
}

// MARK: - CLI Runner (Replaces make_mac_app.py)

enum CLIRunner {
    static func printHelp() {
        print("""
        usage: MakeOutbreakApp.command [options] <iso_or_app>

        Compile a Resident Evil Outbreak PS2 ISO (or update an existing .app) into a standalone macOS App.

        options:
          -h, --help                Show this help message and exit
          -j, --jobs N              Number of parallel compiler jobs (default: CPU cores)
          -o, --output-dir DIR      Destination folder (default: /Applications)
          --cover PATH              Custom cover image (.jpg or .png) for AppIcon.icns
          --resolution {1,2,4}      Internal resolution scale: 1 (480p), 2 (2x HD), 4 (4K Ultra, default)
          --post-aa {smaa,fxaa,none} Post-processing anti-aliasing (default: smaa)
          --no-linear-filter        Use raw nearest-neighbor pixels instead of bilinear smoothing
          --windowed                Start windowed instead of fullscreen (fullscreen triggers Game Mode)
          --modern-controls         Enable Modern Controls (L2 Aim, L2+R2 Shoot, L3/Square Run)
          --keep-build-cache        Keep build-macos/ compiler cache (~1.6 GB) for faster rebuilds
          --install-deps            Auto-install missing Homebrew dependencies
        """)
    }

    static func run(args: [String]) -> Int32 {
        var options = BuildOptions(outputDir: CompilerCore.defaultOutputDir())
        var sourcePath: String?
        var i = 0

        while i < args.count {
            let arg = args[i]
            switch arg {
            case "-h", "--help":
                printHelp()
                return 0
            case "--no-linear-filter":
                options.linearFilter = false
            case "--windowed":
                options.fullscreen = false
            case "--modern-controls":
                options.modernControls = true
            case "--keep-build-cache":
                options.cleanBuildAfter = false
            case "--install-deps":
                options.autoInstallDeps = true
            case "-j", "--jobs":
                i += 1
                guard i < args.count, let n = Int(args[i]), n >= 1 else {
                    fputs("Error: --jobs requires a positive integer.\n", stderr)
                    return 2
                }
                options.jobs = n
            case "-o", "--output-dir":
                i += 1
                guard i < args.count else {
                    fputs("Error: --output-dir requires a path.\n", stderr)
                    return 2
                }
                options.outputDir = URL(fileURLWithPath: (args[i] as NSString).expandingTildeInPath)
            case "--cover":
                i += 1
                guard i < args.count else {
                    fputs("Error: --cover requires a path.\n", stderr)
                    return 2
                }
                options.customCover = URL(fileURLWithPath: (args[i] as NSString).expandingTildeInPath)
            case "--resolution":
                i += 1
                guard i < args.count, let val = Int(args[i]), let res = ResolutionOption(rawValue: val) else {
                    fputs("Error: --resolution must be 1, 2, or 4.\n", stderr)
                    return 2
                }
                options.resolution = res
            case "--post-aa":
                i += 1
                guard i < args.count, let aa = PostAAOption(rawValue: args[i]) else {
                    fputs("Error: --post-aa must be smaa, fxaa, or none.\n", stderr)
                    return 2
                }
                options.postAA = aa
            default:
                if arg.hasPrefix("-") {
                    fputs("Unknown option: \(arg)\n", stderr)
                    return 2
                }
                sourcePath = arg
            }
            i += 1
        }

        guard let src = sourcePath else {
            printHelp()
            return 2
        }

        let expanded = (src as NSString).expandingTildeInPath
        let sourceURL = URL(fileURLWithPath: expanded).standardizedFileURL
        let repoRoot = CompilerCore.resolveRepoRoot()

        do {
            let molten = try CompilerCore.ensureDependencies(autoInstall: options.autoInstallDeps) { chunk in
                print(chunk, terminator: "")
                fflush(stdout)
            }
            let built = try CompilerCore.buildOne(source: sourceURL, repoRoot: repoRoot, options: options, moltenDylib: molten) { chunk in
                print(chunk, terminator: "")
                fflush(stdout)
            }
            CompilerCore.cleanupAfterBuild(repoRoot: repoRoot, fullClean: options.cleanBuildAfter) { chunk in
                print(chunk, terminator: "")
                fflush(stdout)
            }
            print("\n=======================================================")
            print("  BUILD SUCCEEDED!")
            print("=======================================================")
            print("Application Bundle: \(built.path)")
            print("Shortcuts: F2 Filter · F3 Controls · F4 Anti-Aliasing · F11 Fullscreen")
            print("=======================================================\n")
            return 0
        } catch {
            fputs("Error: \(error.localizedDescription)\n", stderr)
            return 1
        }
    }
}

// MARK: - SwiftUI ViewModel & HIG Interface

@MainActor
final class CompilerViewModel: ObservableObject {
    @Published var file1Source: URL?
    @Published var file2Source: URL?
    @Published var customCover: URL?
    @Published var outputDir: URL

    @Published var resolution: ResolutionOption = .x4
    @Published var postAA: PostAAOption = .smaa
    @Published var linearFilter: Bool = true
    @Published var fullscreen: Bool = true
    @Published var modernControls: Bool = false
    @Published var autoInstallDeps: Bool = true
    @Published var cleanBuildAfter: Bool = true

    @Published var isBuilding: Bool = false
    @Published var statusMessage: String = ""
    @Published var errorMessage: String?
    @Published var builtApps: [URL] = []
    @Published var logText: String = ""
    @Published var showLog: Bool = false

    private var currentProcess: Process?
    private var cancelled: Bool = false
    let repoRoot: URL

    init() {
        self.repoRoot = CompilerCore.resolveRepoRoot()
        self.outputDir = CompilerCore.defaultOutputDir()
    }

    var selectedCount: Int {
        (file1Source != nil ? 1 : 0) + (file2Source != nil ? 1 : 0)
    }

    var buildButtonTitle: String {
        selectedCount > 1 ? "Build Both Mac Apps" : "Build Mac App"
    }

    func pickSource(forFile2: Bool) {
        let panel = NSOpenPanel()
        panel.title = forFile2 ? "Select File #2 ISO or Existing .app" : "Select File #1 ISO or Existing .app"
        panel.canChooseFiles = true
        panel.canChooseDirectories = false
        panel.allowsMultipleSelection = false
        var allowed: [UTType] = [.applicationBundle]
        if let isoType = UTType(filenameExtension: "iso") {
            allowed.append(isoType)
        }
        panel.allowedContentTypes = allowed
        if panel.runModal() == .OK, let url = panel.url {
            if forFile2 { file2Source = url } else { file1Source = url }
        }
    }

    func pickCover() {
        let panel = NSOpenPanel()
        panel.title = "Choose Cover Art Image (PNG, JPG, ICNS)"
        panel.allowedContentTypes = [.png, .jpeg, .icns, .image]
        panel.allowsMultipleSelection = false
        if panel.runModal() == .OK, let url = panel.url {
            customCover = url
        }
    }

    func pickOutputDir() {
        let panel = NSOpenPanel()
        panel.title = "Choose Destination Folder for .app Bundle(s)"
        panel.canChooseFiles = false
        panel.canChooseDirectories = true
        panel.canCreateDirectories = true
        panel.allowsMultipleSelection = false
        panel.directoryURL = outputDir
        if panel.runModal() == .OK, let url = panel.url {
            outputDir = url
        }
    }

    func startBuild() {
        var queue: [(label: String, source: URL)] = []
        if let s1 = file1Source { queue.append(("File #1", s1)) }
        if let s2 = file2Source { queue.append(("File #2", s2)) }
        guard !queue.isEmpty else { return }

        isBuilding = true
        cancelled = false
        errorMessage = nil
        builtApps = []
        logText = ""
        showLog = true

        let options = BuildOptions(
            resolution: resolution,
            postAA: postAA,
            linearFilter: linearFilter,
            fullscreen: fullscreen,
            modernControls: modernControls,
            autoInstallDeps: autoInstallDeps,
            cleanBuildAfter: cleanBuildAfter,
            customCover: customCover,
            outputDir: outputDir
        )
        let root = repoRoot

        DispatchQueue.global(qos: .userInitiated).async { [weak self] in
            guard let self else { return }
            let appendLog: (String) -> Void = { chunk in
                DispatchQueue.main.async { self.logText += chunk }
            }

            do {
                let molten = try CompilerCore.ensureDependencies(autoInstall: options.autoInstallDeps, log: appendLog)
                var produced: [URL] = []

                for (index, item) in queue.enumerated() {
                    let prefix = queue.count > 1 ? "[\(index + 1)/\(queue.count)] " : ""
                    DispatchQueue.main.async {
                        self.statusMessage = "\(prefix)Compiling \(item.label)…"
                        self.logText += "=== Starting \(item.label): \(item.source.lastPathComponent) ===\n"
                    }

                    let built = try CompilerCore.buildOne(
                        source: item.source,
                        repoRoot: root,
                        options: options,
                        moltenDylib: molten,
                        log: appendLog,
                        registerProcess: { proc in
                            DispatchQueue.main.async { self.currentProcess = proc }
                        }
                    )
                    produced.append(built)

                    let wasCancelled = DispatchQueue.main.sync { self.cancelled }
                    if wasCancelled {
                        DispatchQueue.main.async {
                            self.isBuilding = false
                            self.statusMessage = "Build cancelled."
                        }
                        return
                    }
                }

                CompilerCore.cleanupAfterBuild(repoRoot: root, fullClean: options.cleanBuildAfter, log: appendLog)

                DispatchQueue.main.async {
                    self.isBuilding = false
                    self.currentProcess = nil
                    self.builtApps = produced
                    self.statusMessage = produced.count > 1 ? "Both Mac apps built successfully!" : "Mac app built successfully!"
                }
            } catch {
                let wasCancelled = DispatchQueue.main.sync { self.cancelled }
                DispatchQueue.main.async {
                    self.isBuilding = false
                    self.currentProcess = nil
                    if wasCancelled {
                        self.statusMessage = "Build cancelled."
                    } else {
                        self.errorMessage = error.localizedDescription
                    }
                }
            }
        }
    }

    func cancelBuild() {
        cancelled = true
        currentProcess?.terminate()
    }
}

struct ContentView: View {
    @StateObject private var model = CompilerViewModel()

    var body: some View {
        VStack(spacing: 0) {
            Form {
                Section {
                    ISORow(
                        title: "Outbreak File #1",
                        subtitle: "NTSC-U v2.00 (SLUS-20765)",
                        url: $model.file1Source,
                        disabled: model.isBuilding,
                        onChoose: { model.pickSource(forFile2: false) }
                    )
                    ISORow(
                        title: "Outbreak File #2",
                        subtitle: "NTSC-U v1.05 (SLUS-20984)",
                        url: $model.file2Source,
                        disabled: model.isBuilding,
                        onChoose: { model.pickSource(forFile2: true) }
                    )
                } header: {
                    Text("Game Discs or Existing Apps (One or Both)")
                }

                Section {
                    Picker("Internal Resolution", selection: $model.resolution) {
                        ForEach(ResolutionOption.allCases) { option in
                            Text(option.label).tag(option)
                        }
                    }
                    Picker("Anti-Aliasing", selection: $model.postAA) {
                        ForEach(PostAAOption.allCases) { option in
                            Text(option.label).tag(option)
                        }
                    }
                    Toggle(isOn: $model.linearFilter) {
                        VStack(alignment: .leading, spacing: 2) {
                            Text("Bilinear Smoothing")
                            Text("Smooth texture filtering (toggle in-game with F2)")
                                .font(.caption)
                                .foregroundStyle(.secondary)
                        }
                    }
                    Toggle(isOn: $model.fullscreen) {
                        VStack(alignment: .leading, spacing: 2) {
                            Text("Fullscreen & Apple Game Mode")
                            Text("Launch in native fullscreen space (toggle in-game with F11)")
                                .font(.caption)
                                .foregroundStyle(.secondary)
                        }
                    }
                } header: {
                    Text("Graphics & Display")
                }
                .disabled(model.isBuilding)

                Section {
                    Toggle(isOn: $model.modernControls) {
                        VStack(alignment: .leading, spacing: 2) {
                            Text("Modern Controller Layout")
                            Text("Off = original PS2 controls · On = L2 Aim, L2+R2 Shoot, L3/Square Run (toggle with F3)")
                                .font(.caption)
                                .foregroundStyle(.secondary)
                        }
                    }
                } header: {
                    Text("Controls")
                }
                .disabled(model.isBuilding)

                Section {
                    LabeledContent("Cover Art") {
                        HStack(spacing: 8) {
                            if let cover = model.customCover {
                                Text(cover.lastPathComponent)
                                    .lineLimit(1)
                                    .truncationMode(.middle)
                                    .foregroundStyle(.primary)
                                Button {
                                    model.customCover = nil
                                } label: {
                                    Image(systemName: "xmark.circle.fill")
                                        .foregroundStyle(.secondary)
                                }
                                .buttonStyle(.plain)
                                .disabled(model.isBuilding)
                            } else {
                                Text("Default bundled cover")
                                    .foregroundStyle(.secondary)
                            }
                            Button("Choose…") {
                                model.pickCover()
                            }
                            .disabled(model.isBuilding)
                        }
                    }
                    LabeledContent("Save App To") {
                        HStack(spacing: 8) {
                            Text(model.outputDir.path)
                                .lineLimit(1)
                                .truncationMode(.middle)
                                .foregroundStyle(.secondary)
                            Button("Choose…") {
                                model.pickOutputDir()
                            }
                            .disabled(model.isBuilding)
                        }
                    }
                    Toggle(isOn: $model.autoInstallDeps) {
                        VStack(alignment: .leading, spacing: 2) {
                            Text("Auto-Install Build Tools")
                            Text("Install missing Homebrew packages (cmake, ninja, molten-vk) if needed")
                                .font(.caption)
                                .foregroundStyle(.secondary)
                        }
                    }
                    .disabled(model.isBuilding)

                    Toggle(isOn: $model.cleanBuildAfter) {
                        VStack(alignment: .leading, spacing: 2) {
                            Text("Clean Build Cache After Finish")
                            Text("Removes temporary build files (~5.8 GB) for the smallest footprint")
                                .font(.caption)
                                .foregroundStyle(.secondary)
                        }
                    }
                    .disabled(model.isBuilding)
                } header: {
                    Text("Output & Packaging")
                }

                if !model.logText.isEmpty || model.isBuilding {
                    Section {
                        DisclosureGroup("Build Log", isExpanded: $model.showLog) {
                            ScrollViewReader { proxy in
                                ScrollView {
                                    Text(model.logText)
                                        .font(.system(.caption, design: .monospaced))
                                        .frame(maxWidth: .infinity, alignment: .leading)
                                        .textSelection(.enabled)
                                        .id("logBottom")
                                }
                                .frame(height: 150)
                                .onChange(of: model.logText) { _, _ in
                                    proxy.scrollTo("logBottom", anchor: .bottom)
                                }
                            }
                        }
                    }
                }
            }
            .formStyle(.grouped)

            Divider()

            VStack(spacing: 10) {
                if let err = model.errorMessage {
                    HStack(spacing: 6) {
                        Image(systemName: "exclamationmark.triangle.fill")
                            .foregroundStyle(.red)
                        Text(err)
                            .font(.callout)
                            .foregroundStyle(.red)
                            .lineLimit(2)
                        Spacer()
                    }
                } else if !model.builtApps.isEmpty {
                    HStack(spacing: 8) {
                        Image(systemName: "checkmark.circle.fill")
                            .foregroundStyle(.green)
                        Text(model.statusMessage)
                            .font(.callout.weight(.medium))
                        Spacer()
                        Button("Reveal in Finder") {
                            NSWorkspace.shared.activateFileViewerSelecting(model.builtApps)
                        }
                    }
                }

                HStack {
                    if model.isBuilding {
                        ProgressView()
                            .controlSize(.small)
                        Text(model.statusMessage)
                            .font(.callout)
                            .foregroundStyle(.secondary)
                        Spacer()
                        Button("Cancel", role: .cancel) {
                            model.cancelBuild()
                        }
                    } else {
                        Text("In-game toggles: F2 Filter · F3 Controls · F4 Anti-Aliasing · F11 Fullscreen")
                            .font(.caption)
                            .foregroundStyle(.secondary)
                        Spacer()
                        Button(model.buildButtonTitle) {
                            model.startBuild()
                        }
                        .buttonStyle(.borderedProminent)
                        .controlSize(.large)
                        .disabled(model.selectedCount == 0)
                    }
                }
            }
            .padding(.horizontal, 20)
            .padding(.vertical, 14)
            .background(.bar)
        }
    }
}

struct ISORow: View {
    let title: String
    let subtitle: String
    @Binding var url: URL?
    let disabled: Bool
    let onChoose: () -> Void
    @State private var isTargeted = false

    var body: some View {
        LabeledContent {
            HStack(spacing: 8) {
                if let url {
                    Text(url.lastPathComponent)
                        .lineLimit(1)
                        .truncationMode(.middle)
                        .foregroundStyle(.primary)
                    Button {
                        self.url = nil
                    } label: {
                        Image(systemName: "xmark.circle.fill")
                            .foregroundStyle(.secondary)
                    }
                    .buttonStyle(.plain)
                    .disabled(disabled)
                } else {
                    Text("Drop .iso or .app…")
                        .foregroundStyle(.tertiary)
                }
                Button("Choose…", action: onChoose)
                    .disabled(disabled)
            }
        } label: {
            VStack(alignment: .leading, spacing: 2) {
                Text(title)
                Text(subtitle)
                    .font(.caption)
                    .foregroundStyle(.secondary)
            }
        }
        .padding(.vertical, 2)
        .background(
            RoundedRectangle(cornerRadius: 6)
                .strokeBorder(isTargeted ? Color.accentColor : Color.clear, lineWidth: 1.5)
        )
        .onDrop(of: [.fileURL], isTargeted: $isTargeted) { providers in
            guard !disabled, let provider = providers.first else { return false }
            provider.loadItem(forTypeIdentifier: UTType.fileURL.identifier, options: nil) { item, _ in
                if let data = item as? Data,
                   let dropped = URL(dataRepresentation: data, relativeTo: nil),
                   ["iso", "app"].contains(dropped.pathExtension.lowercased()) {
                    DispatchQueue.main.async {
                        self.url = dropped
                    }
                }
            }
            return true
        }
    }
}
