<p align="center">
  <img src="media/icons/file1-icon.jpg" width="140" alt="Resident Evil Outbreak" />
  &nbsp;&nbsp;&nbsp;&nbsp;
  <img src="media/icons/file2-icon.jpg" width="140" alt="Resident Evil Outbreak File #2" />
</p>

<h1 align="center">REO-macOS</h1>

<p align="center">
  Turn <em>Resident Evil Outbreak</em> PS2 ISOs into standalone Apple Silicon macOS apps via static arm64-to-Metal recompilation, with no emulators or Wine.
</p>

<p align="center">
  <img src="https://img.shields.io/badge/macOS-14.0%2B%20%7C%20Apple%20Silicon-black?logo=apple" alt="macOS 14.0+ | Apple Silicon" />
  <a href="LICENSE"><img src="https://img.shields.io/badge/license-GPL--3.0-green" alt="GPL-3.0 License" /></a>
</p>

---

## What it does

- **Native Swift compiler app:** Open `MakeOutbreakApp.command` to launch **Outbreak Compiler**, build File #1, File #2, or both (or drop an existing `.app` to update without the ISO), and install directly to `/Applications`.
- **4K supersampling & SMAA:** Renders at `4×` internal resolution by default with hardware SMAA, bilinear filtering toggle, and automatic cursor hiding when idle.
- **macOS Game Mode:** Launches in native fullscreen so macOS 14+ automatically enables Game Mode and low-latency controller scheduling.
- **ISO-independent bundle (~4.1 GB):** Uses `REO_GAME_PAK=1` and post-build size stripping (`-Osize`, `strip -rSTx`) so the `.iso` is not duplicated inside the `.app` and can be deleted after building. Saves live in `~/Library/Application Support/OutbreakRecomp/`.

## Supported ISOs

Provide your own legally dumped NTSC-U disc image (no game data or ISOs are included):

- **Resident Evil Outbreak (File #1):** NTSC-U v2.00 (`SLUS-20765`)
- **Resident Evil Outbreak File #2:** NTSC-U v1.05 (`SLUS-20984`)

## Install

Requires an Apple Silicon Mac (macOS 14+ for the compiler GUI; macOS 12+ for the generated game app), Xcode Command Line Tools (`xcode-select --install`), and Homebrew build tools:

```zsh
brew install cmake ninja glslang spirv-tools molten-vk vulkan-headers
git clone https://github.com/passs0/REO-macOS.git && cd REO-macOS
./MakeOutbreakApp.command
```

Or build or update an existing `.app` from the command line:

```zsh
./MakeOutbreakApp.command "/path/to/Resident Evil Outbreak.iso"
./MakeOutbreakApp.command "/Applications/Resident Evil Outbreak.app"
# Optional flags: --modern-controls | --resolution 2 | --cover "/path/to/art.jpg" | -o ~/Desktop
```

*(Pass `--install-deps` if you want the compiler script to install Homebrew dependencies automatically. CMake also auto-detects Homebrew `vulkan-headers` and `molten-vk` paths on both Apple Silicon (`/opt/homebrew/opt`) and Intel (`/usr/local/opt`) Macs.)*

## Controls & Shortcuts

- **`F1`:** Open/close native macOS Overlay (Settings & Live Cheats)
- **`F2`:** Toggle bilinear smoothing
- **`F3`:** Switch between original PS2 controls and Modern Controls (`L2` aim, `L2+R2` shoot, `L3` run)
- **`F4`:** Toggle SMAA anti-aliasing
- **`F11` / `Ctrl+Cmd+F`:** Toggle native fullscreen / Apple Game Mode

Connected PS4, PS5, Xbox, and Switch Pro controllers work out of the box. Keyboard defaults: `WASD` move, `Q` run, `Space` action/confirm, `2` aim, `E` back, `R` inventory, `4` tackle, `1`/`3` switch target, Arrow keys callouts, `Return` pause, `Delete` map.

## Cheats

Create a plain text file (for example `~/Library/Application Support/OutbreakRecomp/cheats.txt`) starting with `REO-CHEATS-2` and any built-ins you want (`health`, `infection`, `ammo`, `unlock`, `points`, `escape`), then launch with `REO_CHEATS_FILE`:

```zsh
REO_CHEATS_FILE="$HOME/Library/Application Support/OutbreakRecomp/cheats.txt" open "/Applications/Resident Evil Outbreak.app"
```

## Credits

- Upstream [Ninjacornix/reo](https://github.com/Ninjacornix/reo), [PS2Recomp](https://github.com/sp00nznet/PS2Recomp), [paraLLEl-GS](https://github.com/Arntzen-Software/parallel-gs), [Granite](https://github.com/Themaister/Granite), and [MoltenVK](https://github.com/KhronosGroup/MoltenVK).
- Built with [Google Antigravity](https://antigravity.google) — native Swift macOS compiler, Metal integration, Game Mode/cursor polish, and ISO-independent packaging on top of upstream `reo`, steered and playtested by hand.

## License

[GPL-3.0](LICENSE)
