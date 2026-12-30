<p align="center">
  <img src="docs/images/logo.png" width="88" height="88" alt="Quip Voice Logo" />
</p>

<h1 align="center">Quip Voice</h1>

<p align="center">
  Minimalist, 100% offline streaming voice dictation for Apple Silicon macOS with continuous post-edit learning.
</p>

<p align="center">
  <strong>English</strong> &nbsp;·&nbsp; <a href="README.pt-BR.md">Ler em Português (BR)</a>
</p>

---

## Why Quip Voice

Hold **Left Option** anywhere on your Mac, speak naturally, and release. Quip transcribes locally with [TinyASR](https://huggingface.co/TelegramMessenger/TinyASR) (Zipformer INT4), pastes directly into the focused field (or saves to `Cmd+V`), and learns from any word you fix right after pasting.

Built in **[Blood](https://github.com/anomalyco/blood)** with a thin native Objective-C bridge for macOS Metal, CoreAudio, and Accessibility. Inspired by [Hex](https://github.com/anomalyco/hex), [Handy](https://github.com/cjpais/Handy), and ported from [HexDroid](https://github.com/Emansecio/HexDroid).

<p align="center">
  <img src="docs/images/overlay-pill.png" width="148" alt="Quip transparent floating dictation pill" />
</p>

## How It Works

<p align="center">
  <img src="docs/images/architecture-flow.png" width="760" alt="Quip Voice offline Apple Silicon streaming pipeline" />
</p>

- **Hold Left Option:** Global `CGEventTap` wakes the transparent `118 × 30 pt` floating pill without stealing focus.
- **Zero-alloc capture:** Reused 16 kHz `AudioQueue` streams 16 ms chunks into a pre-allocated SPSC ring buffer.
- **Local streaming ASR:** TinyASR runs on Apple Silicon P-cores via GCD with Silero VAD, TinyLID, and TinyPar.
- **Continuous memory:** Editing a pasted word within 20 seconds teaches Quip automatically via phonetic diffing and feeds directly into TinyASR's BPE beam biasing.
- **Instant delivery:** Pastes into the focused input or falls back to `Cmd+V` while saving every transcript to History.

## Performance & Footprint

<p align="center">
  <img src="docs/images/performance-metrics.png" width="680" alt="Quip Voice measured Apple Silicon performance metrics" />
</p>

- **~16 ms warm audio start** using reused `AudioQueue` (down from 2,424 ms on cold `AVAudioEngine`).
- **120 Hz ProMotion HUD** driven by continuous `dt` spring physics while recording and zero wakeups when idle.
- **73 MB standby footprint** when closed to the menu bar, unloading main Metal surfaces and purging malloc magazines after TinyASR hibernates.
- **Zero cloud calls:** audio, models, history, and learned vocabulary stay strictly on your Mac.

## Interface

Clean dark interface built with Blood's native Metal renderer across four focused screens: **Settings**, **Models**, **History**, and **Memory**.

<p align="center">
  <img src="docs/images/screen-settings.png" width="46%" alt="Quip Settings" />
  &nbsp;
  <img src="docs/images/screen-models.png" width="46%" alt="Quip Models" />
</p>

## Code Structure

- `src/platform/`: Thin macOS bridge (`quip_bridge.m`, `quip_bridge.h`, `bridge_ffi.blood`) for AudioQueue, `CGEventTap`, Accessibility paste/edit watcher, menu bar, and TinyASR worker queue.
- `src/memory/`: Offline continuous-learning lexicon, phonetic PT/EN diffing, compound rescue, and 3-tier BPE context biasing.
- `src/dictation/`: Context-aware punctuation, filler cleanup, and smart capitalization.
- `src/state/`: Local JSON persistence for config, transcription history, and TinyASR model packs.
- `src/ui/`: Luminous dark theme tokens, 4-tab desktop shell, and the transparent `OverlayHud` pill.

## Build & Run (Apple Silicon macOS)

Requires macOS 15+ on Apple Silicon and the [Blood](https://github.com/anomalyco/blood) toolchain (`blood` in `PATH`). Bundled `en-es-it-pt` INT4 TinyASR weights and static library are included for one-command local builds.

```bash
export PATH="$HOME/.blood/bin:$PATH"
blood check
blood test
bash scripts/bundle_app.sh
open dist/Quip.app
```

On first launch, grant **Microphone**, **Accessibility**, and **Input Monitoring** inside **Settings**. If you have a local Keychain signing identity, `bundle_app.sh` signs with it automatically so macOS preserves permissions across rebuilds.

## License

MIT, see [LICENSE](LICENSE).
