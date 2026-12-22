<div align="center">

<img src="fastlane/metadata/android/en-US/images/icon.png" alt="Murmur icon" width="88" />

# Murmur

**On-device voice dictation for Android. Keep your keyboard.**

[Download the latest APK](https://github.com/freQuensy23-coder/murmur/releases/latest) · [Obtainium](https://apps.obtainium.imranr.dev/redirect?r=obtainium://add/https://github.com/freQuensy23-coder/murmur) · [По-русски](README.ru.md)

<img src="docs/readme/demo.gif" alt="Murmur dictating into Google Messages in Airplane Mode" width="760" />

</div>

Tap the floating bubble in any app, speak, and tap again: the text goes into the field you were typing in. Speech recognition, optional screen reading and the cleanup model run on the phone. Once the models are downloaded, dictation needs no internet.

## What it does

- **Keeps your keyboard.** The bubble floats over Google Messages, Telegram, Gmail or any other app; Gboard or Samsung Keyboard stays.
- **Offline dictation.** Audio and screen text are processed on the phone. The network is used only for model downloads (Hugging Face, GitHub), the Update button in Settings (GitHub Releases) and the dataset upload, if you turn it on (below).
- **Cleanup model.** A local fine-tuned model adds punctuation, removes filler words and can use names it reads on the screen. It can also change or drop words: Murmur does not filter its answer. History keeps the original transcript next to the final text.
- **Screen context.** Optional and on by default. The screen text the cleanup saw is stored with the History entry on the phone and deleted with it (7 days by default).
- **Models.** Choose speech and cleanup models, benchmark them on your phone (CPU, GPU, Qualcomm NPU). When a newer version of an installed model is published, Models shows **Update available**; the installed version keeps working until the new one is downloaded and checked.
- **Dataset (opt-in).** In History, **Add to dataset** keeps an entry and uploads it once a day to the owner's training dataset. Nothing is uploaded until an upload key is entered in Settings → Dataset.

## Install

Requires **Android 14 or newer**.

1. Download the signed `murmur-vX.Y.Z-release.apk` from [the latest release](https://github.com/freQuensy23-coder/murmur/releases/latest), or add the repository to [Obtainium](https://apps.obtainium.imranr.dev/redirect?r=obtainium://add/https://github.com/freQuensy23-coder/murmur). Later versions: Settings → **Update**.
2. Allow the microphone, the floating bubble and the accessibility service (it inserts the text).
3. Pick a model pack and download it on Wi-Fi: **Speech + Murmur Cleanup** (recommended, Qwen3.5 2B), **Lighter and faster** (Qwen3.5 0.8B) or **Speech only** (no cleanup).
4. Try a sentence in the practice field, then tap the bubble in any app.

## Inside the app

<p align="center">
  <img src="docs/readme/gallery.webp" alt="Murmur screens: Welcome, Practice and Models" width="760" />
</p>

- **History:** play the recording, compare the original and the final text, Retry or Re-polish with the models now selected.
- **Models:** download, update, switch and benchmark models.
- **Settings:** screen context, cleanup style per app, the prompt, app updates, the dataset key.

## Models

| Stage | Default | Also in the app |
| --- | --- | --- |
| Speech | Parakeet TDT 0.6B v3 (Qualcomm NPU on Snapdragon 8 Elite, else CPU); GigaAM v3 RNN-T when Russian is the only language | Nemotron, Whisper, Qwen3-ASR, T-one |
| Voice activity | Silero VAD v5 | |
| Cleanup | Murmur Cleanup (Qwen3.5 2B), fine-tuned on dataset v3.1, Q4_0 GGUF via llama.cpp | Murmur Cleanup Qwen3.5 0.8B and LFM3 1.7B, stock Qwen and LFM models |
| Screen reading | PP-OCRv6 tiny detector + PP-OCRv5 Cyrillic recogniser, CPU | NPU versions, off by default |

The full list, sources and checksums are in the [model catalog](core/catalog/src/main/resources/catalog/catalog.json).

## What has been tested

No acceptance run on the Galaxy Z Fold7, the target phone, is recorded yet ([device checklist](docs/DEVICE_CHECKLIST.md)). An earlier test build (November 2026, before the fine-tuned models) was checked on a streamed Galaxy S25 Ultra with a prerecorded clip and Samsung Keyboard: the text was inserted 815 ms after stop with cleanup on. The microphone, the bubble by hand and Fold7 behaviour were not part of that run. Every release passes the unit tests in CI. Details: [status](docs/STATUS.md).

## Documentation

[Status](docs/STATUS.md) · [Architecture](docs/ARCHITECTURE.md) · [Build from source](docs/dev/BUILD.md) · [Device checklist](docs/DEVICE_CHECKLIST.md)

[Apache-2.0](LICENSE) · [Third-party notices](THIRD_PARTY_NOTICES.md). Downloadable models keep their own licences.
