---
title: "Overview"
description: "User documentation for Izwi, open-source voice AI that runs on your machine."
sidebarTitle: "Overview"
icon: "house"
---
## What is Izwi?

Izwi is a powerful, privacy-focused audio AI platform that runs entirely on your machine. No cloud services, no API keys, no data leaving your device.

**Key capabilities:**

- **Voice Mode** — Real-time voice conversations with AI
- **Chat** — Text-based AI conversations
- **Transcription** — Convert audio to text with high accuracy
- **Voices** — Manage built-in, cloned, and designed voices
- **Text-to-Speech** — Generate natural speech from text
- **Voice Cloning** — Clone any voice from a short audio sample
- **Voice Design** — Create custom voices from text descriptions
- **Diarization** — Identify and separate multiple speakers

---

## Quick Links

| Section | Description |
|---------|-------------|
| [Getting Started](/getting-started) | Install Izwi and run your first command |
| [Installation](/installation) | Platform-specific installation guides |
| [Runtime Support Matrix](/support-matrix) | Supported OS, hardware, artifact, and API surfaces |
| [API Reference](/api) | Stable, preview, first-party, operator, and realtime HTTP/WebSocket APIs |
| [Real-time and batch workloads](/realtime-and-batch) | Run live calls and bulk jobs on one server: routes, settings and metrics |
| [Multi-tenant servers](/multi-tenant) | Serve several tenants from one server: what each tenant's records are, admin access, older records |
| [Features](/features) | Learn about each feature in detail |
| [Models](/models) | Understand and manage AI models |
| [CLI Reference](/cli) | Complete command-line reference |
| [Troubleshooting](/troubleshooting) | Common issues and solutions |

---

## System Requirements

| Requirement | Minimum | Recommended |
|-------------|---------|-------------|
| **macOS** | 13.3+ for the desktop app, 12.0+ for the terminal bundle (CPU) | 15.0+ (Metal on Apple Silicon) |
| **Linux** | Ubuntu 20.04+ | Ubuntu 22.04+ |
| **Windows** | Windows 10 | Windows 11 |
| **Browser** (web UI from `izwi-server` or Docker) | Safari 16.4, Chrome 111, Firefox 128 | Current version |
| **RAM** | 8 GB | 16 GB+ |
| **Storage** | 10 GB free | 50 GB+ free |
| **GPU** | — | Apple Silicon / NVIDIA GPU (see support matrix) |

> **Note:** Izwi uses Metal acceleration on Apple Silicon with macOS 15+ and
> falls back to CPU on older macOS. The desktop app needs macOS 13.3 or later
> because its UI requires WebKit (Safari) 16.4. NVIDIA CUDA support exists in the runtime,
> but artifact-level support varies by source build, Docker image, and release
> package. See the [Runtime Support Matrix](/support-matrix).

---

## Getting Help

- **GitHub Issues** — [Report bugs or request features](https://github.com/izwi-ai/izwi/issues)
- **Discussions** — [Ask questions and share ideas](https://github.com/izwi-ai/izwi/discussions)

---

## License

Izwi is open source software licensed under [Apache 2.0](https://github.com/izwi-ai/izwi/blob/main/LICENSE).
