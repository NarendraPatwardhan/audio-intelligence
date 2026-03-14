# audio-intelligence

Speech-to-text and text-to-speech inference for [LFM2.5-Audio-1.5B](https://huggingface.co/LiquidAI/LFM2.5-Audio-1.5B), built with [zml](https://github.com/zml/zml) and Zig.

> **License note:** The LFM2.5-Audio model weights are released under LiquidAI's [custom license](https://huggingface.co/LiquidAI/LFM2.5-Audio-1.5B/blob/main/LICENSE). This repository (the inference code) is Apache 2.0. See [LICENSE](LICENSE).

## Architecture

```
TTS: text → tokenize → embed → LFM2 backbone → LM head (text tokens)
                                               → depthformer (8 audio codes)
     audio codes → detokenizer → IRFFT → overlap-add → WAV

STT: WAV → mel spectrogram → conformer encoder → LFM2 backbone → LM head → text
```

| Module | Purpose |
|---|---|
| `main.zig` | CLI entry point, argument parsing, platform init |
| `server.zig` | HTTP server with OpenAI-compatible Audio API |
| `model.zig` | Model struct — kernel compilation, weight loading, runtime state |
| `pipeline.zig` | TTS and STT inference pipelines |
| `backbone.zig` | LFM2 transformer backbone (shared by main model and detokenizer) |
| `conformer.zig` | Conformer encoder for STT audio input |
| `depthformer.zig` | 6-layer transformer for generating 8 audio codebooks per timestep |
| `detokenizer.zig` | Audio codes → windowed time frames via LFM2 backbone + IRFFT |
| `layers.zig` | Shared primitives (Linear, RmsNorm, TokenEmbedding, etc.) |
| `audio.zig` | WAV I/O, mel spectrogram, resampling, in-memory encoding/decoding |
| `config.zig` | HuggingFace config.json parsing |

## Prerequisites

- Bazel 8.x
- NVIDIA GPU with CUDA support
- Model weights downloaded locally or available via HuggingFace

## Usage

```bash
# Text-to-Speech
bazel run //:audio-intelligence --@zml//platforms:cuda -- \
  --mode=tts --input="Hello, how are you?" --output=output.wav

# Speech-to-Text
bazel run //:audio-intelligence --@zml//platforms:cuda -- \
  --mode=stt --input=output.wav
```

The `--@zml//platforms:cuda` flag is a Bazel build setting that targets CUDA. Omit it to use CPU.

### Options

| Flag | Default | Description |
|---|---|---|
| `--model` | `hf://LiquidAI/LFM2.5-Audio-1.5B` | HuggingFace repo or local path |
| `--mode` | `tts` | `tts` or `stt` |
| `--input` | *(required)* | Text string (TTS) or WAV file path (STT) |
| `--output` | `output.wav` | Output WAV path (TTS) |
| `--voice` | `US male voice` | Voice description for TTS |
| `--max-tokens` | 2048 (TTS) / 512 (STT) | Max generation tokens |
| `--seqlen` | 2048 | Backbone sequence length |
| `--seed` | 42 | RNG seed for sampling |
| `--backend` | auto | Attention backend (`vanilla`, `cuda_fa2`, `cuda_fa3`) |

## Server

The server binary exposes TTS and STT as REST endpoints, inspired by the OpenAI Audio API. It pre-initializes a pool of model instances at startup and routes requests to available workers.

```bash
bazel run //:audio-intelligence-server --@zml//platforms:cuda -- \
  --model=/path/to/model --port=8080
```

### Server options

| Flag | Default | Description |
|---|---|---|
| `--model` | `hf://LiquidAI/LFM2.5-Audio-1.5B` | HuggingFace repo or local path |
| `--host` | `0.0.0.0` | Listen address |
| `--port` | `8080` | Listen port |
| `--workers` | `1` | Number of model instances in the pool |
| `--seqlen` | `2048` | Backbone sequence length |
| `--seed` | `42` | RNG seed |
| `--backend` | auto | Attention backend (`vanilla`, `cuda_fa2`, `cuda_fa3`) |

### API endpoints

#### `GET /health`

```bash
curl http://localhost:8080/health
# {"status":"ok","workers":{"total":1,"available":1}}
```

#### `GET /v1/models`

```bash
curl http://localhost:8080/v1/models
# {"data":[{"id":"lfm2.5-audio-1.5b","object":"model","owned_by":"liquidai"}]}
```

#### `POST /v1/audio/speech` — Text-to-Speech

Request JSON with `input` (required) and optional `voice`, `max_tokens`. Returns `audio/wav`.

```bash
curl -X POST http://localhost:8080/v1/audio/speech \
  -H "Content-Type: application/json" \
  -d '{"input": "Hello, how are you?"}' \
  --output output.wav
```

#### `POST /v1/audio/transcriptions` — Speech-to-Text

Accepts raw `audio/wav` body or `multipart/form-data` with a `file` field. Returns JSON.

```bash
# Raw WAV body
curl -X POST http://localhost:8080/v1/audio/transcriptions \
  -H "Content-Type: audio/wav" \
  --data-binary @output.wav
# {"text":"Hello, how are you?"}

# Multipart form-data (OpenAI-compatible)
curl -X POST http://localhost:8080/v1/audio/transcriptions \
  -F file=@output.wav
# {"text":"Hello, how are you?"}
```

### Docker

Build an OCI container image:

```bash
# Build
bazel build //:build-oci-image --@zml//platforms:cuda

# Load into Docker
bazel run //:load-oci-image --@zml//platforms:cuda
```

Run the container:

```bash
docker run --gpus all -p 8080:8080 \
  -v /path/to/model:/model \
  audio-intelligence:latest \
  --model=/model
```

The image runs the server binary and uses [distroless/cc-debian12](https://github.com/GoogleContainerTools/distroless) as the base, compressed with zstd level 19.

## Tested with

GTX 1660 Ti (6GB). On this GPU, `cuda_fa2`/`cuda_fa3` are not supported (requires sm_80+), so `--backend=vanilla` is needed. Sequence length is also reduced to fit in VRAM:

```bash
# TTS
bazel run //:audio-intelligence --@zml//platforms:cuda -- \
  --mode=tts \
  --input="Hello, how are you?" \
  --output=/tmp/output.wav \
  --model=/tmp/lfm-model \
  --backend=vanilla \
  --seqlen=256

# STT (round-trip from TTS output)
bazel run //:audio-intelligence --@zml//platforms:cuda -- \
  --mode=stt \
  --input=/tmp/output.wav \
  --model=/tmp/lfm-model \
  --backend=vanilla \
  --seqlen=256

# Server
bazel run //:audio-intelligence-server --@zml//platforms:cuda -- \
  --model=/tmp/lfm-model \
  --port=8090 \
  --backend=vanilla \
  --seqlen=256
```

## Using zml externally

This project uses zml as an external Bazel dependency pinned to a specific commit, with a patch applied for IRFFT output shape calculation. See [MODULE.bazel](MODULE.bazel) for the exact setup.

The project structure is based on [zml-informative-drawings](https://github.com/catwell/zml-informative-drawings) by [@catwell](https://github.com/catwell) — thanks for showing how to use zml as an external dependency!

## Porting to zml in-tree

If porting this code to live inside the zml repo as an example (under `examples/`), the IRFFT patch in `patches/zml-irfft-fix.patch` must be applied to the zml source tree first. The patch fixes an assertion and output shape calculation in `zml/tensor.zig` for the IRFFT operation. Without it, the detokenizer will produce incorrect waveform output.
