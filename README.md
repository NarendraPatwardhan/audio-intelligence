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
| `model.zig` | Model struct — kernel compilation, weight loading, runtime state |
| `pipeline.zig` | TTS and STT inference pipelines |
| `backbone.zig` | LFM2 transformer backbone (shared by main model and detokenizer) |
| `conformer.zig` | Conformer encoder for STT audio input |
| `depthformer.zig` | 6-layer transformer for generating 8 audio codebooks per timestep |
| `detokenizer.zig` | Audio codes → windowed time frames via LFM2 backbone + IRFFT |
| `layers.zig` | Shared primitives (Linear, RmsNorm, TokenEmbedding, etc.) |
| `audio.zig` | WAV I/O, mel spectrogram, resampling |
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

## Docker

Build an OCI container image with CUDA support:

```bash
# Build
bazel build //:build-oci-image --@zml//platforms:cuda

# Load into Docker
bazel run //:load-oci-image --@zml//platforms:cuda
```

Run the container (mount model weights and an output directory):

```bash
# TTS
docker run --gpus all \
  -v /path/to/model:/model -v /path/to/output:/output \
  audio-intelligence:latest \
  --mode=tts --input="Hello, how are you?" --output=/output/output.wav \
  --model=/model

# STT
docker run --gpus all \
  -v /path/to/model:/model -v /path/to/output:/output \
  audio-intelligence:latest \
  --mode=stt --input=/output/output.wav \
  --model=/model
```

The image uses [distroless/cc-debian12](https://github.com/GoogleContainerTools/distroless) as the base and compresses the binary layer with zstd level 19.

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
```

The image uses [distroless/cc-debian12](https://github.com/GoogleContainerTools/distroless) as the base and compresses the binary layer with zstd level 19.

## Using zml externally

This project uses zml as an external Bazel dependency pinned to a specific commit, with a patch applied for IRFFT output shape calculation. See [MODULE.bazel](MODULE.bazel) for the exact setup.

The project structure is based on [zml-informative-drawings](https://github.com/catwell/zml-informative-drawings) by [@catwell](https://github.com/catwell) — thanks for showing how to use zml as an external dependency!

## Porting to zml in-tree

If porting this code to live inside the zml repo as an example (under `examples/`), the IRFFT patch in `patches/zml-irfft-fix.patch` must be applied to the zml source tree first. The patch fixes an assertion and output shape calculation in `zml/tensor.zig` for the IRFFT operation. Without it, the detokenizer will produce incorrect waveform output.
