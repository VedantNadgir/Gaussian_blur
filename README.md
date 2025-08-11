# Colored Gaussian Blur (CUDA + OpenCV)

**Single-file CUDA implementation** of a separable-ish (tile-based) Gaussian blur applied per color channel.  
Performs convolution on the GPU using shared memory and a constant-memory kernel for fast access. Written to be used with OpenCV for I/O and display.

## Features
- Per-channel Gaussian blur for color images (RGB).
- GPU-accelerated convolution with shared memory tiling and constant memory kernel.
- Configurable kernel dimension (`kDim`) — defaults to 5.
- Outputs preview window and writes result to `blurred_result.jpg`.

## Tech stack
- C++ (host) + CUDA (device)
- OpenCV (image I/O and display)
- `nvcc` (NVIDIA CUDA compiler)

## Files
- `gaussian_blur.cu` — main CUDA + host program (single-file).
- `README.md` — this file.

## Build (Linux / WSL / macOS with NVIDIA)
Ensure that the CUDA Toolkit and OpenCV (with development headers) are installed.

Example build command (using `pkg-config` for OpenCV):
```bash
nvcc -O3 gaussian_blur.cu -o gaussian_blur `pkg-config --cflags --libs opencv4` -std=c++11
