# Detailed Setup Guide

This guide provides step-by-step instructions for setting up the Mandarin Orange Defect Detection system.

## Table of Contents

- [Prerequisites](#prerequisites)
- [Installation](#installation)
- [Configuration](#configuration)
- [Model Setup](#model-setup)
- [Hardware Setup](#hardware-setup)
- [Troubleshooting](#troubleshooting)
- [Advanced Configuration](#advanced-configuration)

## Prerequisites

### System Requirements

**Minimum:**
- CPU: Intel i5 or equivalent
- RAM: 8GB
- Storage: 10GB free space
- OS: Ubuntu 18.04+, Windows 10+, or macOS 10.14+

**Recommended:**
- CPU: Intel i7 or equivalent
- RAM: 16GB
- GPU: NVIDIA GPU with 6GB+ VRAM (for real-time inference)
- Storage: 20GB free space
- OS: Ubuntu 20.04+

### Software Requirements

1. **Python 3.7 or higher**
   ```bash
   python --version
   # Should output Python 3.7.x or higher
   ```

2. **Git**
   ```bash
   git --version
   ```

3. **CUDA Toolkit** (Optional, for GPU acceleration)
   - CUDA 10.2 or higher
   - cuDNN 7.6 or higher

   Verify CUDA installation:
   ```bash
   nvidia-smi
   nvcc --version
   ```

4. **Industrial Camera Drivers** (Optional, for Teli cameras)
   - USB3Vision SDK
   - GigE Vision SDK

## Installation

### Step 1: Clone the Repository

```bash
git clone https://github.com/yourusername/Mandarin-Orange-defect-detection-and-tracking-using-YOLOX.git
cd Mandarin-Orange-defect-detection-and-tracking-using-YOLOX
```

### Step 2: Initialize Git Submodules

This project uses YOLOX and motpy as git submodules:

```bash
git submodule update --init --recursive
```

Verify submodules are initialized:
```bash
ls YOLOX/
ls motpy/
# Both should show non-empty directories
```

### Step 3: Create a Virtual Environment

Using venv:
```bash
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate
```

Or using conda:
```bash
conda create -n orange-detection python=3.8
conda activate orange-detection
```

### Step 4: Install PyTorch

Install PyTorch based on your system configuration:

**For GPU (CUDA 11.3):**
```bash
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu113
```

**For GPU (CUDA 11.8):**
```bash
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu118
```

**For CPU only:**
```bash
pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
```

Verify PyTorch installation:
```python
python -c "import torch; print(torch.__version__); print('CUDA available:', torch.cuda.is_available())"
```

### Step 5: Install Project Dependencies

```bash
pip install -r requirements.txt
```

### Step 6: Install YOLOX

```bash
cd YOLOX
pip install -v -e .
cd ..
```

Verify YOLOX installation:
```python
python -c "from yolox.exp import get_exp; print('YOLOX installed successfully')"
```

### Step 7: Install motpy

```bash
cd motpy
pip install -e .
cd ..
```

Verify motpy installation:
```python
python -c "from motpy import MultiObjectTracker; print('motpy installed successfully')"
```

### Step 8: (Optional) Install Development Tools

For contributors:
```bash
pip install black flake8 mypy pytest pytest-cov isort
```

## Configuration

### Basic Configuration

1. **Copy the configuration template:**
   ```bash
   cp config.yaml config.local.yaml
   ```

2. **Edit `config.local.yaml`** to match your setup:
   ```yaml
   model:
     exp_file: "path/to/your/experiment.py"
     checkpoint: "path/to/your/checkpoint.pth"
     device: "gpu"  # or "cpu"
     confidence_threshold: 0.5
   ```

### Configuration Options

#### Model Configuration

```yaml
model:
  exp_file: "YOLOX/exps/default/yolox_s.py"  # YOLOX experiment file
  checkpoint: "weights/best_ckpt.pth"        # Model checkpoint
  device: "gpu"                              # "cpu" or "gpu"
  confidence_threshold: 0.5                  # Detection threshold (0-1)
  nms_threshold: 0.3                         # NMS threshold (0-1)
  fp16: true                                 # Use half-precision (GPU only)
```

#### Camera Configuration

**For Webcam:**
```yaml
camera:
  type: "webcam"
  webcam_id: 0
```

**For Industrial Camera:**
```yaml
camera:
  type: "teli"
  teli:
    frame_rate: 30
    trigger_mode: "off"
```

**For Video File:**
```yaml
camera:
  type: "file"
  file_path: "path/to/video.mp4"
```

#### PLC Configuration

```yaml
plc:
  enabled: true
  tcp:
    host: "192.168.0.10"
    port: 5001
    timeout: 5
```

## Model Setup

### Option 1: Use Pre-trained YOLOX Model

1. Download a pre-trained YOLOX model:
   ```bash
   mkdir -p weights
   cd weights
   # Download YOLOX-S model
   wget https://github.com/Megvii-BaseDetection/YOLOX/releases/download/0.1.1rc0/yolox_s.pth
   cd ..
   ```

2. Use the corresponding experiment file:
   ```yaml
   model:
     exp_file: "YOLOX/exps/default/yolox_s.py"
     checkpoint: "weights/yolox_s.pth"
   ```

### Option 2: Train Custom Model

For custom fruit defect detection, you'll need to:

1. **Prepare your dataset:**
   - Annotate images with bounding boxes
   - Use COCO format or Pascal VOC format
   - Organize into train/val/test splits

2. **Configure training:**
   - Create a custom experiment file in `YOLOX/exps/`
   - Define your classes (Good, Kizu, Mold, Koku)

3. **Train the model:**
   ```bash
   cd YOLOX
   python tools/train.py -f exps/custom/orange_detection.py -d 1 -b 16 --fp16
   cd ..
   ```

4. **Update config to use your model:**
   ```yaml
   model:
     exp_file: "YOLOX/exps/custom/orange_detection.py"
     checkpoint: "YOLOX_outputs/orange_detection/best_ckpt.pth"
   ```

## Hardware Setup

### Industrial Camera Setup

#### Teli Camera (USB3Vision/GigE)

1. **Install camera drivers:**
   - Download from Toshiba Teli website
   - Install USB3Vision or GigE Vision SDK

2. **Connect the camera:**
   - USB3: Connect via USB 3.0 port
   - GigE: Connect via Ethernet, configure network

3. **Configure network (for GigE):**
   ```bash
   # Set static IP on same subnet as camera
   sudo ifconfig eth0 192.168.0.100 netmask 255.255.255.0
   ```

4. **Test camera:**
   ```bash
   python -c "import pytelicam; cam = pytelicam.TeliCam(); print('Camera detected')"
   ```

### PLC Setup

1. **Network Configuration:**
   - Connect PLC to same network as computer
   - Configure PLC IP address (default: 192.168.0.10)

2. **Verify connectivity:**
   ```bash
   ping 192.168.0.10
   ```

3. **Test TCP connection:**
   ```python
   import socket
   s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
   s.connect(('192.168.0.10', 5001))
   s.close()
   print('PLC connection successful')
   ```

## Troubleshooting

### Common Issues

#### 1. Submodules Not Initialized

**Problem:** Empty YOLOX or motpy directories

**Solution:**
```bash
git submodule update --init --recursive
```

#### 2. CUDA Out of Memory

**Problem:** RuntimeError: CUDA out of memory

**Solutions:**
- Reduce input size: `--tsize 416`
- Enable FP16: `--fp16`
- Use smaller model: Use YOLOX-nano or YOLOX-tiny

#### 3. Import Errors

**Problem:** ModuleNotFoundError: No module named 'yolox'

**Solution:**
```bash
cd YOLOX
pip install -v -e .
cd ..
```

#### 4. Camera Not Detected

**Problem:** Camera not found or no frames captured

**Solutions:**
- Check camera connection
- Verify driver installation
- Check permissions: `sudo chmod 666 /dev/video0`
- Test with different camera ID: `--camid 1`

#### 5. PLC Connection Failed

**Problem:** Connection refused or timeout

**Solutions:**
- Verify PLC IP and port
- Check network connectivity: `ping 192.168.0.10`
- Check firewall settings
- Verify PLC is listening on specified port

#### 6. Low FPS Performance

**Problem:** Slow inference speed

**Solutions:**
- Use GPU: `--device gpu`
- Enable FP16: `--fp16`
- Reduce resolution: `--tsize 416`
- Use smaller model (YOLOX-tiny)
- Enable model fusion: `--fuse`

### Getting Help

If you encounter issues not covered here:

1. Check the [GitHub Issues](https://github.com/yourusername/Mandarin-Orange-defect-detection-and-tracking-using-YOLOX/issues)
2. Review the [FAQ](#faq)
3. Open a new issue with:
   - Error message
   - System information
   - Steps to reproduce

## Advanced Configuration

### Custom Class Names

Edit `config.yaml` to customize defect classes:

```yaml
conveyor:
  class_names:
    0: "Grade A"
    1: "Surface Damage"
    2: "Fungal Infection"
    3: "Color Defect"
```

### Performance Tuning

```yaml
performance:
  warmup_iterations: 10
  benchmark: true
  skip_frames: 0  # Process every Nth frame (0 = all frames)
```

### Custom Visualization

```yaml
visualization:
  bbox:
    thickness: 3
    colors:
      0: [0, 255, 0]    # BGR format
      1: [0, 165, 255]
      2: [0, 0, 255]
      3: [255, 255, 0]
  trail:
    enabled: true
    length: 30
```

### Logging Configuration

```yaml
logging:
  level: "DEBUG"
  log_to_file: true
  log_file: "logs/detection.log"
```

## Verification

After setup, verify everything works:

```bash
# Test with demo image
python Inference-detection-tracking.py image \
    --path demo_output.png \
    --exp_file YOLOX/exps/default/yolox_s.py \
    --ckpt weights/yolox_s.pth \
    --conf 0.5 \
    --device cpu \
    --save_result
```

If successful, you should see output in `YOLOX_outputs/`.

## Next Steps

- Review the [README.md](README.md) for usage examples
- Check [CONTRIBUTING.md](CONTRIBUTING.md) if you want to contribute
- Explore the `examples/` directory for sample scripts

## FAQ

**Q: Can I use this with other object detection models?**
A: Currently, the system is designed for YOLOX. Adapting to other models would require code modifications.

**Q: What frame rate can I expect?**
A: With GPU and FP16, you can achieve ~30 FPS. CPU-only is slower (~5 FPS).

**Q: Can I detect other fruits or defects?**
A: Yes, but you'll need to train a custom model on your specific dataset.

**Q: Is a GPU required?**
A: No, but it's highly recommended for real-time performance.

**Q: How do I update the submodules?**
A:
```bash
git submodule update --remote --merge
```
