# Mandarin Orange Defect Detection and Tracking using YOLOX

A real-time computer vision system for detecting and tracking defective fruits on conveyor belts using YOLOX object detection and multi-object tracking. Designed for industrial quality control applications in fruit processing facilities.

## Features

- **Real-time Defect Detection**: Leverages YOLOX for high-speed, accurate detection of fruit defects
- **Multi-Object Tracking**: Tracks individual fruits across video frames using motpy
- **Defect Classification**: Identifies multiple defect types:
  - Good (standard) fruits
  - Scratches/damage (kizu)
  - Mold defects
  - Discoloration (koku)
- **Industrial Camera Support**: Compatible with Teli industrial cameras (USB3Vision/GigE)
- **PLC Integration**: TCP socket communication for conveyor control systems
- **Position Mapping**: Maps detected defects to 16 conveyor positions
- **Multiple Output Formats**:
  - CSV tracking data export
  - Video output with visualization
  - Individual frame extraction
- **Performance Optimization**: Supports GPU acceleration and FP16 inference

## System Architecture

```
┌─────────────────┐
│  Camera Input   │ (Teli Industrial Camera / Video / Webcam)
└────────┬────────┘
         │
         ▼
┌─────────────────┐
│  YOLOX Detector │ (Fruit & Defect Detection)
└────────┬────────┘
         │
         ▼
┌─────────────────┐
│  MOT Tracker    │ (Multi-Object Tracking)
└────────┬────────┘
         │
         ▼
┌─────────────────┐
│ Position Mapper │ (16 Conveyor Positions)
└────────┬────────┘
         │
         ├─────────────┬──────────────┬──────────────┐
         ▼             ▼              ▼              ▼
    ┌────────┐   ┌──────────┐   ┌─────────┐   ┌─────────┐
    │  CSV   │   │   Video  │   │  Frames │   │   PLC   │
    │ Export │   │  Output  │   │  Output │   │ (TCP)   │
    └────────┘   └──────────┘   └─────────┘   └─────────┘
```

## Requirements

- Python 3.7+
- CUDA-compatible GPU (optional, for acceleration)
- Industrial camera (optional, for production use)

### Dependencies

See [requirements.txt](requirements.txt) for a complete list of dependencies.

Key packages:
- PyTorch >= 1.7.0
- OpenCV >= 4.5.0
- YOLOX
- motpy
- pytelicam (for industrial cameras)
- loguru

## Installation

### 1. Clone the Repository

```bash
git clone https://github.com/yourusername/Mandarin-Orange-defect-detection-and-tracking-using-YOLOX.git
cd Mandarin-Orange-defect-detection-and-tracking-using-YOLOX
```

### 2. Initialize Submodules

This project uses YOLOX and motpy as git submodules:

```bash
git submodule update --init --recursive
```

### 3. Install Dependencies

```bash
pip install -r requirements.txt
```

### 4. Install YOLOX

```bash
cd YOLOX
pip install -v -e .
cd ..
```

For detailed setup instructions, see [SETUP.md](SETUP.md).

## Quick Start

### Image Detection

Process a single image:

```bash
python Inference-detection-tracking.py image \
    --path /path/to/image.jpg \
    --exp_file /path/to/experiment.py \
    --ckpt /path/to/checkpoint.pth \
    --conf 0.5 \
    --save_result
```

### Video Processing

Process a video file:

```bash
python Inference-detection-tracking.py video \
    --path /path/to/video.mp4 \
    --exp_file /path/to/experiment.py \
    --ckpt /path/to/checkpoint.pth \
    --conf 0.5 \
    --save_result \
    --save_csv
```

### Real-time Camera Processing

Process real-time camera feed with PLC integration:

```bash
python Inference-detection-tracking.py webcam \
    --camid 0 \
    --exp_file /path/to/experiment.py \
    --ckpt /path/to/checkpoint.pth \
    --conf 0.5 \
    --device gpu \
    --save_csv \
    --send_data
```

## Configuration

### Command-Line Arguments

| Argument | Type | Default | Description |
|----------|------|---------|-------------|
| `demo` | str | image | Demo type: `image`, `video`, or `webcam` |
| `--path` | str | - | Path to input image or video |
| `--camid` | int | 0 | Camera device ID |
| `--exp_file` | str | - | YOLOX experiment configuration file |
| `--ckpt` | str | - | Model checkpoint file path |
| `--device` | str | cpu | Device: `cpu` or `gpu` |
| `--conf` | float | 0.3 | Detection confidence threshold |
| `--nms` | float | 0.3 | NMS threshold |
| `--save_result` | flag | False | Save output video/images |
| `--save_frame` | flag | False | Save individual frames |
| `--save_csv` | flag | False | Save CSV tracking data |
| `--send_data` | flag | False | Send data to PLC via TCP |
| `--fp16` | flag | False | Use FP16 precision for inference |
| `--fuse` | flag | False | Fuse conv and bn layers |

### PLC Configuration

By default, the system connects to:
- **IP Address**: 192.168.0.10
- **Port**: 5001

To modify these settings, edit the configuration in `config.yaml` (see [Configuration Guide](SETUP.md#configuration)).

## Output Formats

### CSV Export

When using `--save_csv`, the system generates CSV files with:
- Frame number
- Object ID
- Class ID
- Bounding box coordinates
- Confidence score
- Conveyor position (1-16)

### Video Output

When using `--save_result`, generates:
- Annotated video with bounding boxes
- Object IDs and class labels
- Tracking trails

## Industrial Integration

### Conveyor Position Mapping

The system maps detected defects to 16 positions along the conveyor belt based on Y-axis coordinates. This enables precise rejection mechanisms in production lines.

### PLC Communication

Defect positions are transmitted to the PLC via TCP socket for automated sorting and rejection.

## Performance

- **Detection Speed**: ~30 FPS (GPU, FP16)
- **Camera Input**: 30 FPS at 1440x1080
- **Latency**: < 50ms (detection + tracking)

## Demo

Example output visualization:

![Demo Output](demo_output.png)

Sample video: [Result_Trim.mp4](Result_Trim.mp4)

## Project Structure

```
.
├── Inference-detection-tracking.py  # Main application
├── YOLOX/                           # YOLOX submodule
├── motpy/                           # Multi-object tracking submodule
├── requirements.txt                 # Python dependencies
├── config.yaml                      # Configuration file
├── demo_output.png                  # Example output image
├── Result_Trim.mp4                  # Example output video
├── README.md                        # This file
├── SETUP.md                         # Detailed setup guide
└── CONTRIBUTING.md                  # Contribution guidelines
```

## Troubleshooting

### Submodules Not Initialized

If you see empty `YOLOX/` or `motpy/` directories:

```bash
git submodule update --init --recursive
```

### Camera Not Detected

For Teli industrial cameras, ensure:
1. Camera drivers are installed
2. Camera is connected via USB3 or GigE
3. Proper permissions are set

### CUDA Out of Memory

Try:
1. Reduce batch size
2. Use `--fp16` for half-precision inference
3. Lower input resolution with `--tsize`

## Contributing

Contributions are welcome! Please see [CONTRIBUTING.md](CONTRIBUTING.md) for guidelines.

## License

This project is licensed under the MIT License - see [LICENSE](LICENSE) file for details.

## Citation

If you use this project in your research, please cite:

```bibtex
@software{mandarin_defect_detection,
  title={Mandarin Orange Defect Detection and Tracking using YOLOX},
  author={Your Name},
  year={2024},
  url={https://github.com/yourusername/Mandarin-Orange-defect-detection-and-tracking-using-YOLOX}
}
```

## Acknowledgments

- [YOLOX](https://github.com/Megvii-BaseDetection/YOLOX) - Object detection framework
- [motpy](https://github.com/wmuron/motpy) - Multi-object tracking library

## Contact

For questions or support, please open an issue on GitHub.
