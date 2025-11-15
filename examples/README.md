# Examples

This directory contains example scripts and configurations for using the Mandarin Orange Defect Detection system.

## Quick Start Examples

### 1. Basic Image Detection

The simplest way to test the system with a single image:

```bash
python ../Inference-detection-tracking.py image \
    --path sample_image.jpg \
    --exp_file ../YOLOX/exps/default/yolox_s.py \
    --ckpt ../weights/yolox_s.pth \
    --conf 0.5 \
    --save_result
```

### 2. Video Processing

Process a video file and save results:

```bash
python ../Inference-detection-tracking.py video \
    --path sample_video.mp4 \
    --exp_file ../YOLOX/exps/default/yolox_s.py \
    --ckpt ../weights/yolox_s.pth \
    --conf 0.5 \
    --save_result \
    --save_csv
```

### 3. Real-time Webcam

Run real-time detection with webcam:

```bash
python ../Inference-detection-tracking.py webcam \
    --camid 0 \
    --exp_file ../YOLOX/exps/default/yolox_s.py \
    --ckpt ../weights/yolox_s.pth \
    --conf 0.5 \
    --device gpu
```

## Advanced Examples

### 4. Production Line Setup (run_production.sh)

Full production setup with PLC integration:

```bash
bash run_production.sh
```

See [run_production.sh](run_production.sh) for the complete script.

### 5. Batch Processing (batch_process.py)

Process multiple images or videos in batch:

```bash
python batch_process.py --input_dir ./input_images --output_dir ./output
```

### 6. Custom Configuration (config_example.yaml)

Use custom configuration file:

```bash
python run_with_config.py --config config_example.yaml
```

## Configuration Examples

### Development Configuration

For testing and development with lower requirements:
- See [config_dev.yaml](config_dev.yaml)

### Production Configuration

For production deployment with full features:
- See [config_production.yaml](config_production.yaml)

## Scripts

- **run_production.sh**: Complete production setup script
- **batch_process.py**: Batch processing utility
- **run_with_config.py**: Run with YAML configuration
- **test_camera.py**: Test camera connectivity
- **test_plc.py**: Test PLC communication

## Data Samples

Example data is not included in the repository. You can:
1. Use your own images/videos
2. Use the demo files in the root directory (demo_output.png, Result_Trim.mp4)
3. Download sample datasets from [link to be added]

## Tips

- Start with CPU mode for testing: `--device cpu`
- Use lower confidence threshold for more detections: `--conf 0.3`
- Enable FP16 for faster GPU inference: `--fp16`
- Save CSV for data analysis: `--save_csv`
- Test PLC connection before production: `python test_plc.py`

## Troubleshooting

If examples don't work:
1. Check that submodules are initialized: `git submodule update --init --recursive`
2. Verify dependencies are installed: `pip install -r ../requirements.txt`
3. Check model paths in the scripts
4. See [SETUP.md](../SETUP.md) for detailed troubleshooting
