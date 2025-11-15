#!/bin/bash
# Production setup script for Mandarin Orange Defect Detection
# This script runs the detection system with full production settings

# Configuration
EXP_FILE="../YOLOX/exps/default/yolox_s.py"
CHECKPOINT="../weights/best_ckpt.pth"
DEVICE="gpu"
CONFIDENCE=0.5
NMS=0.3

# Check if checkpoint exists
if [ ! -f "$CHECKPOINT" ]; then
    echo "Error: Checkpoint file not found at $CHECKPOINT"
    echo "Please download or train a model first."
    exit 1
fi

# Check if YOLOX is installed
if ! python -c "from yolox.exp import get_exp" 2>/dev/null; then
    echo "Error: YOLOX is not installed"
    echo "Please run: cd ../YOLOX && pip install -v -e . && cd .."
    exit 1
fi

# Run the detection system with production settings
echo "Starting Mandarin Orange Defect Detection System..."
echo "Configuration:"
echo "  Experiment: $EXP_FILE"
echo "  Checkpoint: $CHECKPOINT"
echo "  Device: $DEVICE"
echo "  Confidence: $CONFIDENCE"
echo "  NMS: $NMS"
echo ""

python ../Inference-detection-tracking.py webcam \
    --camid 0 \
    --exp_file "$EXP_FILE" \
    --ckpt "$CHECKPOINT" \
    --device "$DEVICE" \
    --conf "$CONFIDENCE" \
    --nms "$NMS" \
    --save_result \
    --save_csv \
    --send_data \
    --fp16 \
    --fuse

# Exit code
EXIT_CODE=$?
if [ $EXIT_CODE -eq 0 ]; then
    echo "Detection system exited successfully"
else
    echo "Detection system exited with error code: $EXIT_CODE"
fi

exit $EXIT_CODE
