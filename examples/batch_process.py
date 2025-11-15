#!/usr/bin/env python3
"""
Batch processing script for Mandarin Orange Defect Detection.
Processes multiple images or videos in a directory.
"""

import argparse
import os
import subprocess
from pathlib import Path
from typing import List


def get_image_files(directory: str) -> List[Path]:
    """Get all image files in directory."""
    image_extensions = ['.jpg', '.jpeg', '.png', '.bmp', '.webp']
    image_files = []

    for ext in image_extensions:
        image_files.extend(Path(directory).glob(f'*{ext}'))
        image_files.extend(Path(directory).glob(f'*{ext.upper()}'))

    return sorted(image_files)


def get_video_files(directory: str) -> List[Path]:
    """Get all video files in directory."""
    video_extensions = ['.mp4', '.avi', '.mov', '.mkv']
    video_files = []

    for ext in video_extensions:
        video_files.extend(Path(directory).glob(f'*{ext}'))
        video_files.extend(Path(directory).glob(f'*{ext.upper()}'))

    return sorted(video_files)


def process_file(
    file_path: Path,
    demo_type: str,
    exp_file: str,
    checkpoint: str,
    device: str,
    confidence: float,
    output_dir: str,
    save_result: bool = True,
    save_csv: bool = True
) -> bool:
    """Process a single file."""
    print(f"Processing: {file_path.name}")

    # Build command
    cmd = [
        'python',
        '../Inference-detection-tracking.py',
        demo_type,
        '--path', str(file_path),
        '--exp_file', exp_file,
        '--ckpt', checkpoint,
        '--device', device,
        '--conf', str(confidence),
    ]

    if save_result:
        cmd.append('--save_result')

    if save_csv:
        cmd.append('--save_csv')

    # Run the detection
    try:
        result = subprocess.run(
            cmd,
            cwd=Path(__file__).parent,
            check=True,
            capture_output=True,
            text=True
        )
        print(f"  ✓ Successfully processed {file_path.name}")
        return True
    except subprocess.CalledProcessError as e:
        print(f"  ✗ Error processing {file_path.name}")
        print(f"  Error: {e.stderr}")
        return False


def main():
    parser = argparse.ArgumentParser(description='Batch process images or videos')
    parser.add_argument(
        '--input_dir',
        type=str,
        required=True,
        help='Input directory containing images or videos'
    )
    parser.add_argument(
        '--output_dir',
        type=str,
        default='../outputs',
        help='Output directory for results'
    )
    parser.add_argument(
        '--type',
        type=str,
        choices=['image', 'video', 'auto'],
        default='auto',
        help='Type of files to process (auto detects)'
    )
    parser.add_argument(
        '--exp_file',
        type=str,
        default='../YOLOX/exps/default/yolox_s.py',
        help='YOLOX experiment file'
    )
    parser.add_argument(
        '--ckpt',
        type=str,
        default='../weights/best_ckpt.pth',
        help='Model checkpoint'
    )
    parser.add_argument(
        '--device',
        type=str,
        default='cpu',
        choices=['cpu', 'gpu'],
        help='Device to use'
    )
    parser.add_argument(
        '--conf',
        type=float,
        default=0.5,
        help='Confidence threshold'
    )
    parser.add_argument(
        '--no_save_result',
        action='store_true',
        help='Do not save output videos/images'
    )
    parser.add_argument(
        '--no_save_csv',
        action='store_true',
        help='Do not save CSV files'
    )

    args = parser.parse_args()

    # Check input directory
    input_dir = Path(args.input_dir)
    if not input_dir.exists():
        print(f"Error: Input directory does not exist: {input_dir}")
        return

    # Create output directory
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # Get files to process
    if args.type == 'image' or args.type == 'auto':
        image_files = get_image_files(args.input_dir)
        if image_files:
            print(f"\nFound {len(image_files)} image files")
    else:
        image_files = []

    if args.type == 'video' or args.type == 'auto':
        video_files = get_video_files(args.input_dir)
        if video_files:
            print(f"Found {len(video_files)} video files")
    else:
        video_files = []

    if not image_files and not video_files:
        print("No files found to process!")
        return

    # Process files
    success_count = 0
    total_count = len(image_files) + len(video_files)

    print(f"\nProcessing {total_count} files...\n")

    # Process images
    for img_file in image_files:
        success = process_file(
            img_file,
            'image',
            args.exp_file,
            args.ckpt,
            args.device,
            args.conf,
            args.output_dir,
            not args.no_save_result,
            not args.no_save_csv
        )
        if success:
            success_count += 1

    # Process videos
    for vid_file in video_files:
        success = process_file(
            vid_file,
            'video',
            args.exp_file,
            args.ckpt,
            args.device,
            args.conf,
            args.output_dir,
            not args.no_save_result,
            not args.no_save_csv
        )
        if success:
            success_count += 1

    # Summary
    print(f"\n{'='*60}")
    print(f"Batch processing complete!")
    print(f"Successfully processed: {success_count}/{total_count} files")
    print(f"Failed: {total_count - success_count} files")
    print(f"Output directory: {output_dir}")
    print(f"{'='*60}")


if __name__ == '__main__':
    main()
