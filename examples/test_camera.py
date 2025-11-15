#!/usr/bin/env python3
"""
Test script to verify camera connectivity and functionality.
"""

import argparse
import cv2
import sys


def test_webcam(camera_id: int = 0):
    """Test webcam connectivity."""
    print(f"Testing webcam (ID: {camera_id})...")

    cap = cv2.VideoCapture(camera_id)

    if not cap.isOpened():
        print(f"✗ Failed to open webcam {camera_id}")
        return False

    # Try to read a frame
    ret, frame = cap.read()

    if not ret:
        print(f"✗ Failed to read frame from webcam {camera_id}")
        cap.release()
        return False

    height, width, channels = frame.shape
    print(f"✓ Webcam {camera_id} is working!")
    print(f"  Resolution: {width}x{height}")
    print(f"  Channels: {channels}")
    print(f"  FPS: {cap.get(cv2.CAP_PROP_FPS)}")

    # Display frame for 3 seconds
    print("  Displaying test frame for 3 seconds...")
    cv2.imshow('Camera Test', frame)
    cv2.waitKey(3000)
    cv2.destroyAllWindows()

    cap.release()
    return True


def test_teli_camera():
    """Test Teli industrial camera."""
    print("Testing Teli industrial camera...")

    try:
        import pytelicam
    except ImportError:
        print("✗ pytelicam is not installed")
        print("  Install with: pip install pytelicam")
        return False

    try:
        # Initialize camera
        cam = pytelicam.TeliCam()
        print("✓ Teli camera detected!")

        # Get camera info
        # Note: Specific API depends on pytelicam version
        print("  Camera initialized successfully")

        # Clean up
        del cam
        return True

    except Exception as e:
        print(f"✗ Failed to connect to Teli camera: {e}")
        return False


def main():
    parser = argparse.ArgumentParser(description='Test camera connectivity')
    parser.add_argument(
        '--type',
        type=str,
        choices=['webcam', 'teli', 'all'],
        default='webcam',
        help='Camera type to test'
    )
    parser.add_argument(
        '--camid',
        type=int,
        default=0,
        help='Webcam ID to test'
    )

    args = parser.parse_args()

    print("="*60)
    print("Camera Connectivity Test")
    print("="*60)

    success = True

    if args.type in ['webcam', 'all']:
        print()
        if not test_webcam(args.camid):
            success = False

    if args.type in ['teli', 'all']:
        print()
        if not test_teli_camera():
            success = False

    print()
    print("="*60)
    if success:
        print("✓ All camera tests passed!")
    else:
        print("✗ Some camera tests failed")
    print("="*60)

    sys.exit(0 if success else 1)


if __name__ == '__main__':
    main()
