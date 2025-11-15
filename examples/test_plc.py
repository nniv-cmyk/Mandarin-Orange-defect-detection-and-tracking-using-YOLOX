#!/usr/bin/env python3
"""
Test script to verify PLC connectivity and communication.
"""

import argparse
import socket
import sys
import time


def test_ping(host: str) -> bool:
    """Test if host is reachable via ping."""
    import platform
    import subprocess

    print(f"Pinging {host}...")

    # Determine ping command based on OS
    param = '-n' if platform.system().lower() == 'windows' else '-c'

    try:
        # Ping with 1 count and 2 second timeout
        result = subprocess.run(
            ['ping', param, '1', '-W', '2', host],
            capture_output=True,
            text=True,
            timeout=5
        )

        if result.returncode == 0:
            print(f"✓ Host {host} is reachable")
            return True
        else:
            print(f"✗ Host {host} is not reachable")
            return False

    except Exception as e:
        print(f"✗ Ping failed: {e}")
        return False


def test_tcp_connection(host: str, port: int, timeout: int = 5) -> bool:
    """Test TCP connection to PLC."""
    print(f"Testing TCP connection to {host}:{port}...")

    try:
        # Create socket
        sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        sock.settimeout(timeout)

        # Try to connect
        start_time = time.time()
        sock.connect((host, port))
        connection_time = time.time() - start_time

        print(f"✓ Successfully connected to {host}:{port}")
        print(f"  Connection time: {connection_time*1000:.2f} ms")

        sock.close()
        return True

    except socket.timeout:
        print(f"✗ Connection timeout to {host}:{port}")
        return False
    except ConnectionRefusedError:
        print(f"✗ Connection refused by {host}:{port}")
        print("  The PLC may not be listening on this port")
        return False
    except Exception as e:
        print(f"✗ Connection failed: {e}")
        return False


def test_send_data(host: str, port: int, test_data: str = "TEST") -> bool:
    """Test sending data to PLC."""
    print(f"Testing data transmission to {host}:{port}...")

    try:
        # Create socket
        sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        sock.settimeout(5)

        # Connect
        sock.connect((host, port))
        print(f"  Connected to {host}:{port}")

        # Send test data
        message = test_data.encode('utf-8')
        sock.sendall(message)
        print(f"  Sent: {test_data}")

        # Try to receive response (if any)
        sock.settimeout(2)
        try:
            response = sock.recv(1024)
            if response:
                print(f"  Received: {response.decode('utf-8', errors='ignore')}")
        except socket.timeout:
            print("  No response received (this may be normal)")

        print("✓ Data transmission successful")

        sock.close()
        return True

    except Exception as e:
        print(f"✗ Data transmission failed: {e}")
        return False


def main():
    parser = argparse.ArgumentParser(description='Test PLC connectivity')
    parser.add_argument(
        '--host',
        type=str,
        default='192.168.0.10',
        help='PLC IP address'
    )
    parser.add_argument(
        '--port',
        type=int,
        default=5001,
        help='PLC port'
    )
    parser.add_argument(
        '--timeout',
        type=int,
        default=5,
        help='Connection timeout in seconds'
    )
    parser.add_argument(
        '--skip-ping',
        action='store_true',
        help='Skip ping test'
    )
    parser.add_argument(
        '--skip-send',
        action='store_true',
        help='Skip data send test'
    )
    parser.add_argument(
        '--test-data',
        type=str,
        default='TEST',
        help='Test data to send'
    )

    args = parser.parse_args()

    print("="*60)
    print("PLC Connectivity Test")
    print("="*60)
    print(f"Target: {args.host}:{args.port}")
    print()

    success = True

    # Test 1: Ping
    if not args.skip_ping:
        if not test_ping(args.host):
            success = False
            print("\nWarning: Ping failed, but PLC might still be accessible")
        print()

    # Test 2: TCP Connection
    if not test_tcp_connection(args.host, args.port, args.timeout):
        success = False
        print("\nCannot continue - TCP connection failed")
        sys.exit(1)
    print()

    # Test 3: Send Data
    if not args.skip_send:
        if not test_send_data(args.host, args.port, args.test_data):
            success = False
        print()

    print("="*60)
    if success:
        print("✓ All PLC tests passed!")
        print(f"\nYour PLC at {args.host}:{args.port} is ready to use.")
    else:
        print("✗ Some PLC tests failed")
        print("\nPlease check:")
        print("  1. PLC IP address and port are correct")
        print("  2. Network connectivity")
        print("  3. Firewall settings")
        print("  4. PLC is powered on and listening")
    print("="*60)

    sys.exit(0 if success else 1)


if __name__ == '__main__':
    main()
