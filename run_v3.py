#!/usr/bin/env python3
"""
Smart Label Monitor v3.0 - Modular System Entry Point
Enhanced with QR detection, fuzzy matching, and comprehensive logging
"""

import sys
import os

# Add project root to path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from main import SmartLabelMonitor
from logger import SmartMonitorLogger
import torch

def check_dependencies():
    """Check if all required dependencies are available"""
    required_packages = {
        'cv2': 'opencv-python',
        'numpy': 'numpy',
        'easyocr': 'easyocr',
        'torch': 'torch',
        'pyzbar': 'pyzbar',
        'qrcode': 'qrcode'
    }
    
    missing = []
    for package, pip_name in required_packages.items():
        try:
            __import__(package)
        except ImportError:
            missing.append(pip_name)
    
    if missing:
        print(f"Missing required packages: {', '.join(missing)}")
        print(f"Install with: pip install {' '.join(missing)}")
        return False
    
    return True

def print_system_info():
    """Print system information"""
    print("=" * 70)
    print("SMART LABEL MONITOR v3.0 - MODULAR SYSTEM")
    print("=" * 70)
    print(f"Python: {sys.version}")
    print(f"CUDA Available: {torch.cuda.is_available()}")
    if torch.cuda.is_available():
        print(f"CUDA Device: {torch.cuda.get_device_name(0)}")
    print("=" * 70)
    print("\nKEY FEATURES:")
    print("• Modular architecture with separated concerns")
    print("• Green label tracking (XX-12345678 format)")
    print("• Yellow label monitoring (5-digit validation)")
    print("• QR code detection and validation")
    print("• Fuzzy character matching (6↔8, 0↔D, etc.)")
    print("• Smart frame skipping for performance")
    print("• Comprehensive logging and statistics")
    print("• GPU acceleration support")
    print("\nCONTROLS:")
    print("• q: Quit application")
    print("• s: Save screenshot")
    print("• r: Reset system")
    print("• u: Unlock system")
    print("• g: Force green re-detection")
    print("• c: Clear matched labels")
    print("• p: Print performance report")
    print("=" * 70)

if __name__ == "__main__":
    print_system_info()
    
    # Check dependencies
    if not check_dependencies():
        sys.exit(1)
    
    # Initialize and run
    try:
        monitor = SmartLabelMonitor()
        monitor.run()
    except KeyboardInterrupt:
        print("\nApplication interrupted by user")
    except Exception as e:
        print(f"Application error: {e}")
        import traceback
        traceback.print_exc()
    finally:
        print("Shutting down Smart Label Monitor v3.0")
