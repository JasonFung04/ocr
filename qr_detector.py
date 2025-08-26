import cv2
import numpy as np
from typing import Optional, Tuple, List
import qrcode
from pyzbar import pyzbar

class QRDetector:
    def __init__(self):
        self.qr_detector = cv2.QRCodeDetector()
        
    def detect_qr_codes(self, image: np.ndarray) -> List[Tuple[str, np.ndarray]]:
        """Detect and decode QR codes in image"""
        results = []
        
        try:
            # Method 1: OpenCV QR detector
            retval, decoded_info, points, straight_qrcode = self.qr_detector.detectAndDecodeMulti(image)
            
            if retval:
                for i, info in enumerate(decoded_info):
                    if info:  # Non-empty decoded info
                        bbox = points[i] if i < len(points) else None
                        results.append((info, bbox))
            
            # Method 2: pyzbar fallback
            if not results:
                gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) if len(image.shape) == 3 else image
                barcodes = pyzbar.decode(gray)
                
                for barcode in barcodes:
                    if barcode.type == 'QRCODE':
                        data = barcode.data.decode('utf-8')
                        # Convert pyzbar rect to points format
                        rect = barcode.rect
                        points = np.array([
                            [rect.left, rect.top],
                            [rect.left + rect.width, rect.top],
                            [rect.left + rect.width, rect.top + rect.height],
                            [rect.left, rect.top + rect.height]
                        ])
                        results.append((data, points))
            
        except Exception as e:
            print(f"QR detection error: {e}")
        
        return results
    
    def has_qr_pattern(self, image: np.ndarray) -> bool:
        """Quick check if image likely contains QR pattern"""
        if image is None or image.size == 0:
            return False
        
        try:
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) if len(image.shape) == 3 else image
            
            # Look for finder patterns (square corners of QR codes)
            # QR codes have distinctive 1:1:3:1:1 ratios in finder patterns
            
            # Horizontal scan for patterns
            height, width = gray.shape
            for y in range(0, height, 10):  # Sample every 10 pixels
                row = gray[y, :]
                if self._has_finder_pattern(row):
                    return True
            
            # Vertical scan for patterns
            for x in range(0, width, 10):
                col = gray[:, x]
                if self._has_finder_pattern(col):
                    return True
            
            return False
            
        except Exception:
            return False
    
    def _has_finder_pattern(self, line: np.ndarray) -> bool:
        """Check if line contains QR finder pattern (1:1:3:1:1 ratio)"""
        # Threshold the line
        thresh = np.mean(line)
        binary = (line < thresh).astype(np.uint8)
        
        # Find runs of consecutive values
        runs = []
        current_val = binary[0]
        current_length = 1
        
        for i in range(1, len(binary)):
            if binary[i] == current_val:
                current_length += 1
            else:
                runs.append((current_val, current_length))
                current_val = binary[i]
                current_length = 1
        runs.append((current_val, current_length))
        
        # Look for 1:1:3:1:1 pattern (dark:light:dark:light:dark)
        if len(runs) < 5:
            return False
        
        for i in range(len(runs) - 4):
            if (runs[i][0] == 1 and runs[i+1][0] == 0 and runs[i+2][0] == 1 and
                runs[i+3][0] == 0 and runs[i+4][0] == 1):
                
                lengths = [runs[i+j][1] for j in range(5)]
                # Check approximate 1:1:3:1:1 ratio
                unit = min(lengths[0], lengths[1], lengths[3], lengths[4])
                if unit > 0:
                    ratios = [l/unit for l in lengths]
                    if (0.5 <= ratios[0] <= 1.5 and 0.5 <= ratios[1] <= 1.5 and
                        2.0 <= ratios[2] <= 4.0 and 0.5 <= ratios[3] <= 1.5 and
                        0.5 <= ratios[4] <= 1.5):
                        return True
        
        return False
