import cv2
import numpy as np
from typing import List, Dict, Optional, Tuple
from dataclasses import dataclass
from config import (YELLOW_HSV_LOWER, YELLOW_HSV_UPPER, YELLOW_MIN_WIDTH, 
                   YELLOW_MAX_WIDTH, YELLOW_MIN_HEIGHT, YELLOW_MAX_HEIGHT,
                   YELLOW_MIN_AREA, YELLOW_ASPECT_RATIO_MIN, YELLOW_ASPECT_RATIO_MAX)

@dataclass
class YellowCandidate:
    center: Tuple[int, int]
    size: Tuple[int, int]
    angle: float
    rect: tuple
    contour: np.ndarray
    has_qr: bool = False
    has_digits: bool = False
    full_digits: str = ""
    last_four: str = ""

class YellowValidator:
    def __init__(self):
        self.size_filtered_count = 0
        
    def detect_rotated_candidates(self, frame: np.ndarray) -> List[YellowCandidate]:
        """Detect all rotated yellow label candidates"""
        hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
        mask = cv2.inRange(hsv, YELLOW_HSV_LOWER, YELLOW_HSV_UPPER)
        
        # Morphological operations
        kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
        
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        
        candidates = []
        for cnt in contours:
            if cv2.contourArea(cnt) < YELLOW_MIN_AREA:
                continue
            
            # Get minimum area rectangle
            rect = cv2.minAreaRect(cnt)
            (center_x, center_y), (width, height), angle = rect
            
            # Normalize dimensions
            if width < height:
                width, height = height, width
                angle += 90
            
            # Standardize angle to [-45, 45]
            while angle > 45:
                angle -= 90
            while angle < -45:
                angle += 90
            
            candidate = YellowCandidate(
                center=(int(center_x), int(center_y)),
                size=(int(width), int(height)),
                angle=angle,
                rect=rect,
                contour=cnt
            )
            
            if self.is_valid_size(candidate):
                candidates.append(candidate)
            else:
                self.size_filtered_count += 1
        
        return candidates
    
    def is_valid_size(self, candidate: YellowCandidate) -> bool:
        """Check if candidate has valid yellow label dimensions"""
        width, height = candidate.size
        area = width * height
        
        if not (YELLOW_MIN_WIDTH <= width <= YELLOW_MAX_WIDTH and 
                YELLOW_MIN_HEIGHT <= height <= YELLOW_MAX_HEIGHT):
            return False
        
        if area < YELLOW_MIN_AREA:
            return False
        
        aspect_ratio = width / height if height > 0 else 0
        if not (YELLOW_ASPECT_RATIO_MIN <= aspect_ratio <= YELLOW_ASPECT_RATIO_MAX):
            return False
        
        return True
    
    def extract_roi(self, frame: np.ndarray, candidate: YellowCandidate, padding: int = 5) -> np.ndarray:
        """Extract rotated ROI from candidate"""
        box = cv2.boxPoints(candidate.rect)
        box = np.int32(box)
        
        # Get bounding rectangle
        x, y, w, h = cv2.boundingRect(box)
        
        # Add padding
        x = max(0, x - padding)
        y = max(0, y - padding)
        w = min(frame.shape[1] - x, w + 2*padding)
        h = min(frame.shape[0] - y, h + 2*padding)
        
        roi = frame[y:y+h, x:x+w]
        
        # Rotate if significantly tilted
        if abs(candidate.angle) > 5:
            center = (roi.shape[1]//2, roi.shape[0]//2)
            rotation_matrix = cv2.getRotationMatrix2D(center, candidate.angle, 1.0)
            roi = cv2.warpAffine(roi, rotation_matrix, (roi.shape[1], roi.shape[0]), 
                               flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REFLECT)
        
        return roi
    
    def validate_structure(self, roi: np.ndarray) -> Tuple[bool, bool]:
        """
        Validate yellow label structure: QR code (top-right) + digits (bottom-right)
        Returns: (has_qr, has_digit_region)
        """
        if roi is None or roi.size == 0:
            return False, False
        
        h, w = roi.shape[:2]
        
        # Define regions (rough estimation)
        qr_region = roi[:h//2, w//2:]  # Top-right quadrant
        digit_region = roi[h//2:, w//2:]  # Bottom-right quadrant
        
        # Simple QR detection: look for square-like patterns
        has_qr = self.detect_qr_pattern(qr_region)
        
        # Digit region validation: should have text-like features
        has_digits = self.detect_digit_region(digit_region)
        
        return has_qr, has_digits
    
    def detect_qr_pattern(self, region: np.ndarray) -> bool:
        """Simple QR code pattern detection"""
        if region is None or region.size == 0:
            return False
        
        try:
            gray = cv2.cvtColor(region, cv2.COLOR_BGR2GRAY) if len(region.shape) == 3 else region
            
            # Look for square-like contours (QR finder patterns)
            _, thresh = cv2.threshold(gray, 127, 255, cv2.THRESH_BINARY)
            contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            
            square_count = 0
            for cnt in contours:
                area = cv2.contourArea(cnt)
                if area < 50:  # Too small
                    continue
                
                # Approximate contour
                epsilon = 0.02 * cv2.arcLength(cnt, True)
                approx = cv2.approxPolyDP(cnt, epsilon, True)
                
                # Check if roughly square
                if len(approx) >= 4:
                    x, y, w, h = cv2.boundingRect(cnt)
                    aspect_ratio = w / h if h > 0 else 0
                    if 0.7 <= aspect_ratio <= 1.3:  # Roughly square
                        square_count += 1
            
            return square_count >= 1  # At least one square-like pattern
            
        except Exception:
            return False
    
    def detect_digit_region(self, region: np.ndarray) -> bool:
        """Detect if region likely contains digits"""
        if region is None or region.size == 0:
            return False
        
        try:
            gray = cv2.cvtColor(region, cv2.COLOR_BGR2GRAY) if len(region.shape) == 3 else region
            
            # Edge detection to find text-like structures
            edges = cv2.Canny(gray, 50, 150)
            
            # Count edge pixels
            edge_density = np.sum(edges > 0) / edges.size
            
            # Text regions typically have moderate edge density
            return 0.05 <= edge_density <= 0.3
            
        except Exception:
            return False
    
    def get_stats(self) -> Dict:
        """Get validation statistics"""
        return {
            'size_filtered': self.size_filtered_count
        }
