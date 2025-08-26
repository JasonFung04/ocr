import cv2
import numpy as np
import time
from typing import Tuple, Optional, List
from dataclasses import dataclass
from config import (GREEN_HSV_LOWER1, GREEN_HSV_UPPER1, GREEN_HSV_LOWER2, GREEN_HSV_UPPER2,
                   GREEN_MIN_WIDTH, GREEN_MAX_WIDTH, GREEN_MIN_HEIGHT, GREEN_MAX_HEIGHT,
                   GREEN_MIN_AREA, GREEN_ASPECT_RATIO_MIN, GREEN_ASPECT_RATIO_MAX,
                   GREEN_DISAPPEAR_TIMEOUT)

@dataclass
class GreenCandidate:
    center: Tuple[int, int]
    size: Tuple[int, int]
    angle: float
    rect: tuple
    contour: np.ndarray

class GreenDetector:
    def __init__(self):
        self.size_filtered_count = 0
        self.green_lost_time = None
        
    def detect_candidates(self, frame: np.ndarray) -> List[GreenCandidate]:
        """Detect all potential green label candidates"""
        candidates = []
        
        # Use both green color ranges
        for lower, upper in [(GREEN_HSV_LOWER1, GREEN_HSV_UPPER1), 
                            (GREEN_HSV_LOWER2, GREEN_HSV_UPPER2)]:
            candidates.extend(self._detect_in_range(frame, lower, upper))
        
        return candidates
    
    def _detect_in_range(self, frame: np.ndarray, lower: np.ndarray, upper: np.ndarray) -> List[GreenCandidate]:
        """Detect candidates in specific HSV range"""
        hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
        mask = cv2.inRange(hsv, lower, upper)
        
        # Morphological operations
        kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
        
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        
        candidates = []
        for cnt in contours:
            if cv2.contourArea(cnt) < GREEN_MIN_AREA:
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
            
            candidate = GreenCandidate(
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
    
    def is_valid_size(self, candidate: GreenCandidate) -> bool:
        """Check if candidate has valid green label dimensions"""
        width, height = candidate.size
        area = width * height
        
        if not (GREEN_MIN_WIDTH <= width <= GREEN_MAX_WIDTH and 
                GREEN_MIN_HEIGHT <= height <= GREEN_MAX_HEIGHT):
            return False
        
        if area < GREEN_MIN_AREA:
            return False
        
        aspect_ratio = width / height if height > 0 else 0
        if not (GREEN_ASPECT_RATIO_MIN <= aspect_ratio <= GREEN_ASPECT_RATIO_MAX):
            return False
        
        return True
    
    def extract_roi(self, frame: np.ndarray, candidate: GreenCandidate, padding: int = 5) -> np.ndarray:
        """Extract rotated ROI from green candidate"""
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
    
    def track_confirmed_green(self, frame: np.ndarray) -> Tuple[bool, Optional[GreenCandidate]]:
        """Track confirmed green label existence (no OCR)"""
        candidates = self.detect_candidates(frame)
        
        if candidates:
            # Reset lost time if green found
            self.green_lost_time = None
            return True, candidates[0]  # Return first valid candidate
        else:
            # Handle disappearance
            current_time = time.time()
            if self.green_lost_time is None:
                self.green_lost_time = current_time
            
            # Check if disappeared too long
            disappeared_duration = current_time - self.green_lost_time
            return disappeared_duration < GREEN_DISAPPEAR_TIMEOUT, None
    
    def reset_tracking(self):
        """Reset tracking state"""
        self.green_lost_time = None
    
    def get_stats(self):
        """Get detector statistics"""
        return {
            'size_filtered': self.size_filtered_count
        }
