from enum import Enum
from dataclasses import dataclass
from typing import Dict, List, Optional
import time

class SystemState(Enum):
    DETECTING_GREEN = "detecting_green"
    GREEN_CONFIRMED = "green_confirmed" 
    WARNING_ACTIVE = "warning_active"
    SYSTEM_LOCKED = "system_locked"

@dataclass
class GreenLabel:
    full_text: str = ""
    ref_digits: str = ""
    confirmed: bool = False
    detection_history: List = None
    
    def __post_init__(self):
        if self.detection_history is None:
            self.detection_history = []

@dataclass
class YellowLabel:
    full_digits: str
    last_four: str
    center: tuple
    size: tuple
    angle: float
    rect: tuple
    mismatch_count: int = 0
    last_seen: float = 0
    disappeared_time: Optional[float] = None
    has_qr: bool = False  # New: QR code presence
    
    @property
    def display_text(self):
        return f"{self.full_digits}({self.last_four})" if len(self.full_digits) > 4 else self.full_digits

class SystemStateManager:
    def __init__(self):
        self.state = SystemState.DETECTING_GREEN
        self.green_label = GreenLabel()
        self.yellow_labels: List[YellowLabel] = []
        self.matched_labels: List[YellowLabel] = []
        self.warning_active = False
        self.screen_locked = False
        
    def update_green_detection(self, full_text: str, ref_digits: str) -> bool:
        """Update green label detection history and check for confirmation"""
        if not ref_digits or len(ref_digits) != 4:
            return False
            
        import re
        if not re.match(r'^[A-Z]{2}-\d{8}$', full_text):
            return False
            
        current_time = time.time()
        self.green_label.detection_history.append((full_text, ref_digits, current_time))
        
        # Clean old history
        self.green_label.detection_history = [
            record for record in self.green_label.detection_history[-10:]
            if current_time - record[2] < 5.0
        ]
        
        # Check for confirmation (2 consecutive matches)
        if len(self.green_label.detection_history) >= 2:
            recent_refs = [item[1] for item in self.green_label.detection_history[-2:]]
            if recent_refs[0] == recent_refs[1]:
                if not self.green_label.confirmed or self.green_label.ref_digits != recent_refs[0]:
                    self.green_label.full_text = full_text
                    self.green_label.ref_digits = recent_refs[0]
                    self.green_label.confirmed = True
                    self.state = SystemState.GREEN_CONFIRMED
                    # Reset yellow label mismatch counts
                    for label in self.yellow_labels:
                        label.mismatch_count = 0
                    return True
        
        return self.green_label.confirmed
    
    def add_yellow_label(self, label: 'YellowLabel') -> None:
        """Add a new yellow label for monitoring"""
        label.last_seen = time.time()
        self.yellow_labels.append(label)
    
    def match_yellow_label(self, label: 'YellowLabel') -> None:
        """Move yellow label to matched list"""
        label.last_seen = time.time()
        if label in self.yellow_labels:
            self.yellow_labels.remove(label)
        self.matched_labels.append(label)
    
    def increment_mismatch(self, label: 'YellowLabel') -> None:
        """Increment mismatch count and handle warnings"""
        label.mismatch_count += 1
        if label.mismatch_count >= 3:
            self.warning_active = True
            self.screen_locked = True
            self.state = SystemState.SYSTEM_LOCKED
    
    def unlock_system(self) -> None:
        """Unlock system and reset mismatch counts"""
        if self.screen_locked:
            self.screen_locked = False
            self.warning_active = False
            self.state = SystemState.GREEN_CONFIRMED
            for label in self.yellow_labels:
                if label.mismatch_count >= 3:
                    label.mismatch_count = 0
    
    def reset_system(self) -> None:
        """Complete system reset"""
        self.state = SystemState.DETECTING_GREEN
        self.green_label = GreenLabel()
        self.yellow_labels = []
        self.matched_labels = []
        self.warning_active = False
        self.screen_locked = False
    
    def get_status_summary(self) -> Dict:
        """Get system status for display"""
        return {
            'state': self.state.value,
            'green_confirmed': self.green_label.confirmed,
            'green_ref': self.green_label.ref_digits,
            'green_full': self.green_label.full_text,
            'monitoring_count': len(self.yellow_labels),
            'matched_count': len(self.matched_labels),
            'warning_count': len([l for l in self.yellow_labels if l.mismatch_count >= 3]),
            'screen_locked': self.screen_locked
        }
