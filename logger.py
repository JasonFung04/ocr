import logging
import time
from datetime import datetime
from typing import Dict, Any
import json

class SmartMonitorLogger:
    def __init__(self, log_file: str = "smart_monitor.log"):
        self.log_file = log_file
        self.setup_logging()
        self.session_start = time.time()
        
        # Performance tracking
        self.counters = {
            'frames_processed': 0,
            'green_detections': 0,
            'yellow_detections': 0,
            'matches_found': 0,
            'mismatches': 0,
            'warnings_triggered': 0,
            'ocr_calls': 0
        }
        
    def setup_logging(self):
        """Setup logging configuration"""
        logging.basicConfig(
            level=logging.INFO,
            format='%(asctime)s - %(levelname)s - %(message)s',
            handlers=[
                logging.FileHandler(self.log_file),
                logging.StreamHandler()
            ]
        )
        self.logger = logging.getLogger(__name__)
        
    def log_green_detection(self, full_text: str, ref_digits: str, confirmed: bool):
        """Log green label detection"""
        self.counters['green_detections'] += 1
        status = "CONFIRMED" if confirmed else "DETECTED"
        self.logger.info(f"GREEN {status}: {full_text} -> REF: {ref_digits}")
        
    def log_yellow_detection(self, full_digits: str, last_four: str, has_qr: bool):
        """Log yellow label detection"""
        self.counters['yellow_detections'] += 1
        qr_status = "QR✓" if has_qr else "QR✗"
        self.logger.info(f"YELLOW DETECTED: {full_digits} -> {last_four} [{qr_status}]")
        
    def log_match(self, yellow_digits: str, green_ref: str, fuzzy: bool = False):
        """Log successful match"""
        self.counters['matches_found'] += 1
        match_type = "FUZZY" if fuzzy else "EXACT"
        self.logger.info(f"MATCH {match_type}: {yellow_digits} == {green_ref}")
        
    def log_mismatch(self, yellow_digits: str, green_ref: str, count: int):
        """Log mismatch detection"""
        self.counters['mismatches'] += 1
        if count >= 3:
            self.counters['warnings_triggered'] += 1
        self.logger.warning(f"MISMATCH ({count}/3): {yellow_digits} != {green_ref}")
        
    def log_system_event(self, event: str, details: str = ""):
        """Log system events"""
        message = f"SYSTEM {event}"
        if details:
            message += f": {details}"
        self.logger.info(message)
        
    def log_performance(self, stats: Dict[str, Any]):
        """Log performance metrics"""
        runtime = time.time() - self.session_start
        fps = self.counters['frames_processed'] / runtime if runtime > 0 else 0
        
        perf_data = {
            'runtime_seconds': round(runtime, 1),
            'fps': round(fps, 2),
            'counters': self.counters,
            'system_stats': stats
        }
        
        self.logger.info(f"PERFORMANCE: {json.dumps(perf_data, indent=2)}")
        
    def increment_frame_counter(self):
        """Increment frame counter"""
        self.counters['frames_processed'] += 1
        
    def increment_ocr_counter(self):
        """Increment OCR counter"""
        self.counters['ocr_calls'] += 1
        
    def get_session_summary(self) -> Dict[str, Any]:
        """Get session summary"""
        runtime = time.time() - self.session_start
        return {
            'session_duration': round(runtime, 1),
            'performance': self.counters,
            'efficiency': {
                'fps': round(self.counters['frames_processed'] / runtime, 2) if runtime > 0 else 0,
                'match_rate': round(self.counters['matches_found'] / max(1, self.counters['yellow_detections']) * 100, 1),
                'accuracy': round((self.counters['matches_found'] / max(1, self.counters['matches_found'] + self.counters['mismatches'])) * 100, 1)
            }
        }
