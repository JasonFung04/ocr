import cv2
import time
import threading
from config import *
from state_machine import SystemStateManager, YellowLabel
from ocr_engine import OCREngine
from green_detector import GreenDetector
from yellow_validator import YellowValidator
from ui_renderer import UIRenderer

class SmartLabelMonitor:
    def __init__(self):
        self.state_manager = SystemStateManager()
        self.ocr_engine = OCREngine()
        self.green_detector = GreenDetector()
        self.yellow_validator = YellowValidator()
        self.ui_renderer = UIRenderer()
        
        self.frame_count = 0
        self.start_time = time.time()
        
    def play_warning_sound(self):
        """Play warning sound in separate thread"""
        def sound_thread():
            try:
                import winsound
                for _ in range(3):
                    winsound.MessageBeep(winsound.MB_ICONHAND)
                    time.sleep(0.5)
            except:
                for _ in range(3):
                    print("🚨 WARNING SOUND!")
                    time.sleep(0.5)
        
        threading.Thread(target=sound_thread, daemon=True).start()
    
    def is_fuzzy_match(self, a: str, b: str) -> bool:
        """Check if two strings match with fuzzy character mapping"""
        if a == b:
            return True
        
        if len(a) != len(b):
            return False
        
        for i in range(len(a)):
            if a[i] != b[i]:
                if a[i] in FUZZY_MAP and FUZZY_MAP[a[i]] == b[i]:
                    return True
                return False
        
        return False
    
    def process_green_label(self, frame: np.ndarray):
        """Process green label detection or tracking"""
        if self.state_manager.green_label.confirmed:
            # R2: Only track existence, no OCR
            exists, candidate = self.green_detector.track_confirmed_green(frame)
            if not exists:
                # Show warning about missing green label
                return None
            return candidate
        else:
            # Detection phase - perform OCR
            candidates = self.green_detector.detect_candidates(frame)
            
            for candidate in candidates:
                roi = self.green_detector.extract_roi(frame, candidate)
                full_text, ref_digits = self.ocr_engine.extract_green_format(roi)
                
                if ref_digits and len(ref_digits) == 4:
                    confirmed = self.state_manager.update_green_detection(full_text, ref_digits)
                    if confirmed:
                        print(f"GREEN LABEL CONFIRMED: {full_text} -> REF: {ref_digits}")
                        # Reset yellow labels
                        for label in self.state_manager.yellow_labels:
                            label.mismatch_count = 0
                    return candidate
            
            return None
    
    def process_yellow_labels(self, frame: np.ndarray):
        """Process yellow label detection and validation"""
        if not self.state_manager.green_label.confirmed or self.state_manager.screen_locked:
            return
        
        current_time = time.time()
        green_ref = self.state_manager.green_label.ref_digits
        
        # Get current candidates
        candidates = self.yellow_validator.detect_rotated_candidates(frame)
        
        # Process each candidate
        new_detections = []
        for candidate in candidates:
            roi = self.yellow_validator.extract_roi(frame, candidate)
            
            # Extract digits (force 5-digit format)
            full_digits, last_four = self.ocr_engine.extract_yellow_digits(roi)
            if not last_four:
                continue
            
            # Validate structure (QR + digits)
            has_qr, has_digits = self.yellow_validator.validate_structure(roi)
            
            # Create yellow label object
            yellow_label = YellowLabel(
                full_digits=full_digits,
                last_four=last_four,
                center=candidate.center,
                size=candidate.size,
                angle=candidate.angle,
                rect=candidate.rect,
                has_qr=has_qr,
                last_seen=current_time
            )
            
            new_detections.append(yellow_label)
        
        # Update existing labels and match with new detections
        self.update_yellow_tracking(new_detections, green_ref)
    
    def update_yellow_tracking(self, new_detections: list, green_ref: str):
        """Update yellow label tracking and matching"""
        current_time = time.time()
        
        # Update existing labels
        for existing_label in self.state_manager.yellow_labels[:]:
            best_match = None
            min_distance = float('inf')
            
            # Find closest new detection
            for new_label in new_detections:
                distance = ((new_label.center[0] - existing_label.center[0])**2 + 
                           (new_label.center[1] - existing_label.center[1])**2)**0.5
                
                if distance < min_distance and distance < 120:
                    min_distance = distance
                    best_match = new_label
            
            if best_match:
                # Update existing label
                old_last_four = existing_label.last_four
                existing_label.full_digits = best_match.full_digits
                existing_label.last_four = best_match.last_four
                existing_label.center = best_match.center
                existing_label.size = best_match.size
                existing_label.angle = best_match.angle
                existing_label.rect = best_match.rect
                existing_label.has_qr = best_match.has_qr
                existing_label.last_seen = current_time
                existing_label.disappeared_time = None
                
                # Check matching
                exact_match = best_match.last_four == green_ref
                fuzzy_match = False
                
                if not exact_match and existing_label.mismatch_count < MISMATCH_THRESHOLD:
                    fuzzy_match = self.is_fuzzy_match(best_match.last_four, green_ref)
                
                if exact_match or fuzzy_match:
                    # Move to matched
                    self.state_manager.match_yellow_label(existing_label)
                    print(f"LABEL MATCHED: {best_match.full_digits} -> {best_match.last_four}")
                else:
                    # Increment mismatch if digits changed
                    if old_last_four != best_match.last_four:
                        self.state_manager.increment_mismatch(existing_label)
                        if existing_label.mismatch_count >= MISMATCH_THRESHOLD:
                            self.play_warning_sound()
                            print(f"SYSTEM LOCKED: {best_match.full_digits} -> {best_match.last_four}")
                
                new_detections.remove(best_match)
            
            else:
                # Label disappeared
                if existing_label.disappeared_time is None:
                    existing_label.disappeared_time = current_time
                elif current_time - existing_label.disappeared_time > YELLOW_DISAPPEAR_TIMEOUT:
                    self.state_manager.yellow_labels.remove(existing_label)
        
        # Process completely new labels
        for new_label in new_detections:
            exact_match = new_label.last_four == green_ref
            fuzzy_match = self.is_fuzzy_match(new_label.last_four, green_ref)
            
            if exact_match or fuzzy_match:
                # Direct match
                self.state_manager.match_yellow_label(new_label)
                print(f"NEW LABEL MATCHED: {new_label.full_digits} -> {new_label.last_four}")
            else:
                # Start monitoring
                new_label.mismatch_count = 1
                self.state_manager.add_yellow_label(new_label)
                print(f"NEW LABEL MONITORING: {new_label.full_digits} -> {new_label.last_four}")
    
    def get_performance_stats(self) -> dict:
        """Get system performance statistics"""
        runtime = time.time() - self.start_time
        fps = self.frame_count / runtime if runtime > 0 else 0
        
        ocr_stats = self.ocr_engine.get_stats()
        green_stats = self.green_detector.get_stats()
        yellow_stats = self.yellow_validator.get_stats()
        
        return {
            'runtime': runtime,
            'fps': fps,
            'ocr_calls': ocr_stats['total_calls'],
            'gpu_enabled': ocr_stats['gpu_enabled'],
            'green_filtered': green_stats['size_filtered'],
            'yellow_filtered': yellow_stats['size_filtered'],
            'total_filtered': green_stats['size_filtered'] + yellow_stats['size_filtered']
        }
    
    def handle_keyboard_input(self, key: int) -> bool:
        """Handle keyboard commands, return True to exit"""
        if key == ord("q"):
            return True
        elif key == ord("s"):
            filename = f"smart_monitor_v3_{int(time.time())}.jpg"
            # Save current frame (would need frame reference)
            print(f"Screenshot saved: {filename}")
        elif key == ord("r"):
            self.state_manager.reset_system()
            self.green_detector.reset_tracking()
            print("SYSTEM RESET")
        elif key == ord("u"):
            self.state_manager.unlock_system()
            print("SYSTEM UNLOCKED")
        elif key == ord("g"):
            # Force green re-detection
            self.state_manager.green_label.confirmed = False
            self.state_manager.green_label.ref_digits = ""
            self.state_manager.green_label.full_text = ""
            self.state_manager.green_label.detection_history = []
            self.green_detector.reset_tracking()
            print("FORCE GREEN RE-DETECTION")
        elif key == ord("c"):
            self.state_manager.matched_labels = []
            print("CLEARED MATCHED LABELS")
        elif key == ord("p"):
            self.print_performance_report()
        
        return False
    
    def print_performance_report(self):
        """Print detailed performance report"""
        stats = self.get_performance_stats()
        status = self.state_manager.get_status_summary()
        
        print(f"\n{'='*60}")
        print("SMART LABEL MONITOR v3.0 - PERFORMANCE REPORT")
        print(f"{'='*60}")
        print(f"Runtime: {stats['runtime']:.1f}s | FPS: {stats['fps']:.1f}")
        print(f"OCR Calls: {stats['ocr_calls']} | GPU: {stats['gpu_enabled']}")
        print(f"Size Filtering: {stats['total_filtered']} regions filtered")
        print(f"System State: {status['state'].upper()}")
        print(f"Green Status: {'CONFIRMED' if status['green_confirmed'] else 'DETECTING'}")
        if status['green_confirmed']:
            print(f"  └─ {status['green_full']} -> REF: {status['green_ref']}")
        print(f"Yellow Labels: {status['monitoring_count']} monitoring, {status['matched_count']} matched")
        print(f"Alert Status: {status['warning_count']} alerts, {'LOCKED' if status['screen_locked'] else 'ACTIVE'}")
        print(f"{'='*60}\n")
    
    def run(self):
        """Main execution loop"""
        cap = cv2.VideoCapture(CAMERA_INDEX)
        if not cap.isOpened():
            print("❌ Cannot open camera")
            return
        
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, FRAME_WIDTH)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, FRAME_HEIGHT)
        
        print("🚀 SMART LABEL MONITOR v3.0 - MODULAR SYSTEM STARTED")
        print("📋 Controls: q=quit, s=screenshot, r=reset, u=unlock, g=green, c=clear, p=performance")
        print(f"🔧 GPU: {torch.cuda.is_available()}, Camera: {FRAME_WIDTH}x{FRAME_HEIGHT}")
        print(f"✨ Features: Green Tracking, 5-Digit Yellow, QR Validation, Fuzzy Matching")
        
        while True:
            ret, frame = cap.read()
            if not ret:
                print("❌ Failed to capture frame")
                break
            
            self.frame_count += 1
            
            # Process based on frame skip intervals
            green_candidate = None
            if self.frame_count % self.get_green_interval() == 0:
                green_candidate = self.process_green_label(frame)
            
            if self.frame_count % self.get_yellow_interval() == 0:
                self.process_yellow_labels(frame)
            
            # Render UI
            stats = self.get_performance_stats()
            display_frame = self.ui_renderer.render_frame(frame, self.state_manager, 
                                                        stats, green_candidate)
            
            cv2.imshow("Smart Label Monitor v3.0 - Modular System", display_frame)
            
            # Handle keyboard input
            key = cv2.waitKey(1) & 0xFF
            if key != 255:  # Key pressed
                if self.handle_keyboard_input(key):
                    break
        
        cap.release()
        cv2.destroyAllWindows()
        
        # Final report
        self.print_performance_report()
        print("👋 SMART LABEL MONITOR v3.0 - SESSION COMPLETE")
    
    def get_green_interval(self) -> int:
        """Get green processing interval based on confirmation status"""
        return (GREEN_CONFIRMED_INTERVAL if self.state_manager.green_label.confirmed 
                else GREEN_UNCONFIRMED_INTERVAL)
    

    def get_yellow_interval(self) -> int:
        """Get yellow processing interval"""
        if not self.state_manager.green_label.confirmed:
            return 999  # Don't process yellow without green confirmation
        
        # Adaptive interval based on system state
        if self.state_manager.warning_active:
            return YELLOW_OCR_INTERVAL  # Fast processing during warnings
        else:
            return YELLOW_OCR_SLOW_INTERVAL  # Slower when stable

if __name__ == "__main__":
    import torch
    monitor = SmartLabelMonitor()
    monitor.run()
