import cv2
import numpy as np
import time
from typing import Dict, List, Optional
from state_machine import SystemState, SystemStateManager, YellowLabel
from green_detector import GreenCandidate

class UIRenderer:
    def __init__(self):
        self.font = cv2.FONT_HERSHEY_SIMPLEX
        
    def render_frame(self, frame: np.ndarray, state_manager: SystemStateManager, 
                    stats: Dict, green_candidate: Optional[GreenCandidate] = None) -> np.ndarray:
        """Main rendering function"""
        display_frame = frame.copy()
        
        # Render based on system state
        if state_manager.state == SystemState.DETECTING_GREEN:
            self._render_green_detection(display_frame, state_manager)
        elif state_manager.state == SystemState.GREEN_CONFIRMED:
            self._render_confirmed_state(display_frame, state_manager, green_candidate)
        elif state_manager.state == SystemState.SYSTEM_LOCKED:
            self._render_warning_overlay(display_frame, state_manager)
        
        # Always render status info
        self._render_status_info(display_frame, state_manager, stats)
        self._render_labels(display_frame, state_manager)
        
        return display_frame
    
    def _render_green_detection(self, frame: np.ndarray, state_manager: SystemStateManager):
        """Render green detection phase"""
        detection_count = len(state_manager.green_label.detection_history)
        cv2.putText(frame, f"DETECTING GREEN LABEL ({detection_count}/2)...", 
                   (50, 50), self.font, 1.0, (0, 255, 255), 2)
        
        if state_manager.green_label.detection_history:
            latest = state_manager.green_label.detection_history[-1]
            cv2.putText(frame, f"Latest: {latest[0]} -> {latest[1]}", 
                       (50, 80), self.font, 0.8, (0, 200, 200), 2)
    
    def _render_confirmed_state(self, frame: np.ndarray, state_manager: SystemStateManager, 
                               green_candidate: Optional[GreenCandidate]):
        """Render confirmed green label state"""
        display_green = (state_manager.green_label.full_text 
                        if state_manager.green_label.full_text 
                        else state_manager.green_label.ref_digits)
        
        cv2.putText(frame, f"GREEN(CONFIRMED): {display_green}", 
                   (50, 50), self.font, 1.0, (0, 255, 0), 2)
        cv2.putText(frame, f"GREEN-REF(LOCKED): {state_manager.green_label.ref_digits}", 
                   (50, 80), self.font, 0.8, (0, 255, 0), 2)
        
        # Draw green label if found
        if green_candidate:
            self._draw_green_candidate(frame, green_candidate, state_manager.green_label.full_text)
    
    def _render_warning_overlay(self, frame: np.ndarray, state_manager: SystemStateManager):
        """Render warning overlay when system is locked"""
        current_time = time.time()
        
        # Semi-transparent red overlay
        overlay = frame.copy()
        cv2.rectangle(overlay, (0, 0), (frame.shape[1], frame.shape[0]), (0, 0, 255), -1)
        cv2.addWeighted(overlay, 0.4, frame, 0.6, 0, frame)
        
        # Flashing warning text
        if int(current_time * 2) % 2:
            cv2.putText(frame, "CRITICAL ALERT: MISMATCH DETECTED!", 
                       (frame.shape[1]//2 - 400, frame.shape[0]//2 - 100),
                       self.font, 1.5, (255, 255, 255), 4)
            cv2.putText(frame, f"GREEN-REF LOCKED: {state_manager.green_label.ref_digits}", 
                       (frame.shape[1]//2 - 200, frame.shape[0]//2 - 50),
                       self.font, 1.2, (0, 255, 255), 3)
            cv2.putText(frame, "Press 'u' to UNLOCK and continue", 
                       (frame.shape[1]//2 - 250, frame.shape[0]//2 + 50),
                       self.font, 1.0, (255, 255, 255), 2)
        
        # Show mismatched labels
        self._render_mismatch_details(frame, state_manager)
    
    def _render_mismatch_details(self, frame: np.ndarray, state_manager: SystemStateManager):
        """Render details of mismatched labels"""
        warning_y = frame.shape[0]//2 + 100
        cv2.putText(frame, "MISMATCHED LABELS DETECTED:", 
                   (50, warning_y), self.font, 1.0, (255, 255, 255), 2)
        
        warning_labels = [label for label in state_manager.yellow_labels if label.mismatch_count >= 3]
        for i, label in enumerate(warning_labels):
            y_pos = warning_y + 40 + (i * 35)
            cv2.putText(frame, f"• {label.display_text} != GREEN-REF({state_manager.green_label.ref_digits})", 
                       (70, y_pos), self.font, 0.9, (255, 255, 255), 2)
    
    def _render_status_info(self, frame: np.ndarray, state_manager: SystemStateManager, stats: Dict):
        """Render system status information"""
        status = state_manager.get_status_summary()
        
        # Top-right status
        status_color = (0, 0, 255) if status['screen_locked'] else (0, 255, 0)
        cv2.putText(frame, f"Monitor:{status['monitoring_count']} | Match:{status['matched_count']} | Alert:{status['warning_count']}", 
                   (frame.shape[1]-500, 30), self.font, 0.7, (255, 255, 255), 2)
        
        # Bottom-left performance info
        system_status = "LOCKED" if status['screen_locked'] else "ACTIVE"
        cv2.putText(frame, f"OCR:{stats.get('ocr_calls', 0)} | {system_status} | GPU:{stats.get('gpu_enabled', False)}", 
                   (10, frame.shape[0] - 50), self.font, 0.6, status_color, 2)
        
        cv2.putText(frame, f"State: {status['state'].upper()} | v3.0 Modular", 
                   (10, frame.shape[0] - 20), self.font, 0.6, (255, 255, 0), 2)
    
    def _render_labels(self, frame: np.ndarray, state_manager: SystemStateManager):
        """Render all yellow labels"""
        current_time = time.time()
        
        # Render matched labels (綠色框)
        for label in state_manager.matched_labels:
            self._draw_matched_label(frame, label, (0, 255, 0), "MATCHED", 3)
        
        # Render monitoring labels with different colors based on mismatch count
        for label in state_manager.yellow_labels:
            color, text, thickness = self._get_label_style(label, current_time, 
                                                          state_manager.green_label.ref_digits)
            
            # 檢查是否為正確匹配（mismatch_count == 0）
            if label.mismatch_count == 0:
                # 正確匹配時使用綠色框
                self._draw_matched_label(frame, label, (0, 255, 0), text, 3)
            else:
                # 其他狀態使用原來的邏輯
                self._draw_yellow_label(frame, label, color, text, thickness)

    def _draw_matched_label(self, frame: np.ndarray, label: YellowLabel, color: tuple, 
                           text: str, thickness: int):
        """Draw matched label with green frame"""
        box = cv2.boxPoints(label.rect)
        box = np.int32(box)
        
        # 強制使用綠色框
        cv2.drawContours(frame, [box], 0, (0, 255, 0), thickness)
        
        center = label.center
        cv2.putText(frame, text, (center[0]-120, center[1]-30),
                   self.font, 0.7, (0, 255, 0), 2)  # 文字也用綠色
        cv2.putText(frame, f"Angle: {label.angle:.1f}°", 
                   (center[0]-50, center[1]+50), self.font, 0.5, (0, 255, 0), 1)
        
        # Add QR indicator if present
        if hasattr(label, 'has_qr') and label.has_qr:
            cv2.putText(frame, "QR✓", (center[0]+60, center[1]+20),
                       self.font, 0.4, (0, 255, 0), 1)

    def _get_label_style(self, label: YellowLabel, current_time: float, green_ref: str) -> tuple:
        """Get rendering style based on label state"""
        mismatch_count = label.mismatch_count
        
        if mismatch_count >= 3:
            color = (0, 0, 255) if int(current_time * 3) % 2 else (0, 0, 128)
            text = f"ALERT: {label.display_text} != {green_ref}"
            thickness = 4
        elif mismatch_count == 2:
            pulse = int(current_time * 4) % 2
            color = (0, 215, 255) if pulse else (0, 255, 255)
            text = f"WARNING: {label.display_text} (2/3)"
            thickness = 3
        elif mismatch_count == 1:
            color = (0, 165, 255)
            text = f"MONITORING: {label.display_text} (1/3)"
            thickness = 2
        else:
            color = (255, 0, 0)
            text = f"MONITORING: {label.display_text}"
            thickness = 2
        
        return color, text, thickness
    
    def _draw_green_candidate(self, frame: np.ndarray, candidate: GreenCandidate, full_text: str):
        """Draw green label candidate"""
        box = cv2.boxPoints(candidate.rect)
        box = np.int32(box)
        cv2.drawContours(frame, [box], 0, (0, 255, 0), 3)
        
        center = candidate.center
        cv2.putText(frame, f"GREEN(CONFIRMED): {full_text}", 
                   (center[0]-100, center[1]-30), self.font, 0.7, (0, 255, 0), 2)
        cv2.putText(frame, f"Angle: {candidate.angle:.1f}°", 
                   (center[0]-50, center[1]+50), self.font, 0.5, (0, 255, 0), 1)

    def _draw_yellow_label(self, frame: np.ndarray, label: YellowLabel, color: tuple, 
                          text: str, thickness: int):
        """Draw yellow label with specified style"""
        box = cv2.boxPoints(label.rect)
        box = np.int32(box)
        
        # 根據標籤狀態決定框框顏色
        if "MATCHED" in text or label.mismatch_count == 0:
            # 正確匹配時使用綠色框
            frame_color = (0, 255, 0)  # 綠色
            frame_thickness = 3
        else:
            # 其他狀態保持原色
            frame_color = color
            frame_thickness = thickness
        
        # 畫框框
        cv2.drawContours(frame, [box], 0, frame_color, frame_thickness)
        
        center = label.center
        # 文字顏色保持不變以區分狀態
        cv2.putText(frame, text, (center[0]-120, center[1]-30),
                   self.font, 0.7, color, 2)
        cv2.putText(frame, f"Angle: {label.angle:.1f}°", 
                   (center[0]-50, center[1]+50), self.font, 0.5, color, 1)
        
        # Add QR indicator if present
        if hasattr(label, 'has_qr') and label.has_qr:
            cv2.putText(frame, "QR✓", (center[0]+60, center[1]+20),
                       self.font, 0.4, color, 1)
