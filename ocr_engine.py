import cv2
import numpy as np
import re
import easyocr
import torch
from typing import List, Tuple, Optional
from config import OCR_CONFIDENCE_THRESHOLD, OCR_SCALE_FACTOR, USE_GPU
from typing import Dict


class OCREngine:
    def __init__(self):
        self.call_count = 0
        print(f"CUDA Available: {torch.cuda.is_available()}")
        
        try:
            if USE_GPU and torch.cuda.is_available():
                self.reader = easyocr.Reader(['en'], gpu=True)
                print("EasyOCR initialized with GPU acceleration")
            else:
                self.reader = easyocr.Reader(['en'], gpu=False)
                print("EasyOCR initialized with CPU")
        except Exception as e:
            print(f"OCR initialization error: {e}")
            self.reader = easyocr.Reader(['en'], gpu=False)
    
    def preprocess_image(self, image: np.ndarray) -> List[np.ndarray]:
        """Enhanced preprocessing for better digit recognition"""
        if image is None or image.size == 0:
            return []
        
        # Scale up small images
        height, width = image.shape[:2]
        if height < 40:
            image = cv2.resize(image, (width * OCR_SCALE_FACTOR, height * OCR_SCALE_FACTOR), 
                             interpolation=cv2.INTER_CUBIC)
        
        # Convert to grayscale if needed
        if len(image.shape) == 3:
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        else:
            gray = image
        
        # Enhanced contrast
        clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8,8))
        enhanced = clahe.apply(gray)
        
        # Multiple binarization methods
        processed_images = []
        
        # Adaptive threshold
        binary1 = cv2.adaptiveThreshold(enhanced, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, 
                                       cv2.THRESH_BINARY, 11, 2)
        processed_images.append(binary1)
        
        # Otsu threshold
        _, binary2 = cv2.threshold(enhanced, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        processed_images.append(binary2)
        
        # Morphological cleaning
        kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (2, 2))
        for i, binary in enumerate(processed_images):
            processed_images[i] = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, kernel)
        
        return processed_images
    
    def post_process_text(self, text: str, preserve_prefix: bool = True) -> str:
        """Post-process OCR results with optional prefix preservation"""
        # Clean non-alphanumeric characters except hyphens
        text = re.sub(r'[^A-Za-z0-9\-]', '', text)
        
        if preserve_prefix:
            # Separate letter prefix from rest
            match = re.match(r'^([A-Za-z]*)(.*)', text)
            if match:
                prefix = match.group(1).upper()
                rest = match.group(2)
                
                # Apply corrections only to non-prefix part
                corrections = {
                    'O': '0', 'o': '0', 'I': '1', 'l': '1', 
                    'S': '5', 's': '5', 'B': '8', 'D': '0', 'G': '6', 'Z': '2'
                }
                
                for wrong, correct in corrections.items():
                    rest = rest.replace(wrong, correct)
                
                return prefix + rest
        
        return text.upper()
    
    def extract_text(self, image: np.ndarray, preserve_prefix: bool = True) -> str:
        """Extract text from image using enhanced OCR"""
        self.call_count += 1
        
        if image is None or image.size == 0:
            return ""
        
        try:
            processed_images = self.preprocess_image(image)
            if not processed_images:
                processed_images = [image]
            
            all_results = []
            for processed_img in processed_images:
                results = self.reader.readtext(processed_img)
                for (bbox, text, confidence) in results:
                    if confidence > OCR_CONFIDENCE_THRESHOLD:
                        corrected_text = self.post_process_text(text, preserve_prefix)
                        all_results.append((corrected_text, confidence))
            
            if not all_results:
                return ""
            
            # Return highest confidence result
            best_result = max(all_results, key=lambda x: x[1])
            return best_result[0].strip()
        
        except Exception as e:
            print(f"OCR error: {e}")
            return ""
    
    def extract_green_format(self, image: np.ndarray) -> Tuple[str, str]:
        """Extract green label in XX-12345678 format"""
        text = self.extract_text(image, preserve_prefix=True).upper()
        
        if not text:
            return "", ""
        
        # Clean separators
        processed_text = text
        for sep in ['_', '|', '=', '~']:
            processed_text = processed_text.replace(sep, '-')
        
        # Pattern matching for XX-12345678 format
        patterns = [
            r'([A-Z]{2})-(\d{8})',           # XX-12345678
            r'([A-Z]{2})(\d{8})',            # XX12345678  
            r'([A-Z]{2})[.\s](\d{8})',       # XX.12345678 or XX 12345678
        ]
        
        for pattern in patterns:
            matches = re.findall(pattern, processed_text)
            for match in matches:
                letters, digits = match
                if len(letters) == 2 and len(digits) == 8 and digits.isdigit():
                    full_format = f"{letters}-{digits}"
                    last_four = digits[-4:]
                    return full_format, last_four
        
        return "", ""
    
    def extract_yellow_digits(self, image: np.ndarray) -> Tuple[str, str]:
        """Extract exactly 5 digits from yellow label, return last 4"""
        text = self.extract_text(image, preserve_prefix=False)
        
        # Force 5-digit extraction
        five_digits = re.findall(r'\d{5}', text)
        if five_digits:
            full_digits = five_digits[0]
            last_four = full_digits[-4:]
            return full_digits, last_four
        
        # Fallback: extract all digits and check length
        all_digits = re.sub(r'[^0-9]', '', text)
        if len(all_digits) == 5:
            return all_digits, all_digits[-4:]
        
        return "", ""
    
    def get_stats(self) -> Dict:
        """Get OCR performance statistics"""
        return {
            'total_calls': self.call_count,
            'gpu_enabled': USE_GPU and torch.cuda.is_available()
        }
