import re
from typing import Dict, List, Tuple
from config import FUZZY_MAP

class FuzzyMatcher:
    def __init__(self):
        self.substitution_map = FUZZY_MAP
        
    def apply_corrections(self, text: str) -> List[str]:
        """Generate possible corrected versions of text"""
        if not text:
            return []
        
        # Original text
        variations = [text]
        
        # Apply single character corrections
        for i, char in enumerate(text):
            if char in self.substitution_map:
                corrected = text[:i] + self.substitution_map[char] + text[i+1:]
                if corrected not in variations:
                    variations.append(corrected)
        
        # Apply multiple corrections for highly ambiguous cases
        if len(text) <= 4:  # Only for short strings like reference digits
            for variation in variations[:]:  # Copy list to avoid modification during iteration
                for i, char in enumerate(variation):
                    if char in self.substitution_map:
                        double_corrected = (variation[:i] + 
                                          self.substitution_map[char] + 
                                          variation[i+1:])
                        if double_corrected not in variations:
                            variations.append(double_corrected)
        
        return variations
    
    def fuzzy_match(self, candidate: str, target: str, threshold: float = 0.8) -> bool:
        """Check if candidate matches target with fuzzy logic"""
        if candidate == target:
            return True
        
        if len(candidate) != len(target):
            return False
        
        # Generate variations of candidate
        candidate_variations = self.apply_corrections(candidate)
        
        # Check if any variation matches target
        for variation in candidate_variations:
            if variation == target:
                return True
        
        # Levenshtein distance fallback for edge cases
        distance = self.levenshtein_distance(candidate, target)
        similarity = 1.0 - (distance / max(len(candidate), len(target)))
        
        return similarity >= threshold
    
    def levenshtein_distance(self, s1: str, s2: str) -> int:
        """Calculate Levenshtein distance between two strings"""
        if len(s1) < len(s2):
            return self.levenshtein_distance(s2, s1)
        
        if len(s2) == 0:
            return len(s1)
        
        previous_row = list(range(len(s2) + 1))
        for i, c1 in enumerate(s1):
            current_row = [i + 1]
            for j, c2 in enumerate(s2):
                insertions = previous_row[j + 1] + 1
                deletions = current_row[j] + 1
                substitutions = previous_row[j] + (c1 != c2)
                current_row.append(min(insertions, deletions, substitutions))
            previous_row = current_row
        
        return previous_row[-1]
