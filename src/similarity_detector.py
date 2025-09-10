from typing import List, Dict, Any, Set
from fuzzywuzzy import fuzz
import json
import hashlib


class UniquenessDetector:
    """Detect and filter duplicate/similar records using two-stage filtering with sliding window."""
    
    def __init__(self, record_uniqueness: float = 0.85, window_size: int = 1000):
        self.record_uniqueness = record_uniqueness
        self.window_size = window_size
        self.exact_hashes: Set[str] = set()
        self.sliding_window: List[Dict[str, Any]] = []
        
        # Configure uniqueness weights for different data types
        self.string_similarity_threshold = 85  # For fuzzywuzzy
        self.numeric_similarity_percentage = 0.05  # 5% difference threshold
        
        # Statistics
        self.total_generated = 0
        self.total_kept = 0
        self.batches_processed = 0
        self.category_counts = {}  # Track category distribution
    
    def process_batch(self, batch: List[Dict[str, Any]]) -> tuple[List[Dict[str, Any]], int]:
        """
        Two-stage filtering:
        1. Remove duplicates within batch
        2. Filter survivors against sliding window
        Returns (unique_records, total_duplicates_found)
        """
        self.batches_processed += 1
        self.total_generated += len(batch)
        
        # Stage 1: Filter internal batch duplicates
        stage1_unique = self._filter_batch_internal_duplicates(batch)
        stage1_duplicates = len(batch) - len(stage1_unique)
        
        # Stage 2: Filter against existing sliding window
        stage2_unique, stage2_duplicates = self._filter_against_existing(stage1_unique)
        
        total_duplicates = stage1_duplicates + stage2_duplicates
        self.total_kept += len(stage2_unique)
        
        return stage2_unique, total_duplicates
    
    def _filter_batch_internal_duplicates(self, batch: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """Stage 1: Remove duplicates within the batch itself."""
        unique_batch = []
        batch_hashes = set()
        
        for record in batch:
            record_hash = self._get_record_hash(record)
            if record_hash not in batch_hashes:
                unique_batch.append(record)
                batch_hashes.add(record_hash)
                
        return unique_batch
    
    def _filter_against_existing(self, batch: List[Dict[str, Any]]) -> tuple[List[Dict[str, Any]], int]:
        """Stage 2: Filter batch against sliding window of existing records."""
        unique_records = []
        duplicate_count = 0
        
        for record in batch:
            if not self._is_similar_to_existing(record):
                unique_records.append(record)
                self._add_to_window(record)
            else:
                duplicate_count += 1
        
        return unique_records, duplicate_count
    
    def _add_to_window(self, record: Dict[str, Any]):
        """Add record to sliding window, maintaining size limit."""
        self.sliding_window.append(record)
        record_hash = self._get_record_hash(record)
        self.exact_hashes.add(record_hash)
        
        # Track category distribution
        self._update_category_counts(record, increment=True)
        
        # Maintain window size
        if len(self.sliding_window) > self.window_size:
            removed = self.sliding_window.pop(0)
            removed_hash = self._get_record_hash(removed)
            self.exact_hashes.discard(removed_hash)
            # Update category counts for removed record
            self._update_category_counts(removed, increment=False)
    
    def _is_similar_to_existing(self, record: Dict[str, Any]) -> bool:
        """Check if record is too similar to records in sliding window."""
        record_hash = self._get_record_hash(record)
        
        # Check exact duplicates first (fast)
        if record_hash in self.exact_hashes:
            return True
        
        # Check similarity against sliding window
        for existing in self.sliding_window:
            similarity = self._calculate_similarity(record, existing)
            if similarity >= self.record_uniqueness:
                return True
        
        return False
    
    def _get_record_hash(self, record: Dict[str, Any]) -> str:
        """Compute a hash for exact duplicate detection."""
        # Sort keys for consistent hashing
        sorted_items = sorted(record.items())
        record_str = json.dumps(sorted_items, sort_keys=True, default=str)
        return hashlib.md5(record_str.encode()).hexdigest()
    
    def _calculate_similarity(self, record1: Dict[str, Any], record2: Dict[str, Any]) -> float:
        """Calculate overall similarity between two records (0.0 to 1.0)."""
        if not record1 or not record2:
            return 0.0
        
        # Get all unique field names
        all_fields = set(record1.keys()) | set(record2.keys())
        if not all_fields:
            return 0.0
        
        field_similarities = []
        
        for field in all_fields:
            val1 = record1.get(field)
            val2 = record2.get(field)
            
            # Missing field penalty
            if val1 is None or val2 is None:
                field_similarities.append(0.0)
                continue
            
            # Calculate field-specific similarity
            field_sim = self._calculate_field_similarity(val1, val2)
            field_similarities.append(field_sim)
        
        # Return average similarity across all fields
        return sum(field_similarities) / len(field_similarities)
    
    def _calculate_field_similarity(self, val1: Any, val2: Any) -> float:
        """Calculate similarity between two field values."""
        # Exact match
        if val1 == val2:
            return 1.0
        
        # Type mismatch
        if type(val1) != type(val2):
            return 0.0
        
        # String similarity
        if isinstance(val1, str) and isinstance(val2, str):
            # Use fuzzy string matching
            fuzzy_ratio = fuzz.ratio(str(val1).lower(), str(val2).lower())
            return fuzzy_ratio / 100.0
        
        # Numeric similarity
        elif isinstance(val1, (int, float)) and isinstance(val2, (int, float)):
            if val1 == 0 and val2 == 0:
                return 1.0
            elif val1 == 0 or val2 == 0:
                return 0.0
            else:
                # Calculate percentage difference
                diff = abs(val1 - val2) / max(abs(val1), abs(val2))
                return max(0.0, 1.0 - (diff / self.numeric_similarity_percentage))
        
        # Boolean or other types
        return 1.0 if val1 == val2 else 0.0
    
    def get_keep_rate(self) -> float:
        """Get the percentage of generated records that were kept."""
        if self.total_generated == 0:
            return 1.0
        return self.total_kept / self.total_generated
    
    def get_statistics(self) -> Dict[str, Any]:
        """Get processing statistics."""
        keep_rate = self.get_keep_rate()
        return {
            'total_generated': self.total_generated,
            'total_kept': self.total_kept,
            'total_duplicates': self.total_generated - self.total_kept,
            'keep_rate': keep_rate,
            'duplicate_rate': 1.0 - keep_rate,
            'batches_processed': self.batches_processed,
            'window_size': len(self.sliding_window),
            'window_capacity': self.window_size
        }
    
    def analyze_record_diversity(self, records: List[Dict[str, Any]]) -> Dict[str, Any]:
        """Analyze the diversity of a dataset."""
        if not records:
            return {
                'diversity_score': 0.0,
                'analysis': 'No records to analyze',
                'field_diversity': {}
            }
        
        # Calculate field-level diversity
        field_diversity = {}
        all_fields = set()
        for record in records:
            all_fields.update(record.keys())
        
        for field in all_fields:
            values = [record.get(field) for record in records if field in record]
            unique_values = len(set(str(v) for v in values if v is not None))
            total_values = len([v for v in values if v is not None])
            
            if total_values > 0:
                field_diversity[field] = unique_values / total_values
            else:
                field_diversity[field] = 0.0
        
        # Overall diversity score (average of field diversities)
        if field_diversity:
            overall_diversity = sum(field_diversity.values()) / len(field_diversity)
        else:
            overall_diversity = 0.0
        
        # Generate analysis text
        if overall_diversity >= 0.8:
            analysis = "Excellent diversity - records are highly unique"
        elif overall_diversity >= 0.6:
            analysis = "Good diversity - most records are unique with some patterns"
        elif overall_diversity >= 0.4:
            analysis = "Moderate diversity - some repetitive patterns detected"
        elif overall_diversity >= 0.2:
            analysis = "Low diversity - many similar records detected"
        else:
            analysis = "Very low diversity - high repetition in dataset"
        
        return {
            'diversity_score': overall_diversity,
            'analysis': analysis,
            'field_diversity': field_diversity
        }
    
    def _update_category_counts(self, record: Dict[str, Any], increment: bool = True):
        """Update category distribution tracking."""
        for field_name, value in record.items():
            if isinstance(value, (bool, str)) and value in [True, False, 'true', 'false']:
                # Normalize boolean representation
                normalized_value = str(value).lower()
                category_key = f"{field_name}:{normalized_value}"
                
                if increment:
                    self.category_counts[category_key] = self.category_counts.get(category_key, 0) + 1
                else:
                    self.category_counts[category_key] = max(0, self.category_counts.get(category_key, 0) - 1)
    
    def get_category_balance(self, field_name: str) -> Dict[str, float]:
        """Get current balance for a categorical field."""
        field_counts = {}
        total = 0
        
        for key, count in self.category_counts.items():
            if key.startswith(f"{field_name}:"):
                value = key.split(':', 1)[1]
                field_counts[value] = count
                total += count
        
        if total == 0:
            return {}
        
        return {value: count/total for value, count in field_counts.items()}
    
    def needs_more_of_category(self, field_name: str, target_percentages: Dict[str, float]) -> str:
        """Determine which category needs more records to meet target percentage."""
        current_balance = self.get_category_balance(field_name)
        
        if not current_balance:
            # No records yet, return first target category
            return list(target_percentages.keys())[0]
        
        # Find category that's most under-represented
        max_deficit = -1
        needed_category = None
        
        for category, target_pct in target_percentages.items():
            current_pct = current_balance.get(category, 0.0)
            deficit = target_pct - current_pct
            
            if deficit > max_deficit:
                max_deficit = deficit
                needed_category = category
        
        return needed_category if max_deficit > 0.01 else None  # 1% tolerance for strict balance