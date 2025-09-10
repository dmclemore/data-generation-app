from typing import List, Dict, Any
import time
from dataclasses import dataclass


@dataclass
class BatchStats:
    """Statistics for a batch generation attempt."""
    requested_count: int
    generated_count: int
    valid_count: int
    duplicate_count: int
    api_calls: int
    duration: float
    
    @property
    def success_rate(self) -> float:
        """Percentage of requested records that were successfully generated."""
        return (self.valid_count / self.requested_count) * 100 if self.requested_count > 0 else 0
    
    @property
    def duplicate_rate(self) -> float:
        """Percentage of generated records that were duplicates."""
        return (self.duplicate_count / self.generated_count) * 100 if self.generated_count > 0 else 0


class BatchManager:
    """Manages smart batching strategy for data generation."""
    
    def __init__(self, target_count: int, initial_batch_size: int = 100):
        self.target_count = target_count
        self.initial_batch_size = initial_batch_size
        self.current_batch_size = initial_batch_size
        
        # Track generation progress
        self.generated_records = []
        self.rejected_records = []
        self.batch_stats = []
        
        # Adaptive parameters
        self.min_batch_size = 50
        self.max_batch_size = 500
        self.target_duplicate_rate = 15.0  # Target <15% duplicate rate
        self.adjustment_factor = 1.2
        
        # Safety limits
        self.max_api_calls = 1200
        self.total_api_calls = 0
        self.start_time = time.time()
    
    def get_next_batch_size(self) -> int:
        """Calculate the optimal batch size for the next generation."""
        remaining_records = self.target_count - len(self.generated_records)
        
        # Don't generate more than needed
        if remaining_records <= 0:
            return 0
        
        # For the first batch, use initial size
        if not self.batch_stats:
            return min(self.current_batch_size, remaining_records)
        
        # Adjust based on recent performance
        recent_stats = self.batch_stats[-3:]  # Last 3 batches
        avg_duplicate_rate = sum(stat.duplicate_rate for stat in recent_stats) / len(recent_stats)
        avg_success_rate = sum(stat.success_rate for stat in recent_stats) / len(recent_stats)
        
        # Adjust batch size based on duplicate rate
        if avg_duplicate_rate > self.target_duplicate_rate * 1.5:  # High duplicates
            self.current_batch_size = max(
                self.min_batch_size,
                int(self.current_batch_size / self.adjustment_factor)
            )
        elif avg_duplicate_rate < self.target_duplicate_rate * 0.5 and avg_success_rate > 80:  # Low duplicates, good success
            self.current_batch_size = min(
                self.max_batch_size,
                int(self.current_batch_size * self.adjustment_factor)
            )
        
        # Consider remaining records and efficiency
        if remaining_records < self.current_batch_size * 0.3:  # Nearly done
            # Use smaller batches to avoid over-generation
            return min(remaining_records, self.current_batch_size // 2)
        
        return min(self.current_batch_size, remaining_records * 2)  # Generate extra to account for duplicates
    
    def record_batch_attempt(
        self, 
        requested: int, 
        generated: List[Dict[str, Any]], 
        valid: List[Dict[str, Any]], 
        duplicates: int,
        api_calls: int,
        duration: float
    ):
        """Record the results of a batch generation attempt."""
        stats = BatchStats(
            requested_count=requested,
            generated_count=len(generated),
            valid_count=len(valid),
            duplicate_count=duplicates,
            api_calls=api_calls,
            duration=duration
        )
        
        self.batch_stats.append(stats)
        self.total_api_calls += api_calls
        
        # Add valid records to our collection
        self.generated_records.extend(valid)
        
        # Track rejected records for pattern analysis
        rejected = [record for record in generated if record not in valid]
        self.rejected_records.extend(rejected[-50:])  # Keep last 50 for analysis
    
    def should_continue(self) -> tuple[bool, str]:
        """Check if generation should continue. Returns (should_continue, reason)."""
        # Check if we have enough records
        if len(self.generated_records) >= self.target_count:
            return False, f"Target of {self.target_count} records reached"
        
        # Check API call limits
        if self.total_api_calls >= self.max_api_calls:
            return False, f"Maximum API calls ({self.max_api_calls}) reached"
        
        # Check for poor performance (too many failed batches)
        if len(self.batch_stats) >= 5:
            recent_success_rates = [stat.success_rate for stat in self.batch_stats[-5:]]
            avg_success = sum(recent_success_rates) / len(recent_success_rates)
            if avg_success < 20:  # Less than 20% success rate
                return False, "Poor generation performance (low success rate)"
        
        return True, ""
    
    def get_progress_summary(self) -> Dict[str, Any]:
        """Get a summary of generation progress."""
        elapsed = time.time() - self.start_time
        
        summary = {
            "records_generated": len(self.generated_records),
            "target_records": self.target_count,
            "progress_percentage": (len(self.generated_records) / self.target_count) * 100,
            "batches_completed": len(self.batch_stats),
            "total_api_calls": self.total_api_calls,
            "elapsed_time_minutes": elapsed / 60,
            "current_batch_size": self.current_batch_size
        }
        
        if self.batch_stats:
            recent_stats = self.batch_stats[-5:]  # Last 5 batches
            summary.update({
                "avg_success_rate": sum(stat.success_rate for stat in recent_stats) / len(recent_stats),
                "avg_duplicate_rate": sum(stat.duplicate_rate for stat in recent_stats) / len(recent_stats),
                "estimated_time_remaining": self._estimate_time_remaining(elapsed)
            })
        
        return summary
    
    def _estimate_time_remaining(self, elapsed: float) -> float:
        """Estimate time remaining based on current progress."""
        if len(self.generated_records) == 0:
            return 0
        
        records_per_second = len(self.generated_records) / elapsed
        remaining_records = self.target_count - len(self.generated_records)
        
        if records_per_second > 0:
            return remaining_records / records_per_second / 60  # Return minutes
        return 0
    
    def get_anti_patterns(self) -> List[str]:
        """Get anti-patterns based on rejected records."""
        # Import moved to avoid circular imports
        from prompt_templates import PromptGenerator
        generator = PromptGenerator()
        return generator.extract_anti_patterns(self.rejected_records)
    
    def reset(self):
        """Reset the batch manager for a new generation session."""
        self.generated_records.clear()
        self.rejected_records.clear()
        self.batch_stats.clear()
        self.current_batch_size = self.initial_batch_size
        self.total_api_calls = 0
        self.start_time = time.time()