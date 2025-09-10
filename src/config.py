"""
Configuration settings and safety controls for data generation.
"""

import os
from typing import Dict, Any
from dotenv import load_dotenv

# Load environment variables from .env file
load_dotenv()


class SafetyConfig:
    """Safety limits and controls for data generation."""
    
    # Hard limits
    MAX_RECORDS_PER_RUN = 50000
    MAX_API_CALLS_PER_SESSION = 200
    MAX_GENERATION_TIME_MINUTES = 30
    MAX_MEMORY_USAGE_MB = 1000
    
    # Batch size limits
    MIN_BATCH_SIZE = 10
    MAX_BATCH_SIZE = 500
    DEFAULT_BATCH_SIZE = 100
    
    # Retry settings
    MAX_RETRIES_PER_BATCH = 3
    RETRY_BACKOFF_BASE = 2  # Exponential backoff base
    API_TIMEOUT_SECONDS = 60
    
    # Quality controls
    MIN_SUCCESS_RATE = 20.0  # Minimum 20% success rate to continue
    MAX_DUPLICATE_RATE = 80.0  # Stop if >80% duplicates consistently
    
    # Rate limiting
    REQUESTS_PER_MINUTE = 60
    REQUESTS_PER_HOUR = 3000


class EnvironmentConfig:
    """Environment and API configuration."""
    
    @staticmethod
    def get_openai_api_key() -> str:
        """Get OpenAI API key from .env file or environment."""
        api_key = os.getenv('OPENAI_API_KEY')
        if not api_key:
            raise ValueError(
                "OpenAI API key not found. Please create a .env file with OPENAI_API_KEY=your-key "
                "or set the OPENAI_API_KEY environment variable."
            )
        return api_key
    
    @staticmethod
    def get_openai_model() -> str:
        """Get OpenAI model from environment or use default."""
        return os.getenv('OPENAI_MODEL', 'gpt-4o-mini')
    
    @staticmethod
    def get_log_level() -> str:
        """Get logging level from environment."""
        return os.getenv('LOG_LEVEL', 'INFO').upper()


class ValidationConfig:
    """Data validation and quality settings."""
    
    # Field validation
    MAX_STRING_LENGTH = 1000
    MAX_NUMERIC_VALUE = 1e12
    MIN_NUMERIC_VALUE = -1e12
    
    # UUID validation patterns
    UUID_PATTERN = r'^[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}$'
    
    # Record uniqueness detection
    DEFAULT_RECORD_UNIQUENESS = 0.85
    STRING_SIMILARITY_THRESHOLD = 85  # Fuzzy match threshold
    NUMERIC_SIMILARITY_PERCENTAGE = 0.05  # 5% difference
    
    # Sliding window for uniqueness comparison
    DEFAULT_UNIQUENESS_WINDOW_SIZE = 1000
    
    # Quality metrics
    MIN_DIVERSITY_SCORE = 0.3
    DIVERSITY_WARNING_THRESHOLD = 0.5


def get_default_config() -> Dict[str, Any]:
    """Get default configuration dictionary."""
    return {
        'safety': {
            'max_records': SafetyConfig.MAX_RECORDS_PER_RUN,
            'max_api_calls': SafetyConfig.MAX_API_CALLS_PER_SESSION,
            'max_time_minutes': SafetyConfig.MAX_GENERATION_TIME_MINUTES,
            'max_memory_mb': SafetyConfig.MAX_MEMORY_USAGE_MB,
            'max_retries': SafetyConfig.MAX_RETRIES_PER_BATCH,
            'api_timeout': SafetyConfig.API_TIMEOUT_SECONDS
        },
        'batch': {
            'min_size': SafetyConfig.MIN_BATCH_SIZE,
            'max_size': SafetyConfig.MAX_BATCH_SIZE,
            'default_size': SafetyConfig.DEFAULT_BATCH_SIZE
        },
        'quality': {
            'min_success_rate': SafetyConfig.MIN_SUCCESS_RATE,
            'max_duplicate_rate': SafetyConfig.MAX_DUPLICATE_RATE,
            'record_uniqueness': ValidationConfig.DEFAULT_RECORD_UNIQUENESS,
            'uniqueness_window_size': ValidationConfig.DEFAULT_UNIQUENESS_WINDOW_SIZE,
            'min_diversity': ValidationConfig.MIN_DIVERSITY_SCORE
        },
        'api': {
            'model': EnvironmentConfig.get_openai_model(),
            'requests_per_minute': SafetyConfig.REQUESTS_PER_MINUTE,
            'requests_per_hour': SafetyConfig.REQUESTS_PER_HOUR
        },
        'validation': {
            'max_string_length': ValidationConfig.MAX_STRING_LENGTH,
            'max_numeric_value': ValidationConfig.MAX_NUMERIC_VALUE,
            'min_numeric_value': ValidationConfig.MIN_NUMERIC_VALUE
        }
    }