import time
import pandas as pd
import json
import psutil
import os
from pathlib import Path
from typing import List, Dict, Any, Optional
from tqdm import tqdm
import logging

from .schema_parser import SchemaConfig, SchemaParser
from .prompt_templates import PromptGenerator, LLMClient
from .batch_manager import BatchManager
from .similarity_detector import UniquenessDetector
from .config import SafetyConfig, ValidationConfig, EnvironmentConfig


class DataGenerator:
    """Main orchestration class for synthetic data generation."""
    
    def __init__(self, api_key: Optional[str] = None):
        self.llm_client = LLMClient(api_key)
        self.prompt_generator = PromptGenerator()
        
        # Configure logging
        logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
        self.logger = logging.getLogger(__name__)
    
    def generate_dataset(
        self, 
        schema_config: SchemaConfig, 
        output_path: str = None,
        verbose: bool = True
    ) -> pd.DataFrame:
        """
        Generate a complete dataset according to the schema configuration.
        
        Args:
            schema_config: Configuration defining the dataset schema and parameters
            output_path: Optional path to save the generated dataset
            verbose: Whether to show progress and statistics
            
        Returns:
            pandas.DataFrame containing the generated dataset
        """
        # Validate safety limits
        self._validate_safety_limits(schema_config)
        
        self.logger.info(f"Starting dataset generation: {schema_config.record_count} records")
        
        # Initialize components
        batch_manager = BatchManager(
            target_count=schema_config.record_count,
            initial_batch_size=schema_config.batch_size
        )
        uniqueness_detector = UniquenessDetector(
            record_uniqueness=schema_config.record_uniqueness,
            window_size=schema_config.uniqueness_window_size
        )
        
        # Track final records separately from uniqueness detector's sliding window
        final_records = []
        
        # Setup checkpointing
        checkpoint_path = None
        if output_path and schema_config.record_count >= 1000:  # Only for large datasets
            checkpoint_path = str(Path(output_path).with_suffix('.checkpoint.json'))
            final_records = self._load_checkpoint(checkpoint_path, schema_config, uniqueness_detector)
        
        # Generate industry context if specified
        domain_context = ""
        if schema_config.industry:
            domain_context = self._generate_domain_context(schema_config.industry)
            self.logger.info(f"Generated domain context for {schema_config.industry} industry")
        
        # Progress tracking
        if verbose:
            progress_bar = tqdm(total=schema_config.record_count, desc="Generating records")
        
        try:
            # Main generation loop - continue until we have enough records
            while len(final_records) < schema_config.record_count:
                # Check safety limits
                should_continue, reason = batch_manager.should_continue()
                if not should_continue:
                    self.logger.info(f"Generation stopped: {reason}")
                    break
                
                # Adaptive batch sizing based on keep rate
                keep_rate = uniqueness_detector.get_keep_rate()
                batch_size = self._calculate_adaptive_batch_size(
                    schema_config.batch_size, keep_rate, 
                    schema_config.record_count - len(final_records)
                )
                
                self.logger.debug(f"Generating batch of {batch_size} records (keep rate: {keep_rate:.2f})")
                
                # Check if we need to balance categories
                category_guidance = self._get_category_guidance(schema_config, uniqueness_detector)
                
                # Generate batch with retry logic and adaptive prompting
                self.logger.info(f"Generating batch {uniqueness_detector.batches_processed + 1} of {batch_size} records")
                if category_guidance:
                    self.logger.info(f"Category guidance: {category_guidance}")
                
                batch_records, api_calls, duration = self._generate_batch_with_retry(
                    schema_config, batch_size, domain_context, 
                    self._get_adaptive_anti_patterns(uniqueness_detector, keep_rate),
                    category_guidance
                )
                self.logger.info(f"Generated {len(batch_records)} raw records from LLM")
                
                # Validate records
                valid_records = self._validate_records(batch_records, schema_config)
                self.logger.info(f"Validated records: {len(valid_records)}/{len(batch_records)} passed validation")
                
                # Two-stage uniqueness filtering
                unique_records, duplicate_count = uniqueness_detector.process_batch(valid_records)
                self.logger.info(f"Uniqueness filtering: kept {len(unique_records)}, filtered {duplicate_count} duplicates")
                
                # Add unique records to final collection
                final_records.extend(unique_records)
                
                # Save checkpoint every 500 records for large datasets
                if checkpoint_path and len(final_records) % 500 == 0:
                    self._save_checkpoint(checkpoint_path, final_records, uniqueness_detector, batch_manager)
                    self.logger.info(f"Checkpoint saved: {len(final_records)} records")
                
                # Record batch results
                batch_manager.record_batch_attempt(
                    requested=batch_size,
                    generated=batch_records,
                    valid=unique_records,
                    duplicates=duplicate_count,
                    api_calls=api_calls,
                    duration=duration
                )
                
                # Update progress
                if verbose:
                    progress_bar.update(min(len(unique_records), schema_config.record_count - progress_bar.n))
                    progress_bar.set_postfix({
                        'Total': len(final_records),
                        'Batch': len(batch_manager.batch_stats),
                        'Unique': len(unique_records),
                        'Duplicates': duplicate_count,
                        'KeepRate': f"{keep_rate:.1%}"
                    })
        
        finally:
            if verbose:
                progress_bar.close()
        
        # Create final dataset (limit to requested count)
        final_records = final_records[:schema_config.record_count]
        df = pd.DataFrame(final_records)
        
        # Save dataset if path provided
        if output_path:
            self._save_dataset(df, output_path, schema_config.output_format)
            self.logger.info(f"Dataset saved to {output_path}")
            
            # Clean up checkpoint file on successful completion
            if checkpoint_path and os.path.exists(checkpoint_path):
                os.remove(checkpoint_path)
                self.logger.info("Checkpoint file cleaned up")
        
        # Print generation summary
        if verbose:
            self._print_generation_summary(batch_manager, schema_config, uniqueness_detector, df)
        
        return df
    
    def _generate_domain_context(self, industry: str) -> str:
        """Generate industry-specific context for better data generation."""
        try:
            prompt = self.prompt_generator.generate_domain_context_prompt(industry)
            context = self.llm_client.generate_text(prompt, max_tokens=500, temperature=0.3)
            return context
        except Exception as e:
            self.logger.warning(f"Failed to generate domain context: {e}")
            return f"Generate realistic data for the {industry} industry."
    
    def _generate_batch_with_retry(
        self, 
        schema_config: SchemaConfig, 
        batch_size: int, 
        domain_context: str,
        anti_patterns: List[str],
        category_guidance: str = None,
        max_retries: int = 3
    ) -> tuple[List[Dict[str, Any]], int, float]:
        """Generate a batch of records with retry logic."""
        start_time = time.time()
        api_calls = 0
        
        for attempt in range(max_retries):
            try:
                # Generate prompt with category guidance
                prompt = self.prompt_generator.generate_data_prompt(
                    schema_config, batch_size, domain_context, anti_patterns, category_guidance
                )
                
                # Use default temperature for now - adaptive logic handled elsewhere
                temperature = 0.7
                
                # Call LLM
                response = self.llm_client.generate_text(prompt, max_tokens=batch_size * 100, temperature=temperature)
                api_calls += 1
                
                # Parse response
                records = self.llm_client.parse_json_response(response)
                
                if records:
                    duration = time.time() - start_time
                    return records, api_calls, duration
                else:
                    self.logger.warning(f"Empty response on attempt {attempt + 1}")
                    
            except Exception as e:
                self.logger.warning(f"Batch generation attempt {attempt + 1} failed: {e}")
                if attempt == max_retries - 1:
                    self.logger.error(f"All {max_retries} attempts failed for batch generation")
                    break
                
                # Exponential backoff
                time.sleep(2 ** attempt)
        
        duration = time.time() - start_time
        return [], api_calls, duration
    
    def _validate_records(
        self, 
        records: List[Dict[str, Any]], 
        schema_config: SchemaConfig
    ) -> List[Dict[str, Any]]:
        """Validate records against the schema and return only valid ones."""
        valid_records = []
        
        for record in records:
            is_valid, errors = SchemaParser.validate_record(record, schema_config)
            if is_valid:
                valid_records.append(record)
            else:
                self.logger.debug(f"Invalid record rejected: {errors}")
        
        return valid_records
    
    def _save_dataset(self, df: pd.DataFrame, output_path: str, output_format: str):
        """Save the dataset in the specified format."""
        try:
            if output_format.lower() == 'csv':
                df.to_csv(output_path, index=False)
            elif output_format.lower() == 'json':
                df.to_json(output_path, orient='records', indent=2)
            elif output_format.lower() == 'parquet':
                df.to_parquet(output_path, index=False)
            else:
                self.logger.warning(f"Unknown output format '{output_format}', defaulting to CSV")
                df.to_csv(output_path, index=False)
        except Exception as e:
            self.logger.error(f"Failed to save dataset: {e}")
            raise
    
    def _calculate_adaptive_batch_size(self, base_batch_size: int, keep_rate: float, remaining_records: int) -> int:
        """Calculate adaptive batch size based on keep rate and remaining records."""
        if keep_rate < 0.15:  # Very low keep rate
            multiplier = 3.0
        elif keep_rate < 0.30:  # Low keep rate  
            multiplier = 2.0
        elif keep_rate < 0.50:  # Medium keep rate
            multiplier = 1.5
        elif keep_rate > 0.80:  # High keep rate - be more efficient
            multiplier = 0.75
        else:  # Good keep rate
            multiplier = 1.0
            
        adaptive_size = int(base_batch_size * multiplier)
        
        # If we're near the end, don't generate too many extra records
        if remaining_records < adaptive_size:
            # Generate slightly more than needed to account for filtering
            adaptive_size = min(adaptive_size, int(remaining_records * 1.5))
        
        # Respect safety limits
        return max(SafetyConfig.MIN_BATCH_SIZE, min(adaptive_size, SafetyConfig.MAX_BATCH_SIZE))
    
    def _get_adaptive_anti_patterns(self, uniqueness_detector: UniquenessDetector, keep_rate: float) -> List[str]:
        """Generate anti-patterns based on current performance."""
        anti_patterns = []
        
        if keep_rate < 0.30:
            anti_patterns.extend([
                "Generate highly diverse and creative records",
                "Avoid repetitive or templated responses",
                "Ensure each record is significantly different from others",
                "Use varied vocabulary and phrasing"
            ])
        elif keep_rate < 0.50:
            anti_patterns.extend([
                "Increase variation in generated values",
                "Avoid common patterns from previous batches"
            ])
        
        # Add temperature suggestion for very low keep rates
        if keep_rate < 0.20:
            anti_patterns.append("Be more creative and random in your generation")
            
        return anti_patterns
    
    def _get_category_guidance(self, schema_config: SchemaConfig, uniqueness_detector: UniquenessDetector) -> str:
        """Generate category guidance based on current distribution vs targets."""
        guidance_parts = []
        
        for field in schema_config.fields:
            if field.type == 'categorical' and field.percentages and field.options:
                # Create target percentages dict
                target_percentages = {}
                for option, percentage in zip(field.options, field.percentages):
                    key = str(option).lower() if isinstance(option, bool) else str(option)
                    target_percentages[key] = percentage
                
                # Check what category is needed most
                needed_category = uniqueness_detector.needs_more_of_category(field.name, target_percentages)
                if needed_category:
                    current_balance = uniqueness_detector.get_category_balance(field.name)
                    current_pct = current_balance.get(needed_category, 0)
                    target_pct = target_percentages[needed_category]
                    deficit = target_pct - current_pct
                    
                    if deficit > 0.05:  # Any significant deficit - be very explicit
                        guidance_parts.append(
                            f"CRITICAL: Generate PREDOMINANTLY records with {field.name}={needed_category}. "
                            f"FORCE STRICT BALANCE: Currently {current_pct:.1%}, must reach {target_pct:.1%}."
                        )
                    else:
                        guidance_parts.append(
                            f"Generate more records with {field.name}={needed_category} "
                            f"(currently {current_pct:.1%}, target {target_pct:.1%})"
                        )
        
        return " ".join(guidance_parts) if guidance_parts else None
    
    def _print_generation_summary(
        self, 
        batch_manager: BatchManager,
        schema_config: SchemaConfig, 
        uniqueness_detector: UniquenessDetector,
        df: pd.DataFrame
    ):
        """Print a comprehensive summary of the generation process."""
        print("\n" + "="*60)
        print("DATASET GENERATION SUMMARY")
        print("="*60)
        
        # Basic stats
        progress = batch_manager.get_progress_summary()
        print(f"Records Generated: {progress['records_generated']}")
        print(f"Target Records: {progress['target_records']}")
        print(f"Completion: {progress['progress_percentage']:.1f}%")
        print(f"Total Batches: {progress['batches_completed']}")
        print(f"API Calls Used: {progress['total_api_calls']}")
        print(f"Generation Time: {progress['elapsed_time_minutes']:.1f} minutes")
        
        # Performance stats
        if 'avg_success_rate' in progress:
            print(f"\nPerformance Metrics:")
            print(f"Average Success Rate: {progress['avg_success_rate']:.1f}%")
            print(f"Average Duplicate Rate: {progress['avg_duplicate_rate']:.1f}%")
        
        # Uniqueness statistics
        uniqueness_stats = uniqueness_detector.get_statistics()
        print(f"\nUniqueness Metrics:")
        print(f"Keep Rate: {uniqueness_stats['keep_rate']:.1%}")
        print(f"Records Generated: {uniqueness_stats['total_generated']}")
        print(f"Records Kept: {uniqueness_stats['total_kept']}")
        print(f"Records Filtered: {uniqueness_stats['total_duplicates']}")
        
        # Category balance reporting
        for field in schema_config.fields:
            if field.type == 'categorical' and field.percentages and field.options:
                balance = uniqueness_detector.get_category_balance(field.name)
                target_pcts = {str(opt).lower() if isinstance(opt, bool) else str(opt): pct 
                              for opt, pct in zip(field.options, field.percentages)}
                
                print(f"\nCategory Balance - {field.name}:")
                for category, current_pct in balance.items():
                    target_pct = target_pcts.get(category, 0)
                    print(f"  {category}: {current_pct:.1%} (target: {target_pct:.1%})")
        
        # Diversity analysis
        diversity_stats = uniqueness_detector.analyze_record_diversity(df.to_dict('records'))
        print(f"\nData Quality:")
        print(f"Diversity Score: {diversity_stats['diversity_score']:.2f}")
        print(f"Analysis: {diversity_stats['analysis']}")
        
        # Field-level diversity
        print(f"\nField Diversity:")
        for field, score in diversity_stats['field_diversity'].items():
            print(f"  {field}: {score:.2f}")
        
        print("="*60)
    
    def _validate_safety_limits(self, schema_config: SchemaConfig):
        """Validate that the configuration meets safety requirements."""
        # Check record count limits
        if schema_config.record_count > SafetyConfig.MAX_RECORDS_PER_RUN:
            raise ValueError(
                f"Record count {schema_config.record_count} exceeds maximum allowed "
                f"{SafetyConfig.MAX_RECORDS_PER_RUN}"
            )
        
        # Check batch size limits
        if schema_config.batch_size < SafetyConfig.MIN_BATCH_SIZE:
            self.logger.warning(
                f"Batch size {schema_config.batch_size} is below minimum {SafetyConfig.MIN_BATCH_SIZE}, "
                f"adjusting to minimum"
            )
            schema_config.batch_size = SafetyConfig.MIN_BATCH_SIZE
        
        if schema_config.batch_size > SafetyConfig.MAX_BATCH_SIZE:
            self.logger.warning(
                f"Batch size {schema_config.batch_size} exceeds maximum {SafetyConfig.MAX_BATCH_SIZE}, "
                f"adjusting to maximum"
            )
            schema_config.batch_size = SafetyConfig.MAX_BATCH_SIZE
        
        # Check memory availability
        available_memory = psutil.virtual_memory().available / (1024 * 1024)  # MB
        if available_memory < SafetyConfig.MAX_MEMORY_USAGE_MB:
            self.logger.warning(
                f"Available memory ({available_memory:.1f}MB) is low. "
                f"Consider reducing batch size or record count."
            )
        
        # Validate record uniqueness threshold
        if not (0.1 <= schema_config.record_uniqueness <= 1.0):
            raise ValueError(
                f"Record uniqueness threshold {schema_config.record_uniqueness} must be between 0.1 and 1.0"
            )
        
        self.logger.info("Safety validation passed")
    
    def _save_checkpoint(self, checkpoint_path: str, records: List[Dict[str, Any]], 
                       uniqueness_detector, batch_manager):
        """Save progress checkpoint for resuming large dataset generation."""
        try:
            checkpoint_data = {
                'records': records,
                'total_generated': uniqueness_detector.total_generated,
                'total_kept': uniqueness_detector.total_kept,
                'category_counts': uniqueness_detector.category_counts,
                'batches_processed': uniqueness_detector.batches_processed,
                'timestamp': time.time()
            }
            
            with open(checkpoint_path, 'w') as f:
                json.dump(checkpoint_data, f, indent=2, default=str)
                
        except Exception as e:
            self.logger.warning(f"Failed to save checkpoint: {e}")
    
    def _load_checkpoint(self, checkpoint_path: str, schema_config, uniqueness_detector) -> List[Dict[str, Any]]:
        """Load progress from checkpoint file if it exists."""
        if not os.path.exists(checkpoint_path):
            self.logger.info("No checkpoint found, starting fresh")
            return []
        
        try:
            with open(checkpoint_path, 'r') as f:
                checkpoint_data = json.load(f)
            
            records = checkpoint_data.get('records', [])
            
            # Restore uniqueness detector state
            uniqueness_detector.total_generated = checkpoint_data.get('total_generated', 0)
            uniqueness_detector.total_kept = checkpoint_data.get('total_kept', 0)
            uniqueness_detector.category_counts = checkpoint_data.get('category_counts', {})
            uniqueness_detector.batches_processed = checkpoint_data.get('batches_processed', 0)
            
            # Rebuild sliding window from recent records
            recent_records = records[-uniqueness_detector.window_size:] if records else []
            for record in recent_records:
                uniqueness_detector._add_to_window(record)
            
            checkpoint_time = checkpoint_data.get('timestamp', 0)
            age_hours = (time.time() - checkpoint_time) / 3600
            
            self.logger.info(f"Resuming from checkpoint: {len(records)} records, {age_hours:.1f}h old")
            return records
            
        except Exception as e:
            self.logger.warning(f"Failed to load checkpoint: {e}, starting fresh")
            return []
    
    def _monitor_resource_usage(self):
        """Monitor and log resource usage."""
        process = psutil.Process(os.getpid())
        memory_mb = process.memory_info().rss / (1024 * 1024)
        cpu_percent = process.cpu_percent()
        
        if memory_mb > SafetyConfig.MAX_MEMORY_USAGE_MB:
            self.logger.warning(
                f"Memory usage ({memory_mb:.1f}MB) exceeds recommended limit "
                f"({SafetyConfig.MAX_MEMORY_USAGE_MB}MB)"
            )
        
        return {
            'memory_mb': memory_mb,
            'cpu_percent': cpu_percent
        }