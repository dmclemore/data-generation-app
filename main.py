#!/usr/bin/env python3
"""
Synthetic Data Generation CLI

Generate diverse, realistic datasets for ML training using LLM capabilities.
"""

import click
import os
import sys
from pathlib import Path

from src.schema_parser import SchemaParser, SchemaConfig
from src.data_generator import DataGenerator


@click.command()
@click.option(
    '--schema', '-s',
    type=click.Path(exists=True),
    help='Path to schema configuration file (YAML or JSON)'
)
@click.option(
    '--fields', '-f',
    type=str,
    help='Inline field definition: "name:type:min:max,name:type:options" format'
)
@click.option(
    '--count', '-c',
    type=int,
    default=1000,
    help='Number of records to generate (default: 1000)'
)
@click.option(
    '--industry', '-i',
    type=str,
    help='Industry context for realistic data generation'
)
@click.option(
    '--output', '-o',
    type=click.Path(),
    required=True,
    help='Output file path for generated dataset'
)
@click.option(
    '--format',
    type=click.Choice(['csv', 'json', 'parquet'], case_sensitive=False),
    default='json',
    help='Output format (default: json)'
)
@click.option(
    '--batch-size',
    type=int,
    default=100,
    help='Initial batch size for generation (default: 100)'
)
@click.option(
    '--record-uniqueness',
    type=float,
    default=0.85,
    help='Record uniqueness threshold - higher values = more diverse data (default: 0.85)'
)
@click.option(
    '--api-key',
    type=str,
    help='OpenAI API key (can also use OPENAI_API_KEY environment variable)'
)
@click.option(
    '--quiet', '-q',
    is_flag=True,
    help='Suppress progress output'
)
@click.option(
    '--example',
    is_flag=True,
    help='Show example usage and schema format'
)
@click.option(
    '--clean-checkpoints',
    is_flag=True,
    help='Remove any existing checkpoint files before starting'
)
def main(schema, fields, count, industry, output, format, batch_size, record_uniqueness, api_key, quiet, example, clean_checkpoints):
    """Generate synthetic datasets using LLM capabilities.
    
    Examples:
    
    \b
    # Generate from schema file
    python main.py --schema config.yaml --output dataset.csv
    
    \b
    # Generate using inline schema
    python main.py --fields "name:string,age:integer:18:80,salary:float:30000:200000" \\
                   --count 1000 --industry tech --output dataset.csv
    
    \b
    # Generate retail data with custom settings
    python main.py --fields "customer_id:string:uuid,category:categorical:electronics|clothing|food" \\
                   --count 5000 --industry retail --format json --output retail_data.json
    """
    
    if example:
        show_examples()
        return
    
    # Validate inputs
    if not schema and not fields:
        click.echo("Error: Must provide either --schema file or --fields definition", err=True)
        sys.exit(1)
    
    if count <= 0 or count > 50000:
        click.echo("Error: Record count must be between 1 and 50,000", err=True)
        sys.exit(1)
    
    # Set up API key (load from .env if available)
    from src.config import EnvironmentConfig
    
    # Check if .env file exists and guide user if not
    env_file_path = Path('.env')
    if not env_file_path.exists() and not api_key and not os.getenv('OPENAI_API_KEY'):
        click.echo("Error: No API key configuration found.", err=True)
        click.echo("Please either:", err=True)
        click.echo("  1. Create a .env file: cp .env.example .env (then edit it)", err=True)
        click.echo("  2. Set environment variable: export OPENAI_API_KEY=your-key", err=True)
        click.echo("  3. Use --api-key parameter", err=True)
        sys.exit(1)
    
    try:
        if api_key:
            os.environ['OPENAI_API_KEY'] = api_key
        else:
            # This will load from .env file automatically
            EnvironmentConfig.get_openai_api_key()
    except ValueError as e:
        click.echo(f"Error: {str(e)}", err=True)
        click.echo("Hint: Check your .env file or OPENAI_API_KEY environment variable", err=True)
        sys.exit(1)
    
    try:
        # Parse schema configuration
        if schema:
            if not quiet:
                click.echo(f"Loading schema from {schema}")
            schema_config = SchemaParser.from_file(schema)
            # Override file settings with CLI arguments
            if count != 1000:  # If count was explicitly set
                schema_config.record_count = count
            if industry:  # Only override if industry was provided via CLI
                schema_config.industry = industry
        else:
            if not quiet:
                click.echo("Parsing inline field definitions")
            schema_config = SchemaParser.from_inline(fields, count, industry)
        
        # Override configuration with CLI options (only if not CLI defaults)
        if format != 'json':  # Only override if user changed from default
            schema_config.output_format = format
        if batch_size != 100:  # Only override if user changed from default
            schema_config.batch_size = batch_size  
        if record_uniqueness != 0.85:  # Only override if user changed from default
            schema_config.record_uniqueness = record_uniqueness
        
        # Validate output path
        output_path = Path(output)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        
        # Clean checkpoints if requested
        if clean_checkpoints:
            checkpoint_path = output_path.with_suffix('.checkpoint.json')
            if checkpoint_path.exists():
                checkpoint_path.unlink()
                click.echo(f"Removed checkpoint: {checkpoint_path}")
        
        if not quiet:
            click.echo(f"\nGenerating {schema_config.record_count} records...")
            click.echo(f"Industry: {schema_config.industry or 'General'}")
            click.echo(f"Output: {output} ({schema_config.output_format})")
            click.echo(f"Batch size: {schema_config.batch_size}")
            click.echo(f"Record uniqueness: {schema_config.record_uniqueness}")
            click.echo(f"Uniqueness window: {schema_config.uniqueness_window_size}")
            click.echo("")
        
        # Generate dataset
        generator = DataGenerator(api_key)
        df = generator.generate_dataset(
            schema_config=schema_config,
            output_path=str(output_path),
            verbose=not quiet
        )
        
        if not quiet:
            click.echo(f"\n✅ Successfully generated {len(df)} records")
            click.echo(f"Dataset saved to: {output_path}")
            
            # Show sample of generated data
            if len(df) > 0:
                click.echo(f"\nSample data:")
                click.echo(df.head(3).to_string(index=False))
        
    except KeyboardInterrupt:
        click.echo("\n\nGeneration cancelled by user", err=True)
        sys.exit(1)
    except Exception as e:
        click.echo(f"\nError: {str(e)}", err=True)
        if not quiet:
            import traceback
            traceback.print_exc()
        sys.exit(1)


def show_examples():
    """Show detailed examples and schema format."""
    examples = """
🚀 SYNTHETIC DATA GENERATION EXAMPLES

1. BASIC USAGE WITH SCHEMA FILE
Create a schema file (config.yaml):

fields:
  - name: "customer_id"
    type: "string" 
    format: "uuid"
  - name: "age"
    type: "integer"
    min: 18
    max: 80
  - name: "purchase_amount" 
    type: "float"
    min: 10.0
    max: 5000.0
  - name: "category"
    type: "categorical"
    options: ["electronics", "clothing", "food"]

config:
  record_count: 1000
  industry: "retail"
  output_format: "csv"

Then run:
python main.py --schema config.yaml --output dataset.csv

2. INLINE FIELD DEFINITIONS

# Simple fields
python main.py --fields "name:string,age:integer:18:80,salary:float:30000:200000" \\
               --count 1000 --output employees.csv

# Categorical fields  
python main.py --fields "product:categorical:laptop|phone|tablet,price:float:100:2000" \\
               --count 500 --industry tech --output products.csv

# With UUID format
python main.py --fields "id:string:uuid,email:string,score:integer:0:100" \\
               --count 2000 --output users.csv

3. ADVANCED OPTIONS

# JSON output with custom settings
python main.py --fields "transaction_id:string:uuid,amount:float:1:10000" \\
               --count 5000 --industry finance --format json \\
               --batch-size 200 --record-uniqueness 0.9 --output transactions.json

# Retail dataset
python main.py --fields "customer_id:string:uuid,product_category:categorical:electronics|clothing|home|books,price:float:5:500,rating:integer:1:5" \\
               --count 10000 --industry retail --output retail_data.csv

4. FIELD TYPE REFERENCE

String fields:
  name:string          # Any string
  id:string:uuid       # UUID format
  
Numeric fields:
  age:integer:18:65    # Integer between 18-65
  price:float:10:1000  # Float between 10.0-1000.0
  
Categorical fields:
  category:categorical:option1|option2|option3
  status:categorical:active|inactive|pending

5. ENVIRONMENT SETUP

# Set API key
export OPENAI_API_KEY="your-api-key-here"

# Or pass directly
python main.py --api-key "your-key" --fields "..." --output data.csv

6. OUTPUT FORMATS

--format csv      # CSV file (default)
--format json     # JSON file  
--format parquet  # Parquet file

7. PERFORMANCE TUNING

--batch-size 50      # Smaller batches for fewer duplicates
--batch-size 300     # Larger batches for speed
--record-uniqueness 0.95    # Very diverse, highly unique records
--record-uniqueness 0.7     # Less diverse, allows more similar records

For more information, see the README.md file.
"""
    click.echo(examples)


if __name__ == '__main__':
    main()