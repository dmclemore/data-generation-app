# 🚀 Synthetic Data Generation App

Generate realistic datasets for ML training using OpenAI. Create up to 50,000 unique records with smart duplicate detection and industry-specific contexts.

## Quick Start

```bash
# 1. Install
git clone <repository-url>
cd data-generation-app
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

# 2. Setup API key
cp .env.example .env
# Edit .env and add your OpenAI API key

# 3. Generate data
python main.py --fields "name:string,age:integer:18:80,salary:float:30000:120000" --count 100 --output data/test.json
```

## Usage

### CLI Options

```bash
python main.py [OPTIONS]

  -s, --schema PATH              Schema file in data/ directory
  -f, --fields TEXT              Inline fields: "name:type:min:max,..."
  -c, --count INTEGER            Records to generate (max: 50,000)
  -i, --industry TEXT            Industry context for realism
  -o, --output PATH              Output file (put in data/ directory)
  --format [csv|json|parquet]    Output format
  --batch-size INTEGER           Generation batch size
  --record-uniqueness FLOAT      Uniqueness threshold (0.7-0.95)
  --api-key TEXT                 OpenAI API key
```

### Field Types

**Strings:**
- `name:string` - Any text
- `email:string` - Email format
- `id:string:uuid` - UUID format

**Numbers:**
- `age:integer:18:65` - Integer range
- `price:float:10:1000` - Float range

**Categories:**
- `status:categorical:active|pending|inactive`

### Schema Files

Create config files in the `data/` directory:

```yaml
# data/my_config.yaml
fields:
  - name: "customer_id"
    type: "string"
    format: "uuid"
  - name: "age" 
    type: "integer"
    min: 18
    max: 80
  - name: "category"
    type: "categorical"
    options: ["electronics", "clothing", "books"]

config:
  record_count: 1000
  industry: "retail"
  batch_size: 100
  record_uniqueness: 0.85
```

Use with: `python main.py --schema data/my_config.yaml --output data/results.json`

## Examples

**E-commerce data:**
```bash
python main.py \
  --fields "id:string:uuid,name:string,email:string,age:integer:18:70,total:float:25:2500,category:categorical:electronics|clothing|books" \
  --count 5000 --industry "e-commerce" --output data/ecommerce.json
```

**Employee data:**
```bash
python main.py \
  --fields "id:string:uuid,name:string,dept:categorical:eng|sales|hr,salary:float:40000:200000" \
  --count 2000 --industry "tech" --output data/employees.csv --format csv
```

## Configuration

**Batch sizes:**
- Small (50-100): Better uniqueness, slower
- Large (200-500): Faster, more duplicates possible

**Uniqueness thresholds:**
- 0.95: Very diverse records
- 0.85: Good balance (default)
- 0.70: Allow more similarity

**Industry contexts:** `retail`, `finance`, `tech`, `healthcare`, `manufacturing`

## Safety & Limits

- Max 50,000 records per run
- API call limits with auto-stopping
- Memory management for large datasets
- Cost estimate: ~$2-5 for 50K records (GPT-4o-mini)
- Automatic retry and error recovery

## Troubleshooting

**API key issues:**
```bash
export OPENAI_API_KEY="your-key"
# or use --api-key parameter
```

**Poor quality:** Increase `--record-uniqueness` or reduce `--batch-size`

**Memory issues:** App auto-manages memory with sliding windows
