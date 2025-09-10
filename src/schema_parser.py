import yaml
import json
from typing import Dict, List, Any, Optional
from dataclasses import dataclass
import uuid
import re


@dataclass
class FieldDefinition:
    name: str
    type: str
    min: Optional[float] = None
    max: Optional[float] = None
    format: Optional[str] = None
    options: Optional[List[str]] = None
    percentages: Optional[List[float]] = None  # Percentage split for categorical options
    
    def validate_value(self, value: Any) -> bool:
        """Validate a value against this field definition."""
        if self.type == "string":
            if not isinstance(value, str):
                return False
            if self.format == "uuid":
                try:
                    uuid.UUID(value)
                    return True
                except ValueError:
                    return False
            return True
        elif self.type == "integer":
            if not isinstance(value, int):
                return False
            if self.min is not None and value < self.min:
                return False
            if self.max is not None and value > self.max:
                return False
            return True
        elif self.type == "float":
            if not isinstance(value, (int, float)):
                return False
            if self.min is not None and value < self.min:
                return False
            if self.max is not None and value > self.max:
                return False
            return True
        elif self.type == "categorical":
            if self.options is None:
                return False
            return value in self.options
        return False


@dataclass
class SchemaConfig:
    fields: List[FieldDefinition]
    record_count: int
    industry: Optional[str] = None
    output_format: str = "csv"
    batch_size: int = 100
    record_uniqueness: float = 0.85
    uniqueness_window_size: int = 1000


class SchemaParser:
    """Parse and validate schema definitions from YAML/JSON files or inline strings."""
    
    @staticmethod
    def from_file(file_path: str) -> SchemaConfig:
        """Load schema from YAML or JSON file."""
        with open(file_path, 'r') as f:
            if file_path.endswith('.yaml') or file_path.endswith('.yml'):
                data = yaml.safe_load(f)
            else:
                data = json.load(f)
        
        return SchemaParser._parse_schema_dict(data)
    
    @staticmethod
    def from_inline(fields_str: str, record_count: int, industry: str = None) -> SchemaConfig:
        """Parse schema from inline field string format: 'name:type:min:max,name:type:options'."""
        fields = []
        
        for field_def in fields_str.split(','):
            parts = field_def.strip().split(':')
            if len(parts) < 2:
                raise ValueError(f"Invalid field definition: {field_def}")
            
            name = parts[0].strip()
            field_type = parts[1].strip()
            
            field = FieldDefinition(name=name, type=field_type)
            
            if field_type in ["integer", "float"] and len(parts) >= 4:
                field.min = float(parts[2]) if parts[2] else None
                field.max = float(parts[3]) if parts[3] else None
            elif field_type == "categorical" and len(parts) >= 3:
                field.options = [opt.strip() for opt in parts[2].split('|')]
            elif field_type == "string" and len(parts) >= 3:
                field.format = parts[2] if parts[2] else None
            
            fields.append(field)
        
        return SchemaConfig(
            fields=fields,
            record_count=record_count,
            industry=industry,
            output_format='json'  # Default to JSON to match CLI default
        )
    
    @staticmethod
    def _parse_schema_dict(data: Dict[str, Any]) -> SchemaConfig:
        """Parse schema from dictionary representation."""
        fields = []
        for field_data in data.get('fields', []):
            field = FieldDefinition(
                name=field_data['name'],
                type=field_data['type'],
                min=field_data.get('min'),
                max=field_data.get('max'),
                format=field_data.get('format'),
                options=field_data.get('options'),
                percentages=field_data.get('percentages')
            )
            fields.append(field)
        
        config_data = data.get('config', {})
        
        return SchemaConfig(
            fields=fields,
            record_count=config_data.get('record_count', 1000),
            industry=config_data.get('industry'),
            output_format=config_data.get('output_format', 'json'),
            batch_size=config_data.get('batch_size', 100),
            record_uniqueness=config_data.get('record_uniqueness', config_data.get('max_similarity', 0.85)),  # backward compatibility
            uniqueness_window_size=config_data.get('uniqueness_window_size', 1000)
        )
    
    @staticmethod
    def validate_record(record: Dict[str, Any], schema: SchemaConfig) -> tuple[bool, List[str]]:
        """Validate a record against the schema. Returns (is_valid, error_messages)."""
        errors = []
        
        for field in schema.fields:
            if field.name not in record:
                errors.append(f"Missing required field: {field.name}")
                continue
            
            value = record[field.name]
            if not field.validate_value(value):
                errors.append(f"Invalid value for field {field.name}: {value}")
        
        return len(errors) == 0, errors