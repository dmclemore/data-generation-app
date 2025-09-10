from typing import List, Dict, Any, Optional
from .schema_parser import SchemaConfig, FieldDefinition
import json


class PromptGenerator:
    """Generate prompts for LLM-based data generation."""
    
    DOMAIN_CONTEXT_TEMPLATE = """Generate a brief context summary for the {industry} industry including:
- Typical value ranges for common metrics
- Industry-specific terminology and patterns  
- Realistic relationships between data fields
Keep it concise (2-3 paragraphs max)."""

    DATA_GENERATION_TEMPLATE = """Generate exactly {batch_size} realistic website contact form submissions for a {industry} company.

These should represent real messages that companies receive through their "Contact Us", "Request Quote", "Get Support", or "Inquiry" forms on their websites.

Schema requirements:
{field_definitions}

Industry Context: {domain_context}

Form Submission Context:
- Mix legitimate business inquiries (pricing, support, partnerships, technical questions)
- Include varied spam attempts (but make them look legitimate in subjects):
  * SOLICITATIONS: Unwanted sales pitches disguised as business inquiries
  * PHISHING: Fake alerts with legitimate-sounding subjects like "Account Update Required"
  * FAKE URGENT ORDERS: Large orders with payment/shipping problems, professional subjects
  * SUSPICIOUS PARTNERSHIPS: Vague partnerships with business-like subjects
  * PROMOTIONAL SPAM: Unsolicited offers with professional subject lines
- CRITICAL: Spam should have PROFESSIONAL, LEGITIMATE-LOOKING subjects
- AVOID obvious spam subjects like "Fake Security Alert", "Phishing Attempt", "Spam Offer"
- Spam subjects should look like real business inquiries: "Partnership Inquiry", "Account Services", "Order Processing"
- Make the spam obvious in the MESSAGE content, not the subject line
- Vary the tone from professional to casual to suspicious
- Spam indicators: urgency tactics, too-good-to-be-true offers, poor grammar, generic greetings

Requirements:
- Each record must be unique and realistic
- Follow the exact field types and constraints  
- Respect any percentage distributions specified
- Return ONLY a valid JSON array, no other text
- Avoid these patterns: {anti_patterns}

IMPORTANT: Return only valid JSON like this example:
[{{"field1": "value1", "field2": "value2"}}, {{"field1": "value3", "field2": "value4"}}]"""

    def __init__(self):
        self.industry_contexts = {}
        
    def generate_domain_context_prompt(self, industry: str) -> str:
        """Generate a prompt to get industry-specific context."""
        return self.DOMAIN_CONTEXT_TEMPLATE.format(industry=industry)
    
    def generate_data_prompt(
        self, 
        schema: SchemaConfig, 
        batch_size: int,
        domain_context: str = "",
        anti_patterns: List[str] = None,
        category_guidance: str = None
    ) -> str:
        """Generate a prompt for data generation."""
        industry = schema.industry or "general business"
        anti_patterns = anti_patterns or []
        
        field_definitions = self._format_field_definitions(schema.fields)
        anti_patterns_str = "\n".join(f"- {pattern}" for pattern in anti_patterns)
        
        # Add category guidance if provided
        guidance_section = ""
        if category_guidance:
            guidance_section = f"\n\nCATEGORY BALANCE GUIDANCE:\n{category_guidance}"
        
        return self.DATA_GENERATION_TEMPLATE.format(
            batch_size=batch_size,
            industry=industry,
            field_definitions=field_definitions,
            domain_context=domain_context,
            anti_patterns=anti_patterns_str if anti_patterns else "None"
        ) + guidance_section
    
    def _format_field_definitions(self, fields: List[FieldDefinition]) -> str:
        """Format field definitions for the prompt."""
        definitions = []
        
        for field in fields:
            definition = f"- {field.name}: {field.type}"
            
            if field.type in ["integer", "float"]:
                constraints = []
                if field.min is not None:
                    constraints.append(f"min={field.min}")
                if field.max is not None:
                    constraints.append(f"max={field.max}")
                if constraints:
                    definition += f" ({', '.join(constraints)})"
            
            elif field.type == "categorical":
                if field.options:
                    # Convert all options to strings for display
                    option_strs = [str(opt).lower() if isinstance(opt, bool) else str(opt) for opt in field.options]
                    definition += f" (options: {', '.join(option_strs)})"
                    
                    # Add percentage guidance if specified
                    if field.percentages and len(field.percentages) == len(field.options):
                        percentages_info = []
                        for opt, pct in zip(field.options, field.percentages):
                            opt_str = str(opt).lower() if isinstance(opt, bool) else str(opt)
                            percentages_info.append(f"{opt_str}:{pct*100:.0f}%")
                        definition += f" - Target distribution: {', '.join(percentages_info)}"
            
            elif field.type == "string":
                if field.format:
                    definition += f" (format: {field.format})"
            
            definitions.append(definition)
        
        return "\n".join(definitions)
    
    def extract_anti_patterns(self, rejected_records: List[Dict[str, Any]]) -> List[str]:
        """Extract patterns from rejected records to avoid in future generations."""
        patterns = []
        
        if not rejected_records:
            return patterns
        
        # Look for common categorical values that appear too frequently
        categorical_counts = {}
        for record in rejected_records:
            for key, value in record.items():
                if isinstance(value, str) and len(value) < 50:  # Likely categorical
                    if key not in categorical_counts:
                        categorical_counts[key] = {}
                    categorical_counts[key][value] = categorical_counts[key].get(value, 0) + 1
        
        # Find overused values
        for field, value_counts in categorical_counts.items():
            total = sum(value_counts.values())
            for value, count in value_counts.items():
                if count / total > 0.3:  # Appears in >30% of rejected records
                    patterns.append(f"Avoid overusing '{value}' for field '{field}'")
        
        # Look for repeated numeric patterns
        numeric_patterns = {}
        for record in rejected_records:
            for key, value in record.items():
                if isinstance(value, (int, float)):
                    if key not in numeric_patterns:
                        numeric_patterns[key] = []
                    numeric_patterns[key].append(value)
        
        for field, values in numeric_patterns.items():
            if len(set(values)) < len(values) * 0.7:  # Low diversity
                patterns.append(f"Increase diversity in numeric values for field '{field}'")
        
        return patterns[:5]  # Limit to top 5 patterns


class LLMClient:
    """Simple wrapper for OpenAI API calls."""
    
    def __init__(self, api_key: str = None):
        import openai
        import os
        
        # Get API key from parameter, environment, or .env file
        if not api_key:
            api_key = os.getenv("OPENAI_API_KEY")
            
        if not api_key:
            raise ValueError("OpenAI API key not provided. Set OPENAI_API_KEY environment variable or create .env file.")
        
        self.client = openai.OpenAI(api_key=api_key)
    
    def generate_text(self, prompt: str, max_tokens: int = 2000, temperature: float = 0.7) -> str:
        """Generate text using OpenAI API."""
        try:
            # Use the configured model from environment
            from .config import EnvironmentConfig
            model = EnvironmentConfig.get_openai_model()
            
            response = self.client.chat.completions.create(
                model=model,
                messages=[{"role": "user", "content": prompt}],
                max_tokens=max_tokens,
                temperature=temperature
            )
            return response.choices[0].message.content.strip()
        except Exception as e:
            raise Exception(f"OpenAI API error: {str(e)}")
    
    def parse_json_response(self, response: str) -> List[Dict[str, Any]]:
        """Parse JSON response from LLM, handling common formatting issues."""
        import re
        import logging
        
        logger = logging.getLogger(__name__)
        response = response.strip()
        
        logger.debug(f"Raw LLM response (first 500 chars): {response[:500]}...")
        
        if not response:
            logger.warning("Empty response from LLM")
            return []
        
        # Strategy 1: Look for JSON array with proper bracket matching
        json_arrays = self._extract_json_arrays(response)
        for json_str in json_arrays:
            try:
                parsed = json.loads(json_str)
                if isinstance(parsed, list) and len(parsed) > 0:
                    logger.info(f"Successfully parsed JSON array with {len(parsed)} records")
                    return parsed
                else:
                    logger.warning(f"Parsed JSON but got {type(parsed)} instead of list")
            except json.JSONDecodeError as e:
                logger.debug(f"JSON decode failed for array: {e}")
                continue
        
        # Strategy 2: Simple bracket search (fallback)
        start_idx = response.find('[')
        end_idx = response.rfind(']')
        
        if start_idx != -1 and end_idx != -1 and end_idx > start_idx:
            json_str = response[start_idx:end_idx + 1]
            
            # Try multiple repair strategies
            repair_strategies = [
                lambda s: s,  # Original
                lambda s: s.replace("'", '"'),  # Single to double quotes
                lambda s: s.replace('True', 'true').replace('False', 'false').replace('None', 'null'),  # Python to JSON
                lambda s: re.sub(r'(\w+):', r'"\1":', s),  # Unquoted keys
                lambda s: re.sub(r',\s*}', '}', s),  # Trailing commas in objects
                lambda s: re.sub(r',\s*]', ']', s),  # Trailing commas in arrays
            ]
            
            for strategy in repair_strategies:
                try:
                    repaired = strategy(json_str)
                    parsed = json.loads(repaired)
                    if isinstance(parsed, list):
                        logger.info(f"Successfully parsed with repair strategy, got {len(parsed)} records")
                        return parsed
                    else:
                        logger.debug(f"Repair strategy returned {type(parsed)} instead of list")
                except (json.JSONDecodeError, TypeError) as e:
                    logger.debug(f"Repair strategy failed: {e}")
                    continue
        
        # Strategy 3: Look for individual JSON objects
        objects = re.findall(r'\{[^{}]*\}', response)
        if objects:
            try:
                # Try to construct array from individual objects
                combined = '[' + ','.join(objects) + ']'
                result = json.loads(combined)
                logger.info(f"Successfully combined individual objects into array of {len(result)} records")
                return result
            except json.JSONDecodeError as e:
                logger.debug(f"Individual object combining failed: {e}")
                pass
        
        logger.error(f"All JSON parsing strategies failed. Response: {response}")
        raise ValueError(f"Failed to parse JSON from response. Response preview: {response[:200]}...")
    
    def _extract_json_arrays(self, text: str) -> List[str]:
        """Extract JSON arrays using bracket matching."""
        arrays = []
        bracket_count = 0
        start_pos = None
        
        for i, char in enumerate(text):
            if char == '[':
                if bracket_count == 0:
                    start_pos = i
                bracket_count += 1
            elif char == ']':
                bracket_count -= 1
                if bracket_count == 0 and start_pos is not None:
                    arrays.append(text[start_pos:i + 1])
                    start_pos = None
        
        return arrays