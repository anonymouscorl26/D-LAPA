"""lapa-geo-correlation: LAPA latent action to geometric motion correlation analysis.

Design choice: Pydantic v2 is used throughout for all config, schema, and result types.
Rationale: unified runtime validation, JSON/YAML serialisation, and schema documentation
in a single framework. FramePairSample opts in via ``arbitrary_types_allowed`` to hold
numpy arrays while still benefiting from Pydantic's field-level documentation.
"""

__version__ = "0.1.0"
