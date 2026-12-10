import ast
import json
import math
from pathlib import Path
from packaging.requirements import Requirement, InvalidRequirement
from packaging.utils import canonicalize_name

# Import names and distribution names are not always identical. This is a
# small library compatibility map, not a dataset or methodology catalog.
DISTRIBUTIONS = {
    'numpy': 'numpy', 'pandas': 'pandas', 'scipy': 'scipy',
    'sklearn': 'scikit-learn', 'matplotlib': 'matplotlib', 'seaborn': 'seaborn',
    'statsmodels': 'statsmodels', 'xgboost': 'xgboost', 'lightgbm': 'lightgbm',
    'plotly': 'plotly', 'joblib': 'joblib', 'PIL': 'pillow',
}


def complete_dependencies(code: str, declared: list[str], previous: list[str]) -> list[str]:
    """Preserve approved named requirements during targeted repairs.

    @params {str} code: Candidate source, never executed here.
    @params {list[str]} declared: Current candidate dependencies.
    @params {list[str]} previous: Previous candidate dependencies during repair.
    @returns {list[str]}: Requirements for independent validation.
    """
    result = {}
    invalid = []
    for value in previous + declared:
        try:
            name = canonicalize_name(Requirement(value).name)
        except InvalidRequirement:
            invalid.append(value)
        else:
            result[name] = value
    try:
        tree = ast.parse(code)
    except SyntaxError:
        return sorted(set(result.values()) | set(invalid))
    for node in ast.walk(tree):
        names = ([alias.name for alias in node.names] if isinstance(node, ast.Import)
                 else [node.module or ''] if isinstance(node, ast.ImportFrom) and not node.level else [])
        for name in names:
            package = DISTRIBUTIONS.get(name.split('.')[0])
            if package:
                result.setdefault(canonicalize_name(package), package)
    return sorted(set(result.values()) | set(invalid))


def source_output_issues(code: str) -> list[str]:
    """Identify missing output declarations and unsafe chained assignment.

    @params {str} code: Candidate source already syntax checked.
    @returns {list[str]}: Actionable pre-execution checks, not proof of runtime output.
    """
    tree = ast.parse(code)
    issues = []
    if not any(isinstance(node, ast.Constant) and isinstance(node.value, str)
               and node.value == 'metrics.json' for node in ast.walk(tree)):
        issues.append('Output contract: save actual computed results to metrics.json beside experiment.py before returning.')
    for node in ast.walk(tree):
        if (isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute)
                and isinstance(node.func.value, ast.Subscript)
                and any(k.arg == 'inplace' and isinstance(k.value, ast.Constant)
                        and k.value.value is True for k in node.keywords)):
            issues.append(f'Line {node.lineno}: chained inplace mutation may not update a pandas DataFrame; assign the returned value explicitly.')
    return issues


def inspect_metrics(path: Path) -> tuple[dict, str]:
    """Return validated results and the first precise contract violation."""
    def invalid(value, location):
        if isinstance(value, float) and not math.isfinite(value):
            return f'{location}: nonfinite number ({value}); check sample sizes and calculations.'
        if isinstance(value, dict):
            for key, item in value.items():
                issue = invalid(item, location + '[' + json.dumps(key)[:160] + ']')
                if issue:
                    return issue
        elif isinstance(value, list):
            for index, item in enumerate(value):
                issue = invalid(item, f'{location}[{index}]')
                if issue:
                    return issue
        return ''
    try:
        if path.stat().st_size > 2_000_000:
            return {}, 'metrics.json exceeds the size limit.'
        value = json.loads(path.read_text(encoding='utf-8'))
        if not isinstance(value, dict) or not value:
            return {}, 'metrics.json must contain a nonempty JSON object.'
        issue = invalid(value, '$')
        return ({}, issue) if issue else (value, '')
    except FileNotFoundError:
        return {}, 'metrics.json is missing beside experiment.py.'
    except json.JSONDecodeError as error:
        return {}, f'metrics.json has invalid JSON at line {error.lineno}, column {error.colno}.'
    except (OSError, ValueError, RecursionError) as error:
        return {}, f'metrics.json could not be validated ({type(error).__name__}).'


def read_metrics(path: Path) -> dict:
    """Return valid metrics, retaining the existing dictionary interface."""
    return inspect_metrics(path)[0]
