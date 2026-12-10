import ast
import hashlib
import json


def candidate_identity(code: str, dependencies: list[str]) -> str:
    """Fingerprint source semantics and requirements, ignoring formatting."""
    try:
        source = ast.dump(ast.parse(code), include_attributes=False)
    except SyntaxError:
        source = code.strip()
    return hashlib.sha256(json.dumps([source, sorted(set(dependencies))]).encode()).hexdigest()


def execution_feedback(stderr: str, stdout: str) -> str:
    """Put the actual exception ahead of setup chatter and warnings."""
    marker = 'Traceback (most recent call last):'
    lines = stderr.splitlines()
    schemas = [line for line in lines if line.startswith('RUNTIME_SCHEMA: ')]
    versions = [line for line in lines if line.startswith('Installed experiment packages: ')]
    body = '\n'.join(line for line in lines if not line.startswith(('RUNTIME_SCHEMA: ', 'Installed experiment packages: ')))
    trace = body[body.rfind(marker):] if marker in body else body
    # Preserve contract error even if warnings fill the bounded stderr tail.
    contract = next((line for line in lines if line.startswith('Output contract failed:')), '')
    if contract and contract not in trace[-6000:]:
        trace = contract + '\n' + trace[-4500:]
    return ('Execution failure:\n' + trace[-6000:] + '\nRuntime metadata and installed packages:\n'
            + '\n'.join(schemas)[:7000] + '\n' + '\n'.join(versions)[-6000:]
            + '\nProgram output (tail):\n' + stdout[-2000:])



def repair_stage(feedback: str) -> str:
    """Separate observed execution stages from other review failures."""
    if 'Execution failure:' in feedback:
        if 'Output contract failed:' in feedback:
            return 'output'
        if 'Execution setup failed during compatibility.' in feedback:
            return 'compatibility'
        return 'execution'
    return 'review'


# This fixed program runs only through the offline execution broker, using the
# experiment interpreter. It parses, but never evaluates, the candidate source.
PROBE_SOURCE = r'''
import ast
import importlib
import importlib.metadata
import inspect
import json
import sys
from pathlib import Path

source = Path(sys.argv[1]).read_text(encoding='utf-8')
tree = ast.parse(source)
imports = {}
for node in tree.body:
    if isinstance(node, ast.Import):
        for alias in node.names:
            imports[alias.asname or alias.name.split('.')[0]] = (alias.name if alias.asname else alias.name.split('.')[0], '')
    elif isinstance(node, ast.ImportFrom) and node.module and not node.level:
        for alias in node.names:
            if alias.name != '*':
                imports[alias.asname or alias.name] = (node.module, alias.name)
# Skip names that may be reassigned or shadowed anywhere in the program.
shadowed = {node.id for node in ast.walk(tree) if isinstance(node, ast.Name) and isinstance(node.ctx, (ast.Store, ast.Del))}
shadowed.update(node.arg for node in ast.walk(tree) if isinstance(node, ast.arg))
shadowed.update(node.name for node in ast.walk(tree) if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)))
for node in ast.walk(tree):
    if isinstance(node, (ast.Import, ast.ImportFrom)) and node not in tree.body:
        shadowed.update(alias.asname or alias.name.split('.')[0] for alias in node.names)
issues = []
edits = []
checked = 0
modules = {}
for node in ast.walk(tree):
    if not isinstance(node, ast.Call) or checked >= 100 or len(issues) >= 20:
        continue
    parts = []
    target = node.func
    while isinstance(target, ast.Attribute):
        parts.insert(0, target.attr)
        target = target.value
    if not isinstance(target, ast.Name) or target.id not in imports or target.id in shadowed:
        continue
    if any(isinstance(arg, ast.Starred) for arg in node.args) or any(k.arg is None for k in node.keywords):
        continue
    module, member = imports[target.id]
    if module not in modules and len(modules) >= 25:
        continue
    try:
        if module not in modules:
            modules[module] = importlib.import_module(module)
        obj = modules[module]
        for name in ([member] if member else []) + parts:
            obj = getattr(obj, name)
        signature = inspect.signature(obj)
    except Exception:
        # Dynamic APIs and uninspectable callables remain runtime checks.
        continue
    checked += 1
    try:
        signature.bind(*([None] * len(node.args)), **{k.arg: None for k in node.keywords})
    except TypeError as error:
        issues.append(f'Line {node.lineno}: {ast.unparse(node.func)}{signature}: {error}. Call: {ast.unparse(node)[:500]}')
        # Only transform a provably equivalent call: a contiguous positional-only
        # argument supplied by keyword, in its original evaluation order. Never
        # guess the meaning of a removed or renamed parameter.
        positional = [p for p in signature.parameters.values()
                      if p.kind == inspect.Parameter.POSITIONAL_ONLY]
        moved = []
        for keyword in node.keywords:
            index = len(node.args) + len(moved)
            if index >= len(positional) or keyword.arg != positional[index].name:
                break
            moved.append(keyword)
        if moved:
            remaining = node.keywords[len(moved):]
            try:
                signature.bind(*([None] * (len(node.args) + len(moved))),
                               **{k.arg: None for k in remaining})
            except TypeError:
                pass
            else:
                before = ast.get_source_segment(source, node)
                replacement = ast.Call(func=node.func, args=node.args + [k.value for k in moved], keywords=remaining)
                if before and len(before) <= 1000:
                    edits.append({'before': before, 'after': ast.unparse(replacement)})
# Prioritize distributions actually referenced by the candidate imports.
package_map = importlib.metadata.packages_distributions()
used = {name.lower() for module, _ in imports.values() for name in package_map.get(module.split('.')[0], [])}
versions = sorted((f'{dist.metadata.get("Name", "unknown")}=={dist.version}' for dist in importlib.metadata.distributions()), key=lambda item: (item.split('==', 1)[0].lower() not in used, item.lower()))
for version in versions[:200]:
    print('COMPATIBILITY_VERSION: ' + json.dumps(version[:250], ensure_ascii=True))
for issue in issues:
    print('COMPATIBILITY_ISSUE: ' + json.dumps(issue[:1500], ensure_ascii=True))
for edit in edits:
    print('COMPATIBILITY_EDIT: ' + json.dumps(edit, ensure_ascii=True))
print('COMPATIBILITY_REPORT: ' + json.dumps({'checked': checked, 'issue_count': len(issues)}, ensure_ascii=True))
sys.exit(2 if issues else 0)
'''


def parse_probe(stdout: str) -> dict:
    """Read the bounded structured report from the fixed offline probe."""
    result = {}
    issues, versions, edits = [], [], []
    for line in stdout.splitlines():
        prefix, sep, payload = line.partition(': ')
        if not sep or prefix not in ('COMPATIBILITY_VERSION', 'COMPATIBILITY_ISSUE', 'COMPATIBILITY_REPORT', 'COMPATIBILITY_EDIT'):
            continue
        try:
            value = json.loads(payload)
        except ValueError:
            continue
        if prefix == 'COMPATIBILITY_REPORT' and isinstance(value, dict):
            result = value
        elif prefix == 'COMPATIBILITY_VERSION' and isinstance(value, str):
            versions.append(value)
        elif prefix == 'COMPATIBILITY_ISSUE' and isinstance(value, str):
            issues.append(value)
        elif prefix == 'COMPATIBILITY_EDIT' and isinstance(value, dict):
            edits.append(value)
    if not result:
        return {}
    return {'checked': result.get('checked', 0), 'issues': issues, 'versions': versions, 'edits': edits}



def compatible_source(code: str, feedback: str) -> str:
    """Apply only exact, unique signature-proven changes from the offline probe."""
    original = code
    for line in feedback.splitlines():
        if not line.startswith('COMPATIBILITY_EDIT: '):
            continue
        try:
            edit = json.loads(line.partition(': ')[2])
            before, after = edit['before'], edit['after']
            if not isinstance(before, str) or not isinstance(after, str) or not before or code.count(before) != 1:
                continue
            code = code.replace(before, after, 1)
        except (ValueError, TypeError, KeyError):
            continue
    try:
        compile(code, '<compatibility repair>', 'exec')
    except SyntaxError:
        return original
    return code
