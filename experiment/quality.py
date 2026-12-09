import ast
from pathlib import Path
import re
import subprocess
import sys

from packaging.requirements import Requirement, InvalidRequirement
from yapf.yapflib.yapf_api import FormatCode

from utils.log import Log
from utils.security import Security
from utils.models import CheckResult
from experiment.output_contract import source_output_issues


class Quality:
    """Performs deterministic source and dependency checks before execution."""

    BLOCKED_IMPORTS = {'subprocess', 'ctypes', 'socket', 'multiprocessing', 'pickle',
                       'marshal', 'importlib', 'pty', 'resource', 'shutil', 'shelve',
                       'webbrowser', 'keyring', 'getpass', 'runpy'}
    BLOCKED_CALLS = {'eval', 'exec', 'compile', '__import__', 'system', 'popen',
                     'spawn', 'fork', 'getenv', 'expanduser', 'home', 'walk', 'chdir',
                     'environ', 'rglob', 'read_pickle', 'load_pickle'}

    def __init__(self, log: Log, security: Security) -> None:
        """Connects validation with the activity log and path policy.

        @params {Log} log: Session logger.
        @params {Security} security: Filesystem path validator.
        @returns {None}:
        """
        self.log = log
        self.security = security

    def check_syntax(self, code: str) -> CheckResult:
        """Parses Python without running generated code.

        @params {str} code: Candidate experiment source.
        @returns {CheckResult}: Syntax status and exact parser errors.
        """
        try:
            if not code.strip():
                raise ValueError('No source supplied.')
            ast.parse(code)
            compile(code, '<experiment>', 'exec')
        except (SyntaxError, ValueError) as error:
            return CheckResult(passed=False, issues=[str(error)])
        return CheckResult(passed=True)

    def check_dependencies(self, dependencies: list[str]) -> CheckResult:
        """Rejects direct URLs, local paths, installation flags and arbitrary sources.

        @params {list[str]} dependencies: Model-proposed package requirements.
        @returns {CheckResult}: Dependency policy validation outcome.
        """
        issues = []
        for value in dependencies:
            try:
                requirement = Requirement(value)
                if requirement.url or not re.fullmatch(r'[A-Za-z0-9_.-]+', requirement.name):
                    raise ValueError('Only named PyPI packages are allowed.')
                if '\n' in value or '\r' in value:
                    raise ValueError('Multiline package specifications are prohibited.')
            except (InvalidRequirement, ValueError):
                issues.append('Invalid or disallowed package requirement: ' + value[:120])
        return CheckResult(passed=not issues, issues=issues)

    def evaluate(self, code: str, dependencies: list[str], file: Path) -> tuple[str, CheckResult]:
        """Formats Python, inspects unsafe patterns and runs static Pylint checks.

        Static checks identify common violations but cannot prove confinement.
        Pylint is invoked without importing or running the generated experiment.

        @params {str} code: Candidate experiment source.
        @params {list[str]} dependencies: Candidate Python dependencies.
        @params {Path} file: Authorized location for the candidate script.
        @returns {tuple[str, CheckResult]}: Formatted source and independent check outcome.
        """
        syntax = self.check_syntax(code)
        if not syntax.passed:
            return code, syntax
        issues = self.check_dependencies(dependencies).issues.copy()
        issues.extend(source_output_issues(code))
        tree = ast.parse(code)
        definitions: set[str] = set()
        guards = 0
        for node in tree.body:
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                if node.name in definitions:
                    issues.append(f'Duplicate top-level definition: {node.name}.')
                definitions.add(node.name)
            if isinstance(node, ast.If) and '__name__' in ast.unparse(node.test) and '__main__' in ast.unparse(node.test):
                guards += 1
        if guards != 1:
            issues.append(f'Expected one main entry point; found {guards}.')
        for node in ast.walk(tree):
            if isinstance(node, (ast.Import, ast.ImportFrom)):
                names = [item.name for item in node.names] if isinstance(node, ast.Import) else [node.module or '']
                for name in names:
                    if name.split('.')[0] in self.BLOCKED_IMPORTS:
                        issues.append(f'Line {node.lineno}: blocked import {name}.')
            if isinstance(node, ast.Call):
                name = node.func.id if isinstance(node.func, ast.Name) else getattr(node.func, 'attr', '')
                if name in self.BLOCKED_CALLS:
                    issues.append(f'Line {node.lineno}: prohibited call {name}.')
            if isinstance(node, ast.Constant) and isinstance(node.value, str):
                if node.value.startswith(('/Users/', '/home/', '/etc/', '~/')) or '../' in node.value:
                    issues.append(f'Line {node.lineno}: prohibited external path pattern.')
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                args = node.args.posonlyargs + node.args.args + node.args.kwonlyargs
                if node.returns is None or any(arg.annotation is None for arg in args if arg.arg not in ('self', 'cls')):
                    self.log.warning('Quality', f'Line {node.lineno}: missing function type annotations (nonblocking).')
                doc = ast.get_docstring(node) or ''
                if '@returns' not in doc or (any(arg.arg not in ('self', 'cls') for arg in args) and '@params' not in doc):
                    self.log.warning('Quality', f'Line {node.lineno}: missing requested method documentation (nonblocking).')
        if ast.get_docstring(tree):
            self.log.warning('Quality', 'File-level docstring (nonblocking style preference).')
        if issues:
            return code, CheckResult(passed=False, issues=issues)
        try:
            code, _ = FormatCode(code, style_config=str(self.security.root / '.style.yapf'))
            file = self.security.validate_project_path(file)
            file.write_text(code, encoding='utf-8')
            self.log.success('Quality', 'YAPF formatted the generated source.')
            environment = Security.runtime_environment(file.parent.parent / '.quality_runtime')
            result = subprocess.run([sys.executable, '-m', 'pylint',
                                     '--rcfile=' + str(self.security.root / '.pylintrc'),
                                     '--persistent=no', '--score=no', '--output-format=text',
                                     '--disable=import-error', str(file)],
                                    cwd=self.security.root, env=environment, text=True,
                                    capture_output=True, timeout=60, check=False)
            self.log.info('Quality', (result.stdout + result.stderr)[-3500:] or 'Pylint: no diagnostics.')
            if result.returncode & (1 | 2 | 32):
                issues.append('Blocking Pylint diagnostics:\n' + (result.stdout + result.stderr)[-5000:])
            if result.returncode < 0:
                issues.append('Pylint terminated unexpectedly.')
        except Exception as error:
            issues.append(f'Formatting or linting failed ({type(error).__name__}).')
        self.log.info('Quality', f'Independent checks: {"passed" if not issues else "failed"}.')
        return code, CheckResult(passed=not issues, issues=issues)
