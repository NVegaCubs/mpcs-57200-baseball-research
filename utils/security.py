from pathlib import Path
import re
import json
import os
import subprocess
import sys

from utils.exceptions import SecurityError


class Security:
    """Validate project paths and construct the fail-closed OS confinement policy."""

    def __init__(self, root: Path) -> None:
        """Establish a fixed project root for all managed filesystem operations.

        @params {Path} root: Directory containing the application source.
        @returns {None}:
        """
        self.root = root.resolve()

    def validate_project_path(self, path: Path) -> Path:
        """Resolve a project path and reject traversal and symlinks, including
        symlinks pointing back into the project. This is an application guard,
        not a defense against hostile concurrent filesystem modifications.

        @params {Path} path: Absolute or project-relative path to validate.
        @returns {Path}: Validated absolute path inside the project.
        """
        candidate = path if path.is_absolute() else self.root / path
        try:
            relative = candidate.relative_to(self.root)
        except ValueError as error:
            raise SecurityError('Path is outside the project.') from error
        current = self.root
        for part in relative.parts:
            if part == '..':
                raise SecurityError('Parent directory traversal is prohibited.')
            current = current / part
            if current.is_symlink():
                raise SecurityError('Symbolic links are prohibited.')
            if current.is_file() and current.stat().st_nlink > 1:
                raise SecurityError('Hard-linked files are prohibited.')
        resolved = current.resolve()
        if not resolved.is_relative_to(self.root):
            raise SecurityError('Path is outside the project.')
        return resolved

    def experiment_directory(self, experiment_id: str) -> Path:
        """Determine the authorized directory for one experiment identifier.

        @params {str} experiment_id: UUID4 identifier in lowercase hex form.
        @returns {Path}: Validated experiment directory.
        """
        if not re.fullmatch(r'[0-9a-f]{32}', experiment_id):
            raise SecurityError('Invalid experiment identifier.')
        return self.validate_project_path(Path('experiments') / experiment_id)

    def validate_experiment_path(self, experiment_id: str, path: Path) -> Path:
        """Reject paths outside the current experiment's authorized directory.

        @params {str} experiment_id: Identifier of the active experiment.
        @params {Path} path: Absolute or experiment-relative path.
        @returns {Path}: Validated absolute path inside the experiment.
        """
        root = self.experiment_directory(experiment_id)
        result = self.validate_project_path(path if path.is_absolute() else root / path)
        if not result.is_relative_to(root):
            raise SecurityError('Path is outside the active experiment.')
        return result

    @staticmethod
    def runtime_environment(root: Path, include_credentials: bool = False, create: bool = True) -> dict[str, str]:
        """Creates a clean process environment with all writable caches under root.

        @params {Path} root: Authorized runtime directory.
        @params {bool} include_credentials: Whether the trusted application receives the API key.
        @params {bool} create: Whether to create the validated runtime directories.
        @returns {dict[str, str]}: Minimal environment; experiments receive no credentials.
        """
        keys = ('LANG', 'LC_ALL', 'SYSTEMROOT', 'WINDIR')
        if include_credentials:
            keys += ('OPENAI_API_KEY', 'OPENAI_ORG_ID')
        environment = {key: os.environ[key] for key in keys if key in os.environ}
        environment['PATH'] = '/usr/bin:/bin'
        for key, name in {'HOME': 'home', 'USERPROFILE': 'home', 'XDG_CONFIG_HOME': 'config',
                          'XDG_CACHE_HOME': 'cache', 'XDG_DATA_HOME': 'data', 'TMPDIR': 'tmp',
                          'TEMP': 'tmp', 'TMP': 'tmp', 'PIP_CACHE_DIR': 'pip',
                          'MPLCONFIGDIR': 'matplotlib', 'APPDATA': 'config',
                          'LOCALAPPDATA': 'cache'}.items():
            directory = Security(root).validate_project_path(root / name)
            if create:
                directory.mkdir(parents=True, exist_ok=True)
            elif not directory.is_dir():
                raise SecurityError('Required runtime directory is missing.')
            environment[key] = str(directory)
        environment.update({'PYTHONNOUSERSITE': '1', 'PYTHONDONTWRITEBYTECODE': '1',
                            'PIP_CONFIG_FILE': os.devnull, 'PIP_DISABLE_PIP_VERSION_CHECK': '1',
                            'STREAMLIT_BROWSER_GATHER_USAGE_STATS': 'false',
                            'LANGCHAIN_TRACING_V2': 'false', 'LANGSMITH_TRACING': 'false',
                            'MPLBACKEND': 'Agg', 'PYTHONUNBUFFERED': '1'})
        return environment

    def confinement_command(self, scope: Path, command: list[str], network: bool) -> list[str]:
        """Constructs a deny-by-default macOS seatbelt profile for one authorized scope.

        This uses the system sandbox-exec binary when available. Python and
        system runtime libraries are read-only exceptions. It is not a portable
        or formally audited sandbox; unsupported systems are rejected.

        @params {Path} scope: Project or active experiment directory.
        @params {list[str]} command: Explicit executable and arguments.
        @params {bool} network: Whether network access is needed for the stage.
        @returns {list[str]}: Sandboxed command, never an unrestricted fallback.
        """
        scope = self.validate_project_path(scope)
        sandbox = Path('/usr/bin/sandbox-exec')
        if sys.platform != 'darwin' or not sandbox.is_file():
            raise SecurityError('Required macOS filesystem confinement is unavailable. No unrestricted process will be launched.')
        runtime = {Path(sys.base_prefix).resolve(), Path(sys._base_executable).resolve(),
                   Path('/System'), Path('/usr/lib'), Path('/usr/share'), Path('/usr/bin'),
                   Path('/bin'), Path('/Library/Apple/System'), Path('/private/var/db/timezone'),
                   Path('/private/var/db/dyld'), Path('/System/Volumes/Preboot/Cryptexes/OS/usr/lib'),
                   Path('/private/etc/ssl'), Path('/private/etc/hosts'),
                   Path('/private/etc/resolv.conf'), Path('/private/etc/localtime')}
        if network:
            runtime.update({Path('/private/var/run/resolv.conf'),
                            Path('/private/etc/resolv.conf').resolve(),
                            Path('/private/var/run/mDNSResponder')})
        # Read-only exceptions for required Homebrew runtime libraries.
        for prefix in ('/opt/homebrew', '/usr/local'):
            for name in ('openssl@3', 'sqlite', 'readline', 'xz', 'libffi',
                         'expat', 'mpdecimal', 'zstd', 'bzip2', 'ca-certificates'):
                for directory in ('Cellar', 'opt'):
                    library_path = Path(prefix) / directory / name
                    runtime.update((library_path, library_path.resolve()))
            for certificate in ('etc/openssl@3/cert.pem', 'etc/ca-certificates/cert.pem'):
                certificate_path = Path(prefix) / certificate
                runtime.update((certificate_path, certificate_path.resolve()))
        reads = ' '.join('(subpath ' + json.dumps(str(item)) + ')' for item in sorted(runtime | {scope}))
        ancestors = set(scope.parents)
        for item in runtime:
            ancestors.update(item.parents)
        metadata = ' '.join('(literal ' + json.dumps(str(item)) + ')'
                            for item in sorted(ancestors))
        profile = ('(version 1) (deny default) (allow process*) (allow sysctl-read) '
                   '(allow mach-lookup) (allow signal (target self)) '
                   '(allow file-read* ' + reads + ') '
                   '(allow file-map-executable ' + reads + ') '
                   '(allow file-read-metadata ' + metadata + ') '
                   '(allow file-read* (literal "/")) '
                   '(allow file-write* (subpath ' + json.dumps(str(scope)) + ')) '
                   '(allow file-read* file-write* (literal "/dev/null")) '
                   '(allow file-read* (literal "/dev/random") (literal "/dev/urandom") (literal "/dev/zero"))')
        if scope == self.root:
            profile += ' (allow signal)'
        if network:
            profile += (
                ' (allow network*)'
                ' (allow system-socket'
                '   (require-all (socket-domain AF_SYSTEM) (socket-protocol 2))'
                '   (socket-domain AF_ROUTE))'
                ' (allow network-outbound (control-name "com.apple.netsrc")'
                '   (literal "/private/var/run/mDNSResponder")'
                '   (literal "/var/run/mDNSResponder"))'
                ' (allow mach-lookup (global-name "com.apple.dnssd.service")'
                '   (global-name "com.apple.SystemConfiguration.DNSConfiguration")'
                '   (global-name "com.apple.SystemConfiguration.configd")'
                '   (global-name "com.apple.system.notification_center")'
                '   (global-name "com.apple.networkd"))'
                ' (allow ipc-posix-shm-read-data'
                '   (ipc-posix-name "apple.shm.notification_center"))'
                ' (allow file-read* (literal "/etc") (literal "/etc/hosts")'
                '   (literal "/etc/resolv.conf") (literal "/private")'
                '   (literal "/private/etc") (literal "/private/etc/hosts")'
                '   (literal "/private/etc/resolv.conf") (literal "/private/var")'
                '   (literal "/private/var/run") (literal "/private/var/run/resolv.conf")'
                '   (literal "/var") (literal "/var/run"))'
            )
        return [str(sandbox), '-p', profile, *command]

    def verify_confinement(self, scope: Path, environment: dict[str, str],
                           forbidden: Path, network: bool) -> None:
        """Runs a trusted probe that must write inside and fail to read outside scope.

        The probe targets a known non-personal file, not user documents. A pass
        is a minimum check, not proof against all sandbox escapes.

        @params {Path} scope: Authorized directory.
        @params {dict[str, str]} environment: Sanitized process environment.
        @params {Path} forbidden: Known file outside scope that must be unreadable.
        @params {bool} network: Stage network policy to verify.
        @returns {None}: Raises SecurityError if the probe cannot establish confinement.
        """
        probe = ('import pathlib,sys,ssl; p=pathlib.Path(sys.argv[1]); '
                 'p.write_text("probe"); assert p.read_text()=="probe"; p.unlink(); '
                 'f=pathlib.Path(sys.argv[2]);\ntry:\n f.open("rb").close()\nexcept PermissionError:\n sys.exit(0)\nelse:\n sys.exit(91)')
        target = self.validate_project_path(scope / '.confinement_probe')
        command = self.confinement_command(scope, [str(Path(sys._base_executable).resolve()), '-I', '-c',
                                                   probe, str(target), str(forbidden)], network)
        try:
            result = subprocess.run(command, cwd=scope, env=environment, capture_output=True,
                                    text=True, timeout=20, check=False)
        except (OSError, subprocess.TimeoutExpired) as error:
            raise SecurityError('Filesystem confinement probe could not run.') from error
        if result.returncode != 0:
            details = result.stderr.strip() or result.stdout.strip() or 'No subprocess diagnostic output.'
            raise SecurityError(
                f'Filesystem confinement probe failed (exit {result.returncode}). '
                f'Automatic launch blocked.\nProbe diagnostic: {details[:2000]}')
