from pathlib import Path
import subprocess
import sys
import socket
from threading import Thread
from experiment.broker import ExecutionBroker

from utils.security import Security
from utils.exceptions import SecurityError


class Launcher:
    """Starts the local Streamlit application under a verified confinement policy."""

    @staticmethod
    def run() -> int:
        """Checks the system sandbox and launches Streamlit with project-local caches.

        The launcher refuses to run when the required confinement probe fails.
        Open the displayed localhost URL manually; no browser files are opened.

        @returns {int}: Streamlit exit status, or a nonzero security failure.
        """
        security = Security(Path(__file__).resolve().parent)
        runtime = security.validate_project_path(Path('.runtime'))
        runtime.mkdir(exist_ok=True)
        try:
            environment = security.runtime_environment(runtime, include_credentials=True)
            security.verify_confinement(security.root, environment, Path('/private/etc/passwd'), True)
            # Verify the two experiment policies independently, before any API requests.
            probe_scope = security.validate_project_path(runtime / 'execution_preflight')
            probe_scope.mkdir(exist_ok=True)
            probe_env = security.runtime_environment(probe_scope)
            for network in (True, False):
                security.verify_confinement(probe_scope, probe_env, security.root / 'run.py', network)
            environment['BASEBALL_CONFINED_LAUNCH'] = '1'
            command = security.confinement_command(security.root, [sys.executable, '-m',
                'streamlit', 'run', 'streamlit_app.py', '--server.address', '127.0.0.1',
                '--server.headless', 'true', '--server.fileWatcherType', 'none'], True)
            server, client = socket.socketpair()
            broker = ExecutionBroker(security, server)
            environment['BASEBALL_EXECUTION_FD'] = str(client.fileno())
            worker = Thread(target=broker.serve, daemon=True)
            worker.start()
            process = None
            try:
                process = subprocess.Popen(command, cwd=security.root, env=environment,
                                           pass_fds=(client.fileno(),))
                client.close()
                return process.wait()
            except KeyboardInterrupt:
                if process and process.poll() is None:
                    process.terminate()
                    process.wait()
                return 130
            finally:
                client.close()
                broker.cancel.set()
                try:
                    server.shutdown(socket.SHUT_RDWR)
                except OSError:
                    pass
                worker.join()
        except SecurityError as error:
            print(f'Privacy guard: {error}', file=sys.stderr)
            return 1


if __name__ == '__main__':
    sys.exit(Launcher.run())
