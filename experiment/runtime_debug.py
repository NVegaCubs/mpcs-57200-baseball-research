from typing import Any


def apply_edits(source: str, edits: list[Any]) -> str:
    """Apply exact, unique text replacements atomically; never guess a match."""
    if len(edits) > 40:
        raise ValueError('Too many edits; consolidate adjacent changes.')
    for index, edit in enumerate(edits, 1):
        if not edit.before or source.count(edit.before) != 1:
            raise ValueError(f'Edit {index} before fragment must occur exactly once in the current source.')
        source = source.replace(edit.before, edit.after, 1)
    return source


# Fixed diagnostic launcher; runs only in the existing offline experiment sandbox.
RUN_SOURCE = r'''
import json
import os
import runpy
import sys
import traceback

script = os.path.abspath(sys.argv[1])
sys.argv = [script] + sys.argv[2:]
sys.path.insert(0, os.path.dirname(script))
try:
    runpy.run_path(script, run_name='__main__')
except Exception as error:
    traceback.print_exception(type(error), error, error.__traceback__)
    try:
        pandas = sys.modules.get('pandas')
        frames = []
        tb = error.__traceback__
        while tb is not None:
            frame = tb.tb_frame
            if os.path.abspath(frame.f_code.co_filename) == script:
                tables = []
                for name, value in list(frame.f_locals.items()):
                    if pandas is not None and type(value) is pandas.DataFrame:
                        columns = [c[:200] if type(c) is str else '<non-string label>' for c in value.columns[:120]]
                        tables.append({'variable': name[:100], 'shape': list(value.shape), 'columns': columns, 'truncated': len(value.columns) > 120})
                        if len(tables) >= 6:
                            break
                frames.append({'line': tb.tb_lineno, 'function': frame.f_code.co_name[:100], 'tables': tables})
            tb = tb.tb_next
        remaining = 6500
        for frame in reversed(frames[-3:]):
            for table in frame['tables']:
                record = dict(line=frame['line'], function=frame['function'], **table)
                # Individual bounded lines survive the existing stream limits.
                while len(json.dumps(record, ensure_ascii=True)) > 3000 and record['columns']:
                    record['columns'].pop()
                    record['truncated'] = True
                line = 'RUNTIME_SCHEMA: ' + json.dumps(record, ensure_ascii=True)
                if len(line) <= remaining:
                    print(line, file=sys.stderr)
                    remaining -= len(line) + 1
    except Exception:
        pass  # Diagnostics must not hide the original exception.
    sys.exit(1)
'''
