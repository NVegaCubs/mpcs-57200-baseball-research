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
import warnings

script = os.path.abspath(sys.argv[1])
sys.argv = [script] + sys.argv[2:]
sys.path.insert(0, os.path.dirname(script))

# Collect metadata at numeric warnings even when the program exits normally.
# No row values, arbitrary object reprs, or filesystem access are used.
original_warning = warnings.showwarning
warning_sites = set()

def report_warning(message, category, filename, lineno, file=None, line=None):
    original_warning(message, category, filename, lineno, file, line)
    if not issubclass(category, RuntimeWarning) or len(warning_sites) >= 5:
        return
    try:
        frame = sys._getframe(1)
        while frame is not None and os.path.abspath(frame.f_code.co_filename) != script:
            frame = frame.f_back
        if frame is None:
            return
        site = (frame.f_lineno, str(message)[:200])
        if site in warning_sites:
            return
        warning_sites.add(site)
        pandas = sys.modules.get('pandas')
        numpy = sys.modules.get('numpy')
        objects = []
        for name, value in frame.f_locals.items():
            item = {'variable': name[:100]}
            if pandas is not None and type(value) is pandas.DataFrame:
                item.update(shape=list(value.shape), columns=[c[:100] if type(c) is str else '<non-string label>' for c in value.columns[:60]])
            elif (pandas is not None and type(value) is pandas.Series) or (numpy is not None and type(value) is numpy.ndarray):
                item.update(shape=list(value.shape))
            elif type(value) in (list, tuple, dict):
                item.update(length=len(value))
            else:
                continue
            objects.append(item)
            if len(objects) >= 20:
                break
        record = {'line': frame.f_lineno, 'function': frame.f_code.co_name[:100], 'warning': site[1], 'objects': objects}
        while len(json.dumps(record, ensure_ascii=True)) > 3000 and objects:
            objects.pop()
        print('RUNTIME_SCHEMA: ' + json.dumps(record, ensure_ascii=True), file=sys.stderr)
    except Exception:
        pass

warnings.showwarning = report_warning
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
