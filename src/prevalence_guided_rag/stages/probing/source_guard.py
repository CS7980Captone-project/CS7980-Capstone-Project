"""One source-use lock for MLP execution; source changes invalidate acceptance."""
from contextlib import contextmanager
from pathlib import Path

from ...artifacts import artifact_lock, write_json
from ...config import PROJECT_ROOT


@contextmanager
def source_use(run, expected, implementation):
    lock = PROJECT_ROOT/'.aicr/source-use'
    with artifact_lock(lock):
        marker = PROJECT_ROOT/'.aicr/source-use.json'
        write_json(marker, {'run': str(Path(run).resolve()), 'status': 'running', 'source_sha256': expected})
        try:
            if implementation() != expected:
                raise ValueError('MLP source changed before execution')
            yield
            if implementation() != expected:
                raise ValueError('MLP source changed during execution; outputs not accepted')
        finally:
            marker.unlink(missing_ok=True)
