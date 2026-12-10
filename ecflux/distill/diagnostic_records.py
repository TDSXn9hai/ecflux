"""Content identities and recoverable committed JSONL records."""
import hashlib
import json
import os
import uuid
from pathlib import Path

def content_identity(paths):
    identities = {}
    for path in paths:
        path = Path(path)
        h = hashlib.sha256()
        with path.open("rb") as stream:
            for block in iter(lambda: stream.read(8 << 20), b""):
                h.update(block)
        identities[str(path.resolve())] = h.hexdigest()
    return identities

def load_committed_records(path, repair_tail=False):
    path = Path(path)
    if not path.exists():
        return []
    payload = path.read_bytes()
    lines = payload.splitlines(keepends=True)
    rows, offset = [], 0
    for index, line in enumerate(lines):
        try:
            if not line.endswith(b"\n"):
                raise ValueError("uncommitted trailing record")
            row = json.loads(line)
            if not isinstance(row, dict):
                raise ValueError("record must be object")
        except (ValueError, UnicodeError) as exc:
            if index != len(lines) - 1 or line.endswith(b"\n") or not repair_tail:
                raise ValueError("corrupt diagnostic record") from exc
            backup = path.with_suffix(path.suffix + ".tail_backup")
            if backup.exists():
                backup = path.with_suffix(path.suffix + ".tail_backup." + uuid.uuid4().hex)
            with backup.open("xb") as stream:
                stream.write(payload[offset:])
                stream.flush()
                os.fsync(stream.fileno())
            temporary = path.with_suffix(path.suffix + ".recovered." + uuid.uuid4().hex)
            with temporary.open("xb") as stream:
                stream.write(payload[:offset])
                stream.flush()
                os.fsync(stream.fileno())
            temporary.replace(path)
            break
        rows.append(row)
        offset += len(line)
    return rows
