"""训练频繁写入时应对Windows短暂文件占用；持久错误仍明确失败。"""
import csv
import io
import json
import time
from pathlib import Path


def retry_file_operation(operation):
    for attempt in range(8):
        try:
            return operation()
        except PermissionError:
            if attempt == 7:
                raise
            time.sleep(min(.05 * 2 ** attempt, .5))


def replace_file(source, target):
    retry_file_operation(lambda: Path(source).replace(target))


def atomic_bytes(path, payload):
    path = Path(path)
    temporary = path.with_name(path.name + '.partial')
    retry_file_operation(lambda: temporary.write_bytes(payload))
    replace_file(temporary, path)


def save_json_atomic(path, value):
    atomic_bytes(path, json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False).encode('utf-8'))


def write_csv(path, rows, fields):
    buffer = io.StringIO(newline='')
    writer = csv.DictWriter(buffer, fieldnames=fields, extrasaction='ignore')
    writer.writeheader(); writer.writerows(rows)
    atomic_bytes(path, buffer.getvalue().encode('utf-8-sig'))
