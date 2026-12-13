import fcntl
import hashlib
import json
import os
import re
import secrets
import sqlite3
import sys
import time
from contextlib import closing
from datetime import datetime, timezone
from pathlib import Path

from fastapi import HTTPException


def data_dir() -> Path:
    base = Path(os.getenv('XDG_DATA_HOME', Path.home() / '.local/share'))
    return Path(os.getenv('INTELLIGENCE_DATA_DIR', base / 'intelligence')).expanduser()


def connect(root: Path) -> sqlite3.Connection:
    db = sqlite3.connect(root / 'intelligence.sqlite3', timeout=10, isolation_level=None)
    db.row_factory = sqlite3.Row
    db.execute('PRAGMA foreign_keys=ON')
    return db


def initialize(root: Path):
    for directory in (root, root / 'inputs', root / 'logs'):
        directory.mkdir(mode=0o700, parents=True, exist_ok=True)
    if root.stat().st_mode & 0o077:
        raise PermissionError('Set service data directory permissions to 0700')
    (root / 'intelligence.sqlite3').touch(mode=0o600, exist_ok=True)
    with closing(connect(root)) as db:
        db.execute('PRAGMA journal_mode=WAL')
        db.executescript('''
        CREATE TABLE IF NOT EXISTS apps (
            id TEXT PRIMARY KEY, name TEXT NOT NULL UNIQUE,
            status TEXT NOT NULL, key_hash BLOB UNIQUE
        );
        CREATE TABLE IF NOT EXISTS invitations (
            name TEXT PRIMARY KEY, digest BLOB NOT NULL UNIQUE,
            expires INTEGER NOT NULL, redeemed INTEGER NOT NULL DEFAULT 0
        );
        ''')


def utc_now():
    return datetime.now(timezone.utc).isoformat(timespec='milliseconds')


def audit(root, event, **fields):
    line = json.dumps(dict(timestamp=utc_now(), event=event, **fields), separators=(',', ':'))
    try:
        fd = os.open(root / 'logs/audit.jsonl', os.O_RDWR | os.O_APPEND | os.O_CREAT, 0o600)
        with os.fdopen(fd, 'a+b', buffering=0) as stream:
            fcntl.flock(fd, fcntl.LOCK_EX)
            size = os.fstat(fd).st_size
            # Preserve a partial line left by a crash, separating it from this record.
            prefix = b'\n' if size and os.pread(fd, 1, size - 1) != b'\n' else b''
            encoded = prefix + (line + '\n').encode()
            if stream.write(encoded) != len(encoded):
                raise OSError('short audit write')
        return True
    except OSError as exc:
        print(f'Audit write failed: {exc.strerror or exc}', file=sys.stderr)
        return False


def log_entries(root, app=None, since=None):
    path = root / 'logs/audit.jsonl'
    if not path.exists():
        return
    with path.open('rb') as file:
        for number, line in enumerate(file, 1):
            if not line.endswith(b'\n'):
                break
            try:
                row = json.loads(line)
                timestamp = datetime.fromisoformat(row['timestamp']).timestamp()
            except (ValueError, TypeError, KeyError):
                print(f'Malformed audit entry at line {number}', file=sys.stderr)
                continue
            if app and row.get('app_name') != app:
                continue
            if since and timestamp < since:
                continue
            yield row


def digest(token):
    return hashlib.sha256(token.encode()).digest()


def authenticate(db, token):
    row = db.execute("SELECT id,name FROM apps WHERE key_hash=? AND status='active'", (digest(token),)).fetchone()
    if not row:
        raise HTTPException(401, 'Invalid application key')
    return dict(row)


def check_name(name):
    if not isinstance(name, str) or not re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_.-]{0,63}', name):
        raise HTTPException(422, 'Invalid application name')


def provision(db, name, invitation=None):
    check_name(name)
    with db:
        db.execute('BEGIN IMMEDIATE')
        if invitation is not None:
            row = db.execute('SELECT * FROM invitations WHERE name=? AND digest=?',
                             (name, digest(invitation))).fetchone()
            if not row or row['expires'] <= time.time():
                raise HTTPException(401, 'Invalid or expired invitation')
            if row['redeemed']:
                raise HTTPException(409, 'Invitation already used')
        app_id, key = 'app_' + secrets.token_hex(12), secrets.token_urlsafe(32)
        try:
            db.execute("INSERT INTO apps VALUES (?,?,'active',?)", (app_id, name, digest(key)))
        except sqlite3.IntegrityError:
            raise HTTPException(409, 'Application already registered') from None
        db.execute('UPDATE invitations SET redeemed=1 WHERE name=?', (name,))
    return {'id':app_id, 'name':name, 'status':'active', 'api_key':key}


def administer(root, db, action, name=None):
    if action == 'list':
        return [dict(row) for row in db.execute('SELECT id,name,status FROM apps ORDER BY name')]
    check_name(name)
    if action == 'create':
        return provision(db, name)
    cancelled = []
    with db:
        db.execute('BEGIN IMMEDIATE')
        row = db.execute('SELECT id,name,status FROM apps WHERE name=?', (name,)).fetchone()
        if action == 'invite':
            if row:
                raise HTTPException(409, 'Application already registered')
            token, expires = secrets.token_urlsafe(32), int(time.time()) + 900
            db.execute('INSERT OR REPLACE INTO invitations VALUES (?,?,?,0)', (name, digest(token), expires))
            return {'name':name, 'invitation':token, 'expires':expires}
        if not row:
            raise HTTPException(404, 'Unknown application')
        app = dict(row)
        if action == 'show':
            return app
        if app['status'] == 'revoked':
            raise HTTPException(409, 'Revocation is permanent')
        if action == 'rotate-key':
            app['api_key'] = secrets.token_urlsafe(32)
            db.execute('UPDATE apps SET key_hash=? WHERE name=?', (digest(app['api_key']), name))
        elif action in ('enable', 'disable', 'revoke'):
            app['status'] = {'enable':'active','disable':'disabled','revoke':'revoked'}[action]
            db.execute('UPDATE apps SET status=? WHERE name=?', (app['status'], name))
            if action == 'revoke':
                from .jobs import cancel_pending
                db.execute('UPDATE apps SET key_hash=NULL WHERE name=?', (name,))
                cancelled = cancel_pending(db, app['id'])
        else:
            raise HTTPException(404, 'Unknown operation')
    for job_id in cancelled:
        audit(root, 'job_cancelled', job_id=job_id, app_id=app['id'], app_name=name)
    return app
