"""Application-scoped durable jobs. The service holds the single-worker lock."""

import io
import json
import os
import re
import shutil
import subprocess
from contextlib import closing
from datetime import datetime, timezone
from pathlib import Path
from threading import Lock
from time import monotonic, time
from uuid import uuid4

from fastapi import HTTPException
from PIL import Image

from .store import connect


_MEDIA_BYTES = 10 * 1024 * 1024
_AUDIO_SECONDS = 600
_DEADLINE = 3600
_ATTEMPTS = 3
_IMAGE_TYPES = {'image/jpeg': 'JPEG', 'image/png': 'PNG', 'image/webp': 'WEBP'}
_decode_lock = Lock()


def initialize(db):
    # Results retain their input ID even after the independently timed media cleanup.
    db.executescript('''
        CREATE TABLE IF NOT EXISTS inputs (
            id TEXT PRIMARY KEY, app_id TEXT NOT NULL REFERENCES apps(id),
            text TEXT NOT NULL, audio INTEGER NOT NULL, images TEXT NOT NULL,
            transcript TEXT, expires_at REAL
        );
        CREATE TABLE IF NOT EXISTS jobs (
            id TEXT PRIMARY KEY, app_id TEXT NOT NULL REFERENCES apps(id),
            input_id TEXT NOT NULL, kind TEXT, name TEXT, version INTEGER, questions TEXT,
            status TEXT NOT NULL, created_at REAL NOT NULL, attempts INTEGER NOT NULL DEFAULT 0,
            finished_at REAL, result TEXT, error TEXT
        );
        CREATE TABLE IF NOT EXISTS job_audit_outbox (
            job_id TEXT PRIMARY KEY, event TEXT NOT NULL, fields TEXT NOT NULL
        );
        CREATE INDEX IF NOT EXISTS pending_jobs ON jobs(app_id, input_id) WHERE finished_at IS NULL;
        CREATE INDEX IF NOT EXISTS job_expiry ON jobs(finished_at);
        CREATE INDEX IF NOT EXISTS input_expiry ON inputs(expires_at);
    ''')


def _validate_audio(mime, data):
    if mime not in ('audio/mpeg', 'audio/mp3'):
        raise HTTPException(422, 'Expected MP3')
    # Force a single demuxer and pipe-only input. Decode at most one second over
    # the limit; container duration and bitrate metadata are not trusted.
    try:
        pcm = subprocess.run([
            'ffmpeg', '-nostdin', '-v', 'error', '-xerror', '-protocol_whitelist', 'pipe',
            '-f', 'mp3', '-i', 'pipe:0', '-map', '0:a:0', '-ac', '1', '-ar', '16000',
            '-t', str(_AUDIO_SECONDS + 1), '-f', 's16le', 'pipe:1',
        ], input=data, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
            check=True, timeout=20).stdout
    except (subprocess.CalledProcessError, subprocess.TimeoutExpired):
        raise HTTPException(422, 'Invalid MP3') from None
    if not pcm:
        raise HTTPException(422, 'Empty MP3')
    if len(pcm) > 32000 * _AUDIO_SECONDS:
        raise HTTPException(413, 'Recording too long')


def _validate_image(mime, data):
    if mime not in _IMAGE_TYPES:
        raise HTTPException(422, 'Expected PNG, JPEG or WebP')
    try:
        with Image.open(io.BytesIO(data), formats=[_IMAGE_TYPES[mime]]) as image:
            if image.width * image.height > 12_000_000:
                raise HTTPException(413, 'Too many pixels')
            if getattr(image, 'n_frames', 1) != 1:
                raise HTTPException(422, 'Expected a still image')
            image.load()
    except Image.DecompressionBombError:
        raise HTTPException(413, 'Too many pixels') from None
    except (OSError, ValueError, SyntaxError):
        raise HTTPException(422, 'Invalid image') from None


def _media(audio, images):
    if len(images) > 4 or any(len(data) > _MEDIA_BYTES for _, data in images) or (
        audio and len(audio[1]) > _MEDIA_BYTES
    ):
        raise HTTPException(413, 'Media limit exceeded')
    files = {}
    # Limit peak decoded memory even when several clients are uploading at once.
    with _decode_lock:
        if audio:
            _validate_audio(*audio)
            files['audio.mp3'] = audio[1]
        for index, (mime, data) in enumerate(images):
            _validate_image(mime, data)
            files[f'{index}.{_IMAGE_TYPES[mime].lower()}'] = data
    return files


def _persist(folder, files):
    for name, data in files.items():
        fd = os.open(folder / name, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
        with os.fdopen(fd, 'wb') as file:
            file.write(data)
            file.flush()
            os.fsync(file.fileno())
    for directory in (folder, folder.parent):
        fd = os.open(directory, os.O_DIRECTORY)
        try:
            os.fsync(fd)
        finally:
            os.close(fd)


def submit(db, root: Path, app_id, request, publication, audio, images) -> dict:
    text = request.get('text', '')
    if 'input_id' in request:
        if 'text' in request or audio or images or publication is None:
            raise HTTPException(422, 'Cannot combine an input ID with new evidence')
        input_id = request['input_id']
        files = {}
    else:
        if not isinstance(text, str) or (not text.strip() and not audio):
            raise HTTPException(422, 'Provide text or an MP3')
        input_id = 'inp_' + uuid4().hex
        files = _media(audio, images) if audio or images else {}

    job_id = 'job_' + uuid4().hex
    kind = name = version = questions = None
    if publication is not None:
        kind = 'decision_suite' if 'decision_suite' in request else 'decision'
        name, version = publication['name'], publication['version']
        questions = json.dumps(publication['questions'])
    created_folder = None
    try:
        with db:
            db.execute('BEGIN IMMEDIATE')
            now = time()
            if not db.execute("SELECT 1 FROM apps WHERE id=? AND status='active'", (app_id,)).fetchone():
                raise HTTPException(404, 'Unknown application')
            total, owned = db.execute('''
                SELECT count(*), count(*) FILTER (WHERE app_id=?) FROM jobs WHERE finished_at IS NULL
            ''', (app_id,)).fetchone()
            if total >= 64 or owned >= 16:
                raise HTTPException(429, 'Queue full', headers={'Retry-After': '5'})
            if 'input_id' in request:
                if not db.execute('''
                    SELECT 1 FROM inputs WHERE id=? AND app_id=? AND (expires_at IS NULL OR expires_at>?)
                ''', (input_id, app_id, now)).fetchone():
                    raise HTTPException(404, 'Unknown input')
            else:
                if files:
                    folder = root / 'inputs' / input_id
                    folder.parent.mkdir(mode=0o700, exist_ok=True)
                    folder.mkdir(mode=0o700)
                    created_folder = folder
                    _persist(folder, files)
                names = [name for name in files if name != 'audio.mp3']
                db.execute('INSERT INTO inputs(id,app_id,text,audio,images) VALUES (?,?,?,?,?)',
                           (input_id, app_id, text, audio is not None, json.dumps(names)))
            db.execute('''
                INSERT INTO jobs(id,app_id,input_id,kind,name,version,questions,status,created_at)
                VALUES (?,?,?,?,?,?,?,'queued',?)
            ''', (job_id, app_id, input_id, kind, name, version, questions, now))
    except BaseException:
        if created_folder is not None:
            shutil.rmtree(created_folder, ignore_errors=True)
        raise
    return {'job_id': job_id, 'input_id': input_id, 'status': 'queued'}


def get_job(db, app_id, job_id) -> dict:
    job = db.execute('''
        SELECT id AS job_id,input_id,status,result,error FROM jobs WHERE app_id=? AND id=?
    ''', (app_id, job_id)).fetchone()
    if not job:
        raise HTTPException(404, 'Unknown job')
    return {key: json.loads(value) if key in ('result', 'error') else value
            for key, value in dict(job).items() if value is not None}


def list_jobs(db, app_id):
    return [dict(row) for row in db.execute('''
        SELECT id AS job_id,input_id,status FROM jobs WHERE app_id=? ORDER BY rowid DESC
    ''', (app_id,))]


def stats(db) -> dict:
    return dict(db.execute('SELECT status,count(*) FROM jobs GROUP BY status'))


def _finish(db, job, status, fields, result=None, error=None):
    # Called under the writer lock. A late model response cannot undo cancellation.
    now = time()
    changed = db.execute('''
        UPDATE jobs SET status=?,finished_at=?,result=?,error=?,questions=NULL
        WHERE id=? AND app_id=? AND finished_at IS NULL
    ''', (status, now, result, error, job['id'], job['app_id'])).rowcount
    if changed:
        expiry = now + int(os.getenv('INTELLIGENCE_INPUT_TTL_SECONDS', '86400'))
        db.execute('''
            UPDATE inputs SET expires_at=? WHERE id=? AND app_id=? AND expires_at IS NULL
        ''', (expiry, job['input_id'], job['app_id']))
        fields['finished_at'] = datetime.fromtimestamp(now, timezone.utc).isoformat()
        db.execute('INSERT INTO job_audit_outbox(job_id,event,fields) VALUES (?,?,?)',
                   (job['id'], f'job_{status}', json.dumps(fields)))
    return changed


def _cancel(db, app_id, job_id=None):
    pending = db.execute('''
        SELECT j.id,j.app_id,j.input_id,a.name AS app_name FROM jobs j JOIN apps a ON a.id=j.app_id
        WHERE j.app_id=? AND j.finished_at IS NULL AND (? IS NULL OR j.id=?)
    ''', (app_id, job_id, job_id)).fetchall()
    cancelled = []
    for job in pending:
        fields = dict(app_id=app_id, app_name=job['app_name'], job_id=job['id'])
        if _finish(db, job, 'cancelled', fields):
            cancelled.append(job['id'])
    return cancelled


def cancel(db, app_id, job_id):
    with db:
        db.execute('BEGIN IMMEDIATE')
        job = get_job(db, app_id, job_id)
        if not _cancel(db, app_id, job_id):
            raise HTTPException(409, 'Job already finished')
        job['status'] = 'cancelled'
        return job


def cancel_pending(db, app_id):
    """Cancel uncompleted jobs inside the caller's revocation transaction."""
    return _cancel(db, app_id)


def _cleanup(db, root, startup=False):
    with db:
        db.execute('BEGIN IMMEDIATE')
        now = time()
        if startup:
            db.execute("UPDATE jobs SET status='queued' WHERE status IN ('transcribing','inferring')")
        db.execute('DELETE FROM jobs WHERE finished_at<=?',
                   (now - int(os.getenv('INTELLIGENCE_RESULT_TTL_SECONDS', '86400')),))
        expired = db.execute('''
            DELETE FROM inputs WHERE expires_at<=? AND NOT EXISTS (
                SELECT 1 FROM jobs WHERE app_id=inputs.app_id AND input_id=inputs.id AND finished_at IS NULL
            ) RETURNING id
        ''', (now,)).fetchall()
        for row in expired:
            folder = root / 'inputs' / row['id']
            if folder.exists():
                shutil.rmtree(folder)
        # Reconcile crashes between filesystem writes and SQLite commits.
        if startup:
            scratch = root / 'transcription'
            if not scratch.is_symlink():
                for folder in scratch.glob('pcm-*'):
                    if not folder.is_symlink() and folder.is_dir():
                        shutil.rmtree(folder)
            for folder in (root / 'inputs').glob('inp_*'):
                if not re.fullmatch(r'inp_[0-9a-f]{32}', folder.name):
                    continue
                row = db.execute('SELECT transcript FROM inputs WHERE id=?', (folder.name,)).fetchone()
                if not row:
                    shutil.rmtree(folder)
                elif row['transcript'] is not None:
                    (folder / 'audio.mp3').unlink(missing_ok=True)


def _claim(db, last_app):
    # Drain expired jobs even for disabled apps, then rotate active apps FIFO.
    with db:
        db.execute('BEGIN IMMEDIATE')
        job = db.execute('''
            SELECT j.*,a.name AS app_name,i.text,i.audio,i.images,i.transcript,
                   j.created_at<=:cutoff AS expired
            FROM jobs j JOIN apps a ON j.app_id=a.id
            JOIN inputs i ON i.id=j.input_id AND i.app_id=j.app_id
            WHERE j.finished_at IS NULL AND j.status='queued'
              AND (a.status='active' OR j.created_at<=:cutoff)
            ORDER BY expired DESC, j.app_id<=:last_app, j.app_id, j.rowid LIMIT 1
        ''', {'cutoff': time() - _DEADLINE, 'last_app': last_app}).fetchone()
        if job and not job['expired']:
            state = 'transcribing' if job['audio'] and job['transcript'] is None else 'inferring'
            db.execute('UPDATE jobs SET status=?,attempts=attempts+1 WHERE id=?', (state, job['id']))
        return job


def _remaining(deadline):
    seconds = deadline - time()
    if seconds <= 0:
        raise TimeoutError
    return seconds


def _deliver(db, audit, event, fields):
    # At least once: a crash after append but before deletion may replay the event.
    if audit(event, **fields) is False:
        return False
    db.execute('DELETE FROM job_audit_outbox WHERE job_id=?', (fields['job_id'],))
    return True


def _replay(db, audit):
    while rows := db.execute('SELECT event,fields FROM job_audit_outbox ORDER BY rowid LIMIT 64').fetchall():
        for event, fields in rows:
            if not _deliver(db, audit, event, json.loads(fields)):
                return


def _execute(db, root, engine, job, audit):
    folder = root / 'inputs' / job['input_id']
    transcript = job['transcript']
    questions = json.loads(job['questions']) if job['questions'] else {}
    deadline = job['created_at'] + _DEADLINE
    fields = dict(app_id=job['app_id'], app_name=job['app_name'], job_id=job['id'],
                  queue_wait_ms=round((time() - job['created_at']) * 1000))
    if questions:
        fields[job['kind']] = job['name']
        fields['version'] = job['version']
        fields['model'] = ','.join(sorted({q['model'] for q in questions.values()}))
    error = result = None
    status = 'failed'
    question = None
    if job['expired'] or time() >= deadline:
        error = {'code': 'deadline_exceeded'}
    elif job['attempts'] >= _ATTEMPTS:
        error = {'code': 'attempts_exhausted'}
    else:
        try:
            if job['audio'] and transcript is None:
                audio = folder / 'audio.mp3'
                transcript = engine.transcribe(audio, timeout=_remaining(deadline))
                with db:
                    db.execute('BEGIN IMMEDIATE')
                    db.execute('UPDATE inputs SET transcript=? WHERE id=? AND app_id=?',
                               (transcript, job['input_id'], job['app_id']))
                    active = db.execute("UPDATE jobs SET status='inferring' WHERE id=? AND finished_at IS NULL",
                                        (job['id'],)).rowcount
                audio.unlink(missing_ok=True)
                if not active:
                    return
            if not questions:
                payload = {'input_id': job['input_id']}
            else:
                text = '\n\n'.join(part for part in (job['text'], transcript) if part)
                images = [folder / name for name in json.loads(job['images'])]
                start = monotonic()
                try:
                    field_v1 = (job['app_name'], job['kind'], job['name'], job['version']) == (
                        'captain_kostas', 'decision', 'field-classification', 1)
                    options = {'guide_first': True} if field_v1 else {}
                    answers = engine.infer(questions, text, images, timeout=_remaining(deadline), **options)
                finally:
                    fields['inference_ms'] = round((monotonic() - start) * 1000)
                if not isinstance(answers, dict) or answers.keys() != questions.keys():
                    raise ValueError
                payload = {job['kind']: job['name'], 'version': job['version']}
                if job['kind'] == 'decision':
                    payload['answer'] = answers['answer']
                else:
                    payload['answers'] = answers
            result = json.dumps(payload, allow_nan=False)
            status = 'completed'
        except Exception as exc:
            question = getattr(exc, 'question', None)
            if isinstance(exc, ValueError):
                error = {'code': 'invalid_output' if 'inference_ms' in fields else 'transcription_failed'}
            elif job['attempts'] + 1 < _ATTEMPTS:
                status = 'queued'
            else:
                error = {'code': 'engine_failed'}

    with db:
        db.execute('BEGIN IMMEDIATE')
        if time() >= deadline:
            status, result, error = 'failed', None, {'code': 'deadline_exceeded'}
        if status == 'queued':
            changed = db.execute("UPDATE jobs SET status='queued' WHERE id=? AND finished_at IS NULL",
                                 (job['id'],)).rowcount
        else:
            if error:
                fields['code'] = error['code']
                if isinstance(question, str) and question in questions:
                    error['question'] = question
            changed = _finish(db, job, status, fields, result, json.dumps(error) if error else None)
    if changed:
        if status == 'queued':
            audit('job_retried', **fields)
        else:
            _deliver(db, audit, f'job_{status}', fields)


def work(root: Path, engine, stop, audit):
    with closing(connect(root)) as db:
        _cleanup(db, root, startup=True)
        _replay(db, audit)
        last_app = ''
        next_cleanup = monotonic() + 60
        next_replay = monotonic() + 1
        while not stop.is_set():
            if monotonic() >= next_cleanup:
                _cleanup(db, root)
                next_cleanup = monotonic() + 60
            if monotonic() >= next_replay:
                _replay(db, audit)
                next_replay = monotonic() + 1
            job = _claim(db, last_app)
            if job is None:
                stop.wait(0.25)
                continue
            last_app = job['app_id']
            _execute(db, root, engine, job, audit)
