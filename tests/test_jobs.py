import io
import subprocess
from threading import Event, Timer

import pytest
from fastapi import HTTPException
from PIL import Image

from intelligence import jobs, store


@pytest.fixture
def db(tmp_path):
    connection = store.connect(tmp_path)
    connection.executescript("""
        CREATE TABLE apps(id TEXT PRIMARY KEY, name TEXT UNIQUE, status TEXT);
        INSERT INTO apps VALUES ('a','alpha','active'), ('b','beta','active');
    """)
    jobs.initialize(connection)
    yield connection
    connection.close()


@pytest.fixture
def png():
    stream = io.BytesIO()
    Image.new('RGB', (4, 4), 'red').save(stream, 'PNG')
    return 'image/png', stream.getvalue()


@pytest.fixture
def mp3():
    audio = subprocess.check_output([
        'ffmpeg', '-v', 'error', '-f', 'lavfi', '-i', 'sine=frequency=440',
        '-t', '0.2', '-f', 'mp3', 'pipe:1',
    ])
    return 'audio/mpeg', audio


def submit(db, root, app='a', text='Monday', input_id=None, images=(), standalone=False):
    kind = 'decision' if standalone else 'decision_suite'
    question = 'answer' if standalone else 'start'
    request = {kind: 'attendance', 'version': 1}
    request.update({'input_id': input_id} if input_id else {'text': text})
    publication = {'name': 'attendance', 'version': 1, 'response_schema': {}, 'questions': {
        question: {'model': 'llm', 'instructions': ['workforce', 'first shift']},
    }}
    return jobs.submit(db, root, app, request, publication, None, list(images))


class Engine:
    def __init__(self):
        self.transcriptions = 0
        self.requests = []

    def transcribe(self, audio, *, timeout):
        self.transcriptions += 1
        self.recording = audio.read_bytes()
        return 'Starts at seven'

    def infer(self, questions, text, images, *, timeout):
        self.requests.append((questions, text, [image.read_bytes() for image in images]))
        return {key: '07:00' for key in questions}


def run(root, engine, count=1):
    events = []
    stop = Event()

    def audit(event, **fields):
        events.append((event, fields))
        if sum(name in ('job_completed', 'job_failed') for name, _ in events) == count:
            stop.set()

    timer = Timer(3, stop.set)
    timer.start()
    try:
        jobs.work(root, engine, stop, audit)
    finally:
        timer.cancel()
    assert sum(name in ('job_completed', 'job_failed') for name, _ in events) == count
    return events


def test_reuse(db, tmp_path, mp3, png):
    prepared = jobs.submit(db, tmp_path, 'a', {'text': 'Monday'}, None, mp3, [png])
    assert prepared['status'] == 'queued'
    input_id = prepared['input_id']
    suite = submit(db, tmp_path, input_id=input_id)
    engine = Engine()
    events = run(tmp_path, engine, 2)
    assert jobs.get_job(db, 'a', prepared['job_id'])['result'] == {'input_id': input_id}
    assert jobs.get_job(db, 'a', suite['job_id'])['result'] == {
        'decision_suite': 'attendance', 'version': 1, 'answers': {'start': '07:00'},
    }
    assert not list((tmp_path / 'inputs').rglob('*.mp3'))
    standalone = submit(db, tmp_path, input_id=input_id, standalone=True)
    run(tmp_path, engine)
    assert jobs.get_job(db, 'a', standalone['job_id'])['result'] == {
        'decision': 'attendance', 'version': 1, 'answer': '07:00',
    }
    assert engine.recording == mp3[1]
    assert engine.transcriptions == 1
    assert len(engine.requests) == 2
    for questions, text, images in engine.requests:
        assert list(questions.values())[0]['instructions'] == ['workforce', 'first shift']
        assert 'Monday' in text and 'Starts at seven' in text
        assert images == [png[1]]
    assert 'Monday' not in str(events) and '07:00' not in str(events)
    assert events[-1][1]['job_id'] == suite['job_id']
    assert events[-1][1]['app_id'] == 'a'


def test_protected_input(db, tmp_path, monkeypatch, png):
    monkeypatch.setenv('INTELLIGENCE_INPUT_TTL_SECONDS', '60')
    monkeypatch.setenv('INTELLIGENCE_RESULT_TTL_SECONDS', '120')
    now = 1000
    monkeypatch.setattr(jobs, 'time', lambda: now)
    first = submit(db, tmp_path, images=[png])
    engine = Engine()
    run(tmp_path, engine)
    now += 59
    second = submit(db, tmp_path, input_id=first['input_id'])
    now += 1
    with pytest.raises(HTTPException) as exc:
        submit(db, tmp_path, input_id=first['input_id'])
    assert exc.value.status_code == 404
    run(tmp_path, engine)
    assert engine.requests[-1][2] == [png[1]]
    assert jobs.get_job(db, 'a', second['job_id'])['status'] == 'completed'
    now += 1
    submit(db, tmp_path)
    run(tmp_path, engine)
    assert not list((tmp_path / 'inputs').rglob('*.png'))
    assert jobs.get_job(db, 'a', first['job_id'])['status'] == 'completed'
    now += 59
    submit(db, tmp_path)
    run(tmp_path, engine)
    with pytest.raises(HTTPException) as gone:
        jobs.get_job(db, 'a', first['job_id'])
    assert gone.value.status_code == 404
    assert jobs.get_job(db, 'a', second['job_id'])['status'] == 'completed'


def test_restart(db, tmp_path, mp3):
    class Interrupted(Engine):
        def infer(self, questions, text, images, *, timeout):
            raise SystemExit

    source = jobs.submit(db, tmp_path, 'a', {}, None, mp3, [])
    job = submit(db, tmp_path, input_id=source['input_id'])
    engine = Interrupted()
    with pytest.raises(SystemExit):
        run(tmp_path, engine, 2)
    assert jobs.get_job(db, 'a', job['job_id'])['status'] == 'inferring'
    resumed = Engine()
    run(tmp_path, resumed)
    assert resumed.transcriptions == 0
    assert 'Starts at seven' in resumed.requests[0][1]
    assert jobs.get_job(db, 'a', job['job_id'])['status'] == 'completed'


def test_application_fairness_and_pause(db, tmp_path):
    first = submit(db, tmp_path, text='first')
    second = submit(db, tmp_path, text='second')
    other = submit(db, tmp_path, app='b', text='other')
    events = run(tmp_path, Engine(), 3)
    assert [fields['job_id'] for name, fields in events if name == 'job_completed'] == [
        first['job_id'], other['job_id'], second['job_id'],
    ]
    paused = submit(db, tmp_path)
    db.execute("UPDATE apps SET status='disabled' WHERE id='a'")
    submit(db, tmp_path, app='b')
    run(tmp_path, Engine())
    assert jobs.get_job(db, 'a', paused['job_id'])['status'] == 'queued'
    db.execute("UPDATE apps SET status='active' WHERE id='a'")
    run(tmp_path, Engine())
    assert jobs.get_job(db, 'a', paused['job_id'])['status'] == 'completed'


def test_ownership_and_cancellation(db, tmp_path):
    pending = submit(db, tmp_path)
    for operation in (jobs.get_job, jobs.cancel):
        with pytest.raises(HTTPException) as exc:
            operation(db, 'b', pending['job_id'])
        assert exc.value.status_code == 404
    with pytest.raises(HTTPException) as exc:
        submit(db, tmp_path, app='b', input_id=pending['input_id'])
    assert exc.value.status_code == 404
    assert jobs.list_jobs(db, 'b') == []
    assert jobs.cancel(db, 'a', pending['job_id'])['status'] == 'cancelled'
    another = submit(db, tmp_path)
    submit(db, tmp_path, app='b')
    with db:
        db.execute('BEGIN IMMEDIATE')
        db.execute("UPDATE apps SET status='revoked' WHERE id='a'")
        assert jobs.cancel_pending(db, 'a') == [another['job_id']]
    assert jobs.stats(db)['queued'] == 1
    assert jobs.stats(db)['cancelled'] == 2
    assert {job['status'] for job in jobs.list_jobs(db, 'a')} == {'cancelled'}
    events = run(tmp_path, Engine())
    cancellations = [fields for event, fields in events if event == 'job_cancelled']
    assert [fields['job_id'] for fields in cancellations] == [pending['job_id'], another['job_id']]
    assert all(fields['app_id'] == 'a' and fields['app_name'] == 'alpha' for fields in cancellations)
    submit(db, tmp_path, app='b')
    assert [event for event, _ in run(tmp_path, Engine())] == ['job_completed']


def test_late_inference_cannot_overwrite_cancellation(db, tmp_path, monkeypatch):
    now = 0
    monkeypatch.setattr(jobs, 'monotonic', lambda: now)
    job = submit(db, tmp_path)
    submit(db, tmp_path, app='b')

    class CancelDuringInference(Engine):
        def infer(self, questions, text, images, *, timeout):
            nonlocal now
            if not self.requests:
                jobs.cancel(db, 'a', job['job_id'])
                now += 61
            return super().infer(questions, text, images, timeout=timeout)

    events = run(tmp_path, CancelDuringInference())
    assert [name for name, _ in events] == ['job_cancelled', 'job_completed']
    state = jobs.get_job(db, 'a', job['job_id'])
    assert state['status'] == 'cancelled' and 'result' not in state


def test_untrusted_media_and_mixed_evidence(db, tmp_path, png):
    saved = submit(db, tmp_path)
    for request, audio, images in [
        ({}, None, [png]),
        ({'input_id': saved['input_id'], 'text': 'also'}, None, []),
        ({'input_id': saved['input_id']}, None, [png]),
        ({}, ('audio/mpeg', b'ID3not an mp3'), []),
        ({'text': 'bad'}, None, [('image/jpeg', png[1])]),
        ({'text': 'bad'}, None, [('image/png', b'not png')]),
    ]:
        with pytest.raises(HTTPException) as exc:
            jobs.submit(db, tmp_path, 'a', request, None, audio, images)
        assert exc.value.status_code == 422
    with pytest.raises(HTTPException) as exc:
        submit(db, tmp_path, images=[png] * 5)
    assert exc.value.status_code == 413
    assert jobs.stats(db)['queued'] == 1
    assert not any(path.is_file() for path in (tmp_path / 'inputs').rglob('*'))


def test_backpressure_per_app_and_global(db, tmp_path):
    for app in 'abcd':
        if app not in 'ab':
            db.execute("INSERT INTO apps VALUES (?, ?, 'active')", (app, app))
        for _ in range(16):
            submit(db, tmp_path, app=app)
        with pytest.raises(HTTPException) as full:
            submit(db, tmp_path, app=app)
        assert full.value.status_code == 429 and int(full.value.headers['Retry-After']) > 0
    db.execute("INSERT INTO apps VALUES ('e','e','active')")
    with pytest.raises(HTTPException) as full:
        submit(db, tmp_path, app='e')
    assert full.value.status_code == 429
    assert jobs.stats(db)['queued'] == 64


def test_safe_failure_and_bounded_retries(db, tmp_path):
    class Failing(Engine):
        def infer(self, questions, text, images, *, timeout):
            if text == 'invalid':
                error = ValueError('untrusted response')
                error.question = 'start'
                raise error
            self.requests.append(text)
            raise TimeoutError('untrusted exception')

    invalid = submit(db, tmp_path, text='invalid')
    unavailable = submit(db, tmp_path, text='outage')
    engine = Failing()
    events = run(tmp_path, engine, 2)
    assert len(engine.requests) == 3
    failed = jobs.get_job(db, 'a', invalid['job_id'])
    assert failed['status'] == 'failed' and 'result' not in failed
    assert failed['error'] == {'code': 'invalid_output', 'question': 'start'}
    exhausted = jobs.get_job(db, 'a', unavailable['job_id'])
    assert exhausted['status'] == 'failed' and 'result' not in exhausted
    assert 'untrusted' not in str([events, failed, exhausted])


def test_queue_deadline(db, tmp_path, monkeypatch):
    now = 1000
    monkeypatch.setattr(jobs, 'time', lambda: now)
    job = submit(db, tmp_path)
    now += 3601
    engine = Engine()
    run(tmp_path, engine)
    assert jobs.get_job(db, 'a', job['job_id'])['error']['code'] == 'deadline_exceeded'
    assert engine.requests == []


def test_disabled_apps_release_expired_slots(db, tmp_path, monkeypatch):
    now = 1000
    monkeypatch.setattr(jobs, 'time', lambda: now)
    for app in 'abcd':
        db.execute("INSERT OR IGNORE INTO apps VALUES (?, ?, 'active')", (app, app))
        for _ in range(16):
            submit(db, tmp_path, app=app)
    db.execute("UPDATE apps SET status='disabled'")
    now += 3600
    engine = Engine()
    events = run(tmp_path, engine, 64)
    assert all(event == 'job_failed' and fields['code'] == 'deadline_exceeded'
               for event, fields in events)
    assert engine.requests == []
    db.execute("INSERT INTO apps VALUES ('e','e','active')")
    assert submit(db, tmp_path, app='e')['status'] == 'queued'


def test_engine_calls_share_remaining_lifetime(db, tmp_path, monkeypatch, mp3):
    now = 1000.0
    monkeypatch.setattr(jobs, 'time', lambda: now)
    budgets = []

    class TimedEngine(Engine):
        def transcribe(self, audio, *, timeout):
            nonlocal now
            budgets.append(timeout)
            now += 1.5
            return super().transcribe(audio, timeout=timeout)

        def infer(self, questions, text, images, *, timeout):
            nonlocal now
            budgets.append(timeout)
            now += 1
            return super().infer(questions, text, images, timeout=timeout)

    request = {'decision': 'start', 'version': 1}
    publication = {'name': 'start', 'version': 1, 'response_schema': {}, 'questions': {
        'answer': {'model': 'llm', 'instructions': ['app', 'child']},
    }}
    job = jobs.submit(db, tmp_path, 'a', request, publication, mp3, [])
    now += 3597.75
    run(tmp_path, TimedEngine())
    assert budgets == [2.25, 0.75]
    assert jobs.get_job(db, 'a', job['job_id'])['error']['code'] == 'deadline_exceeded'


@pytest.mark.parametrize('terminal', ['completed', 'failed'])
def test_terminal_audit_replays_until_written(db, tmp_path, monkeypatch, terminal):
    now = 1000.0
    monkeypatch.setattr(jobs, 'time', lambda: now)
    monkeypatch.setenv('INTELLIGENCE_RESULT_TTL_SECONDS', '1')
    job = submit(db, tmp_path)
    if terminal == 'failed':
        now += 3601
    attempts = []
    stop = Event()

    def unavailable(event, **fields):
        attempts.append((event, fields))
        if len(attempts) == 1:
            raise SystemExit
        stop.set()
        return False

    with pytest.raises(SystemExit):
        jobs.work(tmp_path, Engine(), stop, unavailable)
    assert jobs.get_job(db, 'a', job['job_id'])['status'] == terminal
    now += 2
    timer = Timer(3, stop.set)
    timer.start()
    try:
        jobs.work(tmp_path, Engine(), stop, unavailable)
    finally:
        timer.cancel()
    assert len(attempts) == 2 and attempts[0] == attempts[1]
    assert attempts[0][0] == f'job_{terminal}'
    assert attempts[0][1]['job_id'] == job['job_id']
    assert run(tmp_path, Engine()) == [attempts[0]]
    new_job = submit(db, tmp_path)
    assert run(tmp_path, Engine())[0][1]['job_id'] == new_job['job_id']


@pytest.mark.parametrize('key,deadline,expected', [
    ('start', False, {'code': 'engine_failed', 'question': 'start'}),
    ('start', True, {'code': 'deadline_exceeded', 'question': 'start'}),
    ('untrusted exception text', True, {'code': 'deadline_exceeded'}),
])
def test_backend_error_identifies_only_registered_question(db, tmp_path, monkeypatch, key, deadline, expected):
    now = 10
    monkeypatch.setattr(jobs, 'time', lambda: now)

    class BackendUnavailable(Engine):
        def infer(self, questions, text, images, *, timeout):
            nonlocal now
            if deadline:
                now += timeout
            exc = RuntimeError('private backend diagnostics')
            exc.question = key
            raise exc

    job = submit(db, tmp_path)
    events = run(tmp_path, BackendUnavailable())
    state = jobs.get_job(db, 'a', job['job_id'])
    assert state['status'] == 'failed' and state['error'] == expected
    assert 'private backend diagnostics' not in str([events, state])
    assert 'untrusted exception text' not in str([events, state])


def test_startup_removes_only_worker_transcription_directories(db, tmp_path):
    scratch = tmp_path / 'transcription'
    orphan = scratch / 'pcm-interrupted'
    orphan.mkdir(parents=True)
    (orphan / 'audio.wav').write_bytes(b'private')
    other = scratch / 'other'
    other.mkdir()
    (other / 'audio.wav').write_bytes(b'keep')
    (scratch / 'pcm-file').write_bytes(b'also keep')
    (scratch / 'pcm-link').symlink_to(other, target_is_directory=True)
    submit(db, tmp_path)
    run(tmp_path, Engine())
    assert not orphan.exists()
    assert (other / 'audio.wav').read_bytes() == b'keep'
    assert (scratch / 'pcm-file').read_bytes() == b'also keep'
    assert (scratch / 'pcm-link').is_symlink()
