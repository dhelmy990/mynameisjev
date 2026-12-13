import json
from concurrent.futures import ThreadPoolExecutor

from fastapi.testclient import TestClient

from intelligence.api import create_app


def bearer(key):
    return {'Authorization': f'Bearer {key}'}


def test_invitation_race(tmp_path):
    admin = 'x' * 48
    with TestClient(create_app(tmp_path, admin_key=admin)) as client:
        token = client.post('/v1/admin/apps/one/invite', headers=bearer(admin)).json()['invitation']
        def register(_):
            return client.post('/v1/registrations', headers=bearer(token), json={'name':'one'})
        with ThreadPoolExecutor(max_workers=2) as pool:
            responses = list(pool.map(register, range(2)))
        assert sorted(r.status_code for r in responses) == [201, 409]
        key = next(r.json()['api_key'] for r in responses if r.status_code == 201)
        assert client.get('/v1/admin/apps', headers=bearer(key)).status_code == 401
        assert client.get('/v1/suites', headers=bearer(key)).status_code == 200
        new = client.post('/v1/admin/apps/one/rotate-key', headers=bearer(admin)).json()['api_key']
        assert client.get('/v1/suites', headers=bearer(key)).status_code == 401
        assert client.get('/v1/suites', headers=bearer(new)).status_code == 200
        for action, expected in [('disable',401), ('enable',200), ('revoke',401)]:
            assert client.post('/v1/admin/apps/one/'+action, headers=bearer(admin)).is_success
            assert client.get('/v1/suites', headers=bearer(new)).status_code == expected
        client.post('/v1/jobs/secret-path?token=secret-url', json={'secret-body': key})
    audit = (tmp_path/'logs/audit.jsonl').read_text()
    assert not any(secret in audit for secret in [token, key, new, admin, 'secret-path', 'secret-url', 'secret-body'])
    assert any(event.get('app_name') == 'one' and event['status'] == 200 for event in map(json.loads, audit.splitlines()))


def test_remote_admin_disabled(tmp_path):
    with TestClient(create_app(tmp_path)) as client:
        assert client.get('/v1/admin/apps').status_code == 404
        assert client.get('/v1/suites').status_code == 401
        assert client.post('/v1/registrations',json={'name':'x'},headers=bearer('invalid')).status_code == 401


def test_short_declared_length_cannot_bypass_actual_limit(tmp_path):
    from intelligence.api import MAX_JSON

    with TestClient(create_app(tmp_path)) as client:
        response = client.post('/v1/registrations', content=b' ' * (MAX_JSON + 1),
                               headers={**bearer('untrusted'), 'Content-Length':'1'})
        assert response.status_code == 413
        response = client.post('/v1/registrations', content=b' ' * (MAX_JSON + 1),
                               headers={**bearer('untrusted'), 'Content-Length':'1',
                                        'Content-Type':'multipart/form-data; boundary=unused'})
        assert response.status_code == 413


def test_interrupted_append_preserves_following_records(tmp_path, capsys):
    from intelligence import store

    store.initialize(tmp_path)
    (tmp_path / 'logs/audit.jsonl').write_bytes(b'{"event":"part')
    assert store.audit(tmp_path, 'job_completed', app_name='one')
    assert [row['event'] for row in store.log_entries(tmp_path)] == ['job_completed']
    assert 'line 1' in capsys.readouterr().err


def test_stalled_uploads_release_admission_slots(tmp_path, monkeypatch):
    import asyncio
    import httpx
    from intelligence import api

    async def stalled():
        yield b'{'
        await asyncio.Event().wait()

    async def exercise():
        admin = 'x' * 48
        transport = httpx.ASGITransport(app=create_app(tmp_path, admin_key=admin))
        async with httpx.AsyncClient(transport=transport, base_url='http://localhost') as client:
            account = await client.post('/v1/admin/apps/one/create', headers=bearer(admin))
            client.headers.update(bearer(account.json()['api_key']))
            monkeypatch.setattr(api, 'UPLOAD_TIMEOUT_SECONDS', 0.05)
            for _ in range(2):
                response = await client.post('/v1/inputs', headers={'Content-Length': '2'}, content=stalled())
                assert response.status_code == 408
            assert (await client.post('/v1/inputs', json={'text': 'hello'})).status_code == 202

    asyncio.run(asyncio.wait_for(exercise(), timeout=5))
