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
