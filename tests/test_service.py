import json

from fastapi.testclient import TestClient

from intelligence.api import create_app


def test_suite_reuse_and_isolation(tmp_path):
    admin = 'a' * 48
    with TestClient(create_app(tmp_path,admin_key=admin)) as client:
        def register(name):
            key = client.post('/v1/admin/apps/'+name+'/create', headers={'Authorization':'Bearer '+admin}).json()['api_key']
            return {'Authorization':'Bearer '+key}
        headers, foreign = register('one'), register('two')
        client.headers.update(headers)
        for url in ('context','suite-contexts/week','child-contexts/start','child-contexts/end','child-contexts/overtime'):
            assert client.put('/v1/'+url,json={'instructions':url}).is_success
        suite = {'suite_context':'week','questions':{
            'first_start':{'child_context':'start','model':'llm','schema':{'type':'string'}},
            'last_end':{'child_context':'end','model':'llm'},
            'overtime':{'child_context':'overtime','model':'jev','choices':{'y':'yes','n':'no'}}}}
        path = '/v1/suites/shifts/versions'
        assert client.post(path,json=suite).json()['version']==1
        assert client.get(path+'/1',headers=foreign).status_code==404
        assert client.post(path,content='{"questions":{},"questions":{}}').status_code==422
        request = {'decision_suite':'shifts','version':1,'text':'Today'}
        for override in ('app_context','child_context','model','questions','prompt'):
            assert client.post('/v1/jobs',json={**request,override:'new'}).status_code==422
        result = client.post('/v1/jobs',json=request)
        assert result.status_code==202
        job = result.json()
        assert client.get('/v1/jobs/'+job['job_id'],headers=foreign).status_code==404
        assert client.get('/v1/jobs/'+job['job_id']).json()['status']=='queued'
        assert client.delete('/v1/jobs/'+job['job_id']).json()['status']=='cancelled'
        assert client.post('/v1/decisions/pay/versions',json={'child_context':'overtime','model':'jev'}).is_success
        fresh = client.post('/v1/inputs',json={'text':'I worked late.'}).json()
        reused = {'decision':'pay','version':1,'input_id':fresh['input_id']}
        assert client.post('/v1/jobs',json=reused).status_code==422
        assert client.post('/v1/jobs',json={**reused,'choices':{'y':'yes','n':'no'}}).status_code==202
        assert client.post('/v1/jobs',json={**request,'input_id':fresh['input_id']}).status_code==422
    rows = [json.loads(line) for line in (tmp_path/'logs/audit.jsonl').read_text().splitlines()]
    assert any(row.get('job_id')==job['job_id'] and row.get('app_name')=='one' and row.get('status')==202 for row in rows)
