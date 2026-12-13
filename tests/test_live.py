"""Run explicitly with INTELLIGENCE_LIVE=1 and the installed CPU models."""

import io
import json
import os
import secrets
import subprocess
import time

import pytest
from fastapi.testclient import TestClient
from PIL import Image

from intelligence import store
from intelligence.api import create_app


@pytest.mark.skipif(os.getenv('INTELLIGENCE_LIVE') != '1', reason='Requires local weights and ffmpeg with flite')
def test_local_cpu_pipeline(tmp_path):
    from intelligence.runtime import running

    for directory in ('models', 'bin'):
        (tmp_path / directory).symlink_to(store.data_dir() / directory)
    audio = subprocess.check_output([
        'ffmpeg', '-v', 'error', '-f', 'lavfi', '-i', "flite=text='The number is seven.':voice=slt",
        '-af', 'apad=pad_dur=0.7', '-ar', '16000', '-f', 'mp3', 'pipe:1',
    ])
    png = io.BytesIO()
    Image.new('RGB', (128, 128), 'red').save(png, 'PNG')
    admin = secrets.token_urlsafe(32)
    with running(tmp_path, 'default') as engine, TestClient(create_app(tmp_path, admin_key=admin, engine=engine)) as client:
        client.headers['Authorization'] = 'Bearer ' + admin
        invitation = client.post('/v1/admin/apps/demo/invite').raise_for_status().json()['invitation']
        client.headers['Authorization'] = 'Bearer ' + invitation
        key = client.post('/v1/registrations', json={'name': 'demo'}).raise_for_status().json()['api_key']
        client.headers['Authorization'] = 'Bearer ' + key
        for path, text in {
            'context': 'Use only the supplied evidence.',
            'suite-contexts/card': 'Report what is on the card and in the audio.',
            'child-contexts/color': 'What color is the image?',
            'child-contexts/number': 'Return the number spoken in the recording as an integer.',
            'child-contexts/summary': 'Describe the image in one short English sentence.',
        }.items():
            client.put('/v1/' + path, json={'instructions': text}).raise_for_status()
        definition = {'suite_context': 'card', 'questions': {
            'color': {'model': 'jev', 'child_context': 'color', 'choices': {'red': 'Red', 'blue': 'Blue'}},
            'number': {'model': 'llm', 'child_context': 'number', 'schema': {'type': 'integer'}},
        }}
        client.post('/v1/suites/card/versions', json=definition).raise_for_status()
        client.post('/v1/decisions/describe/versions', json={'model':'llm', 'child_context':'summary'}).raise_for_status()
        job = client.post('/v1/jobs', files=[
            ('request', (None, json.dumps({'decision_suite':'card', 'version':1, 'text':'Listen to the recording.'}), 'application/json')),
            ('audio', ('voice.mp3', audio, 'audio/mpeg')),
            ('images', ('card.png', png.getvalue(), 'image/png')),
        ]).raise_for_status().json()

        def wait_for_result(submission):
            deadline = time.monotonic() + 180
            while time.monotonic() < deadline:
                row = client.get('/v1/jobs/' + submission['job_id']).raise_for_status().json()
                if row['status'] == 'completed':
                    return row['result']
                assert row['status'] not in ('cancelled','failed'), row
                time.sleep(0.5)
            pytest.fail('Job timed out')

        answers = wait_for_result(job)['answers']
        assert answers['color']['choice'] == 'red', answers
        assert answers['number'] == 7, answers
        reused = client.post('/v1/jobs', json={
            'decision': 'describe', 'version': 1, 'input_id': job['input_id'],
        }).raise_for_status().json()
        assert 'red' in wait_for_result(reused)['answer'].lower()
    events = list(store.log_entries(tmp_path, 'demo'))
    assert {e['job_id'] for e in events if e['event'] == 'job_completed'} == {job['job_id'], reused['job_id']}
    fetched = {e['job_id'] for e in events if e.get('job_status') == 'completed'}
    assert fetched == {job['job_id'], reused['job_id']}
