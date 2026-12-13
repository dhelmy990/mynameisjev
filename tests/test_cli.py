import json
import os
import subprocess


def test_local_operator_can_provision_without_running_server(tmp_path):
    env = {'PATH':os.environ['PATH'], 'INTELLIGENCE_DATA_DIR':str(tmp_path)}
    def run(*cmd):
        result = subprocess.run(['intelligence', *cmd, '--json'], env=env, text=True, capture_output=True, check=True)
        return json.loads(result.stdout)
    account = run('app','create','workforce')
    assert account['api_key']
    listed = run('app','list')
    assert listed == [{'name':'workforce','status':'active','id':account['id']}]
    assert run('app','disable','workforce')['status']=='disabled'
