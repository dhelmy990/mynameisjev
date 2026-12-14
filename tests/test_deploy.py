import sqlite3

import pytest

from scripts import deploy


SHA = 'a' * 40
RELEASE = {'id': 123, 'tag_name': 'v0.1.0', 'draft': False, 'prerelease': False,
           'author': {'login': 'dhelmy990'}, 'published_at': '2026-12-14T00:00:00Z'}
RUN = {'head_sha': SHA, 'event': 'release', 'conclusion': 'success', 'status': 'completed',
       'head_repository': {'full_name': 'dhelmy990/mynameisjev'}}


@pytest.mark.parametrize('change', [{'head_sha': 'b' * 40}, {'event': 'push'},
                                    {'status': 'in_progress'}, {'conclusion': 'failure'},
                                    {'head_repository': {'full_name': 'another/repo'}}])
def test_only_tested_release_commits_are_eligible(change):
    assert deploy.eligible(SHA, [RUN])
    assert not deploy.eligible(SHA, [{**RUN, **change}])


@pytest.mark.parametrize('change', [{'draft': True}, {'prerelease': True}, {'tag_name': 'development'},
                                    {'author': {'login': 'someone-else'}}])
def test_only_stable_owner_releases(change):
    assert deploy.candidate(RELEASE, {})
    assert not deploy.candidate({**RELEASE, **change}, {})
    assert not deploy.candidate(RELEASE, {'last': RELEASE['published_at']})


def test_defer_until_all_jobs_finish(tmp_path):
    with sqlite3.connect(tmp_path / 'intelligence.sqlite3') as db:
        db.execute('CREATE TABLE jobs(finished_at REAL)')
        db.execute('INSERT INTO jobs VALUES(NULL)')
        db.commit()
        assert deploy.busy(tmp_path)
        db.execute('UPDATE jobs SET finished_at=1')
    assert not deploy.busy(tmp_path)


def test_unhealthy_candidate_restores_prior_environment(tmp_path):
    old = tmp_path / 'venv'
    new = tmp_path / 'new'
    old.mkdir()
    new.mkdir()
    current = tmp_path / 'current'
    current.symlink_to(old)
    starts = []

    def restart():
        starts.append(current.resolve())
        if current.resolve() == new:
            raise RuntimeError('not ready')

    with pytest.raises(RuntimeError, match='not ready'):
        deploy.activate(tmp_path, new, RELEASE, SHA, restart)
    assert starts == [new, old]
    assert current.resolve() == old
    assert not deploy.candidate(RELEASE, deploy.read_state(tmp_path))


def test_interrupted_switch_recovers_before_contacting_github(tmp_path):
    old = tmp_path / 'venv'
    new = tmp_path / 'new'
    old.mkdir()
    new.mkdir()
    (tmp_path / 'current').symlink_to(old)
    with pytest.raises(KeyboardInterrupt):
        deploy.activate(tmp_path, new, RELEASE, SHA, lambda: (_ for _ in ()).throw(KeyboardInterrupt()))
    starts = []
    deploy.recover(tmp_path, lambda: starts.append((tmp_path / 'current').resolve()))
    assert starts == [old]
    assert 'pending' not in deploy.read_state(tmp_path)


def test_success_records_previous_installation_and_commit(tmp_path):
    old = tmp_path / 'venv'
    new = tmp_path / 'new'
    old.mkdir()
    new.mkdir()
    (tmp_path / 'current').symlink_to(old)
    deploy.activate(tmp_path, new, RELEASE, SHA, lambda: None)
    state = deploy.read_state(tmp_path)
    assert state['sha'] == SHA
    assert state['previous'] == str(old)
    assert (tmp_path / 'current').resolve() == new
    assert not deploy.candidate(RELEASE, state)
