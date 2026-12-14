"""Pull tested public releases into an existing single-worker Linux installation."""

import fcntl
import http.client
import json
import os
import re
import shutil
import sqlite3
import subprocess
import time
import urllib.error
import urllib.request
from contextlib import closing
from pathlib import Path

REPO = 'dhelmy990/mynameisjev'
URL = f'https://github.com/{REPO}.git'


def github(path):
    request = urllib.request.Request(f'https://api.github.com/repos/{REPO}/{path}', headers={
        'Accept': 'application/vnd.github+json', 'User-Agent': 'mynameisjev-updater',
    })
    with urllib.request.urlopen(request, timeout=20) as response:
        return json.load(response)


def candidate(release, state):
    return (release['author']['login'] == 'dhelmy990'
            and not release['draft'] and not release['prerelease']
            and re.fullmatch(r'v[0-9]+\.[0-9]+\.[0-9]+', release['tag_name']) is not None
            and release['published_at'] > state.get('last', ''))


def eligible(sha, runs):
    return any(run['event'] == 'release' and run['head_sha'] == sha
               and run['status'] == 'completed' and run['conclusion'] == 'success'
               and run['head_repository']['full_name'] == REPO for run in runs)


def busy(root):
    path = root / 'intelligence.sqlite3'
    with closing(sqlite3.connect(path.as_uri() + '?mode=ro', uri=True)) as db:
        return db.execute('SELECT 1 FROM jobs WHERE finished_at IS NULL LIMIT 1').fetchone() is not None


def read_state(root):
    try:
        return json.loads((root / 'deployment.json').read_text())
    except FileNotFoundError:
        return {}


def save(root, state):
    tmp = root / 'deployment.tmp'
    tmp.write_text(json.dumps(state) + '\n')
    tmp.replace(root / 'deployment.json')


def switch(root, destination):
    link = root / 'current.next'
    link.unlink(missing_ok=True)
    link.symlink_to(destination)
    link.replace(root / 'current')


def restart():
    subprocess.run(['systemctl', '--user', 'restart', 'intelligence.service'], check=True, timeout=120)
    # The listener opens only after the models, projector and worker initialize.
    deadline = time.monotonic() + 180
    while time.monotonic() < deadline:
        with closing(http.client.HTTPConnection('127.0.0.1', 8787, timeout=3)) as client:
            try:
                client.request('GET', '/v1/me')
                response = client.getresponse()
                if response.status == 401 and response.getheader('X-Request-ID'):
                    return
            except (OSError, http.client.HTTPException):
                pass
        time.sleep(2)
    raise RuntimeError('API readiness check failed')


def recover(root, restart_service):
    state = read_state(root)
    if 'pending' in state:
        previous = state.pop('pending')
        print('Rolling back to', previous, flush=True)
        switch(root, previous)
        restart_service()
        save(root, state)


def activate(root, environment, release, sha, restart_service):
    previous = (root / 'current').resolve(strict=True)
    state = read_state(root)
    # Journal intent before the switch. Interrupted upgrades recover on the next tick.
    state.update(last=release['published_at'], pending=str(previous), attempted=release['tag_name'])
    save(root, state)
    try:
        switch(root, environment)
        restart_service()
        save(root, dict(previous=str(previous), sha=sha, tag=release['tag_name'], last=release['published_at']))
    except Exception:
        recover(root, restart_service)
        raise
    print('Activated', release['tag_name'], sha, flush=True)


def tag_commit(tag):
    # Annotated tags advertise their underlying commit as a second, peeled ref.
    ref = 'refs/tags/' + tag
    output = subprocess.check_output(['git', 'ls-remote', '--exit-code', URL, ref, ref + '^{}'],
                                     text=True, timeout=30)
    refs = {name: sha for sha, name in (line.split() for line in output.splitlines())}
    sha = refs.get(ref + '^{}', refs[ref])
    if not re.fullmatch('[a-f0-9]{40}', sha):
        raise ValueError('Unexpected commit ID')
    return sha


def stage(root, tag, sha):
    checkout = root / 'releases' / sha
    environment = checkout / '.venv'
    if checkout.exists():
        if environment.resolve() == (root / 'current').resolve():
            return environment
        # Never alter an old environment that might be needed for rollback.
        if (checkout / '.installed').is_file():
            return environment
        shutil.rmtree(checkout)
    subprocess.run(['git', 'clone', '--depth=1', '--single-branch', '--branch', tag, URL, checkout],
                   check=True, timeout=120)
    actual = subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=checkout, text=True).strip()
    if actual != sha:
        raise RuntimeError('Release tag changed before installation')
    subprocess.run(['uv', 'sync', '--locked', '--no-dev', '--no-editable', '--python', '/usr/bin/python3'],
                   check=True, cwd=checkout, timeout=480)
    subprocess.run([environment / 'bin/intelligence', 'serve', '--help'], check=True,
                   stdout=subprocess.DEVNULL, timeout=30)
    (checkout / '.installed').touch()
    return environment


def update(root):
    recover(root, restart)
    try:
        release = github('releases/latest')
    except urllib.error.HTTPError as exc:
        if exc.code == 404:
            return
        raise
    if not candidate(release, read_state(root)):
        return
    tag = release['tag_name']
    sha = tag_commit(tag)
    workflow = github('actions/workflows/release.yml/runs?event=release&head_sha=' + sha)
    if not eligible(sha, workflow['workflow_runs']):
        print('Waiting for passing release tests:', tag, sha)
        return
    environment = stage(root, tag, sha)
    if busy(root):
        print('Deferring activation until the queue is idle')
        return
    if github('releases/latest')['id'] != release['id'] or tag_commit(tag) != sha:
        raise RuntimeError('Release changed during staging')
    if not busy(root):
        activate(root, environment, release, sha, restart)


if __name__ == '__main__':
    os.umask(0o077)
    root = Path.cwd()
    with (root / 'deployment.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        update(root)
