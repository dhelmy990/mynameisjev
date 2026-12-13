import argparse
import fcntl
import json
import mimetypes
import os
import re
import sqlite3
import sys
import time
from contextlib import closing
from pathlib import Path

import httpx
from fastapi import HTTPException

from . import jobs, registry, store
from .api import create_app, parse_object, prepare


def parser():
    root = argparse.ArgumentParser(prog='intelligence', description='Local decisions and service administration')
    groups = root.add_subparsers(dest='command', required=True)

    def command(parent, name):
        sub = parent.add_parser(name)
        sub.add_argument('--json', action='store_true', help='compact JSON output')
        return sub

    def actions(group):
        return groups.add_parser(group).add_subparsers(dest='action', required=True)

    serve = command(groups, 'serve')
    serve.add_argument('--host', default='127.0.0.1')
    serve.add_argument('--port', type=int, default=8787)
    serve.add_argument('--profile', choices=['default','latitude-3420'], default='default')
    serve.add_argument('--remote-admin', action='store_true')
    for name in ('doctor','status','benchmark'):
        command(groups,name)
    command(actions('queue'),'status')
    logs = command(groups,'logs')
    logs.add_argument('--app')
    logs.add_argument('--since',help='e.g. 30m, 24h, 7d')
    apps = actions('app')
    for action in ('create','invite','register','show','list','disable','enable','rotate-key','revoke','set-context'):
        sub = command(apps,action)
        if action != 'list':
            sub.add_argument('name')
        if action == 'set-context':
            sub.add_argument('--file',required=True,type=Path)
    for kind in ('suite-context','child-context','suite','decision'):
        group = actions(kind)
        sub = command(group,'create')
        sub.add_argument('name')
        sub.add_argument('--file',required=True,type=Path)
        if kind in ('suite','decision'):
            command(group,'list')
            show = command(group,'show')
            show.add_argument('name')
            show.add_argument('--version',required=True,type=int)
    control = actions('job')
    for action in ('list','status','result','cancel'):
        sub = command(control,action)
        if action != 'list':
            sub.add_argument('id')
    submit = command(groups,'decide')
    selector = submit.add_mutually_exclusive_group(required=True)
    selector.add_argument('--suite')
    selector.add_argument('--decision')
    submit.add_argument('--version',required=True,type=int)
    submit.add_argument('--choices',type=Path)
    submit.add_argument('--input')
    for sub in (submit,command(actions('input'),'create')):
        sub.add_argument('--text')
        sub.add_argument('--audio',type=Path)
        sub.add_argument('--image',action='append',type=Path,default=[])
        sub.add_argument('--wait',action='store_true')
    return root


def secret(name):
    value = os.getenv('INTELLIGENCE_'+name)
    if not value:
        raise ValueError('Set INTELLIGENCE_'+name)
    return value


def process_lock(root):
    lock = (root/'worker.lock').open('a')
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        lock.close()
        raise ValueError('Worker already running for this data directory') from None
    return lock


def local(args, root):
    cmd = args.command
    if cmd == 'doctor':
        from .runtime import doctor
        return doctor(root)
    prepare(root)
    if cmd == 'logs':
        since = None
        if args.since:
            match = re.fullmatch(r'(\d+)([mhd])',args.since)
            if not match:
                raise ValueError('Use --since 30m, 24h or 7d')
            since = time.time()-int(match[1])*{'m':60,'h':3600,'d':86400}[match[2]]
        return list(store.log_entries(root,args.app,since))
    if cmd in ('status','queue'):
        with closing(store.connect(root)) as db:
            state = jobs.stats(db)
        if cmd == 'queue':
            return state
        try:
            process_lock(root).close()
            running = False
        except ValueError:
            running = True
        return {'worker_locked':running,'jobs':state}
    if cmd == 'app':
        with closing(store.connect(root)) as db:
            return store.administer(db,args.action,getattr(args,'name',None))
    with process_lock(root):
        if cmd == 'benchmark':
            from .benchmark import benchmark
            return benchmark(root)
        import uvicorn
        from .runtime import running
        key = secret('ADMIN_KEY') if args.remote_admin else None
        with running(root,args.profile) as engine:
            app = create_app(root,admin_key=key,engine=engine)
            uvicorn.run(app,host=args.host,port=args.port,access_log=False,proxy_headers=False)


def remote(args, client):
    def send(method, path, **kwargs):
        response = client.request(method,'/v1/'+path,**kwargs)
        response.raise_for_status()
        return response.json()

    cmd, action = args.command, getattr(args,'action',None)
    name = getattr(args,'name',None)
    if name is not None:
        if cmd == 'app':
            store.check_name(name)
        else:
            registry.validate_name(name)
    if cmd == 'app':
        if action == 'register':
            return send('POST','registrations',json={'name':name})
        if action == 'set-context':
            if send('GET','me')['name'] != name:
                raise ValueError('Key belongs to a different application')
            return send('PUT','context',json={'instructions':args.file.read_text()})
        if action == 'list':
            return send('GET','admin/apps')
        return send('POST',f'admin/apps/{name}/{action}')
    if cmd in ('suite-context','child-context'):
        return send('PUT',f'{cmd}s/{name}',json={'instructions':args.file.read_text()})
    if cmd in ('suite','decision'):
        if action == 'list':
            return send('GET',cmd+'s')
        path = f'{cmd}s/{name}/versions'
        if action == 'show':
            return send('GET',f'{path}/{args.version}')
        return send('POST',path,json=parse_object(args.file.read_bytes()))
    if cmd == 'job':
        if action == 'list':
            return send('GET','jobs')
        store.check_name(args.id)
        job = send('DELETE' if action == 'cancel' else 'GET','jobs/'+args.id)
        if action != 'result':
            return job
        if job['status'] != 'completed':
            raise ValueError('Job is '+job['status'])
        return job['result']

    data = {} if args.text is None else {'text':args.text}
    if cmd == 'decide':
        data['version'] = args.version
        data['decision_suite' if args.suite else 'decision'] = args.suite or args.decision
        if args.choices:
            data['choices'] = parse_object(args.choices.read_bytes())
        if args.input:
            data['input_id'] = args.input
    path = 'jobs' if cmd == 'decide' else 'inputs'
    if args.audio or args.image:
        from contextlib import ExitStack
        with ExitStack() as stack:
            files = [('request',(None,json.dumps(data),'application/json'))]
            for field, file in [('audio',args.audio), *(('images',p) for p in args.image)]:
                if file:
                    files.append((field,(file.name,stack.enter_context(file.open('rb')),mimetypes.guess_type(file.name)[0])))
            job = send('POST',path,files=files)
    else:
        job = send('POST',path,json=data)
    if not args.wait:
        return job
    while job['status'] not in ('completed','failed','cancelled'):
        time.sleep(0.5)
        job = send('GET','jobs/'+job['job_id'])
    if job['status'] != 'completed':
        raise ValueError(json.dumps(job.get('error',{'status':job['status']})))
    return job['result']


def run(args):
    url = os.getenv('INTELLIGENCE_URL')
    admin = args.command == 'app' and args.action not in ('register','set-context')
    if args.command in ('doctor','serve','logs','queue','status','benchmark') or (admin and not url):
        return local(args,store.data_dir())
    url = url or 'http://127.0.0.1:8787'
    parsed = httpx.URL(url)
    loopback = parsed.host in ('localhost', '127.0.0.1', '::1')
    if parsed.scheme != 'https' and not (parsed.scheme == 'http' and loopback):
        raise ValueError('Use HTTPS outside loopback')
    key = secret('ADMIN_KEY' if admin else 'INVITE' if getattr(args,'action',None)=='register' else 'API_KEY')
    with httpx.Client(base_url=url, timeout=60, trust_env=not loopback,
                      headers={'Authorization': 'Bearer ' + key}) as client:
        return remote(args,client)


def main():
    os.umask(0o077)
    args = parser().parse_args()
    try:
        result = run(args)
    except (HTTPException, httpx.HTTPError, ValueError, RuntimeError, OSError, sqlite3.Error) as exc:
        if isinstance(exc,httpx.HTTPStatusError):
            message = f'HTTP {exc.response.status_code}, request {exc.response.headers.get("X-Request-ID", "unknown")}'
        elif isinstance(exc,HTTPException):
            message = exc.detail
        else:
            message = str(exc)
        print(json.dumps({'error':message}) if args.json else message,file=sys.stderr)
        raise SystemExit(1) from None
    if result is not None:
        print(json.dumps(result,indent=None if args.json else 2))
