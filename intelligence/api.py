import asyncio
import hmac
import json
import logging
import secrets
import shutil
import time
from contextlib import asynccontextmanager, closing
from functools import partial
from pathlib import Path
from threading import BoundedSemaphore, Event, Thread

from fastapi import Depends, FastAPI, HTTPException, Request
from fastapi.exceptions import RequestValidationError
from starlette.concurrency import run_in_threadpool
from starlette.datastructures import UploadFile
from starlette.responses import JSONResponse

from . import jobs, registry, store


MAX_UPLOAD = 52 * 1024 * 1024
MAX_JSON = 256 * 1024


UPLOAD_TIMEOUT_SECONDS = 60


class RequestLimit:
    """Cap the actual stream even if a proxy forwards an incorrect length."""

    def __init__(self, app):
        self.app = app

    async def __call__(self, scope, receive, send):
        if scope['type'] != 'http':
            return await self.app(scope, receive, send)
        content_type = dict(scope['headers']).get(b'content-type', b'')
        upload = scope['path'] in ('/v1/jobs', '/v1/inputs') and content_type.startswith(b'multipart/form-data')
        remaining = MAX_UPLOAD if upload else MAX_JSON

        async def limited_receive():
            nonlocal remaining
            message = await receive()
            remaining -= len(message.get('body', b''))
            if remaining < 0:
                raise HTTPException(413, 'Request too large')
            return message

        await self.app(scope, limited_receive, send)


def parse_object(raw):
    def unique(pairs):
        data = dict(pairs)
        if len(data) != len(pairs):
            raise ValueError('Duplicate JSON key')
        return data

    if not isinstance(raw, (bytes, str)) or len(raw) > MAX_JSON:
        raise HTTPException(413, 'Invalid JSON part or size')
    try:
        data = json.loads(raw, object_pairs_hook=unique)
        if not isinstance(data, dict):
            raise ValueError
        json.dumps(data, ensure_ascii=False, allow_nan=False).encode()
    except (ValueError, RecursionError, OverflowError):
        raise HTTPException(422, 'Expected a JSON object with unique fields') from None
    return data


def exact(data, *keys):
    if set(data) != set(keys):
        raise HTTPException(422, 'Missing or unexpected fields')
    return data


def bearer(request):
    scheme, _, value = request.headers.get('authorization', '').partition(' ')
    if scheme.lower() != 'bearer' or not value or not value.isascii():
        raise HTTPException(401, 'Bearer credential required')
    return value


async def submission(request):
    if request.headers.get('content-type','').startswith('multipart/form-data'):
        async with request.form(max_files=5, max_fields=1, max_part_size=MAX_JSON) as form:
            if set(form) - {'request','audio','images'} or len(form.getlist('audio')) > 1:
                raise HTTPException(422, 'Unexpected upload part')
            data = parse_object(form.get('request'))
            async def read_media(part):
                if not isinstance(part, UploadFile):
                    raise HTTPException(422, 'Expected file attachment')
                return part.content_type, await part.read()
            audio = await read_media(form['audio']) if 'audio' in form else None
            images = [await read_media(image) for image in form.getlist('images')]
            return data, audio, images
    return parse_object(await request.body()), None, []


def resolve(db, app_id, data, input_only):
    if 'text' in data and (not isinstance(data['text'], str) or len(data['text']) > 32768):
        raise HTTPException(422,'Invalid text')
    if input_only:
        if set(data) - {'text'}:
            raise HTTPException(422, 'Unexpected input fields')
        return None
    selector = 'decision_suite' if 'decision_suite' in data else 'decision'
    name, version = data.get(selector), data.get('version')
    if not isinstance(name, str) or type(version) is not int or not 0 < version < 2**31:
        raise HTTPException(422, 'A name and positive version are required')
    if 'input_id' in data and (not isinstance(data['input_id'], str) or not data['input_id']):
        raise HTTPException(422, 'Invalid input ID')
    kind = 'suites' if selector == 'decision_suite' else 'decisions'
    publication = registry.get_version(db, app_id, kind, name, version)
    allowed = {selector, 'version', 'text', 'input_id'}
    if kind == 'decisions' and publication['questions']['answer']['model'] == 'jev':
        allowed.add('choices')
        choices = data.get('choices')
        if (not isinstance(choices, dict) or not 2 <= len(choices) <= 255 or
                any(not k.strip() or not isinstance(v,str) or not v.strip() for k,v in choices.items())):
            raise HTTPException(422, 'Supply 2–255 named choice descriptions')
        publication['questions']['answer']['choices'] = choices
    if set(data) - allowed:
        raise HTTPException(422, 'Unexpected decision fields')
    return publication


def prepare(root):
    store.initialize(root)
    with closing(store.connect(root)) as db:
        registry.initialize(db)
        jobs.initialize(db)


def create_app(root: Path, *, admin_key=None, engine=None):
    prepare(root)
    if admin_key is not None and (len(admin_key) < 32 or not admin_key.isascii()):
        raise ValueError('Admin key must have at least 32 ASCII characters')

    admissions = BoundedSemaphore(2)

    def supervise(stop):
        while not stop.is_set():
            try:
                jobs.work(root, engine, stop, partial(store.audit, root))
            except Exception as exc:
                logging.error('Worker interrupted: %s; restarting with recovery', type(exc).__name__)
            stop.wait(1)

    @asynccontextmanager
    async def lifespan(app):
        if engine is None:
            yield
            return
        stop = Event()
        thread = Thread(target=supervise, args=(stop,))
        thread.start()
        try:
            yield
        finally:
            stop.set()
            await run_in_threadpool(thread.join)

    app = FastAPI(lifespan=lifespan, docs_url=None, redoc_url=None, openapi_url=None)
    app.add_middleware(RequestLimit)

    @app.exception_handler(RequestValidationError)
    async def invalid(request, exc):
        return JSONResponse({'detail':'Invalid request'}, 422)

    @app.middleware('http')
    async def audit_call(request, call_next):
        start = time.monotonic()
        fields = request.state.fields = {'request_id':secrets.token_hex(12), 'started':store.utc_now()}
        length = request.headers.get('content-length', '0')
        if request.method in ('POST','PUT') and 'content-length' not in request.headers:
            response = JSONResponse({'detail':'Content-Length required'},411)
        elif not length.isdecimal() or len(length)>9 or int(length) > MAX_UPLOAD:
            response = JSONResponse({'detail':'Request too large'},413)
        else:
            try:
                response = await call_next(request)
            except Exception as exc:
                logging.error('Request %s failed: %s', fields['request_id'], type(exc).__name__)
                response = JSONResponse({'detail':'Internal error'},500)
        route = getattr(request.scope.get('route'), 'path', 'unmatched')
        response.headers['X-Request-ID'] = fields['request_id']
        store.audit(root, 'http', method=request.method, route=route, status=response.status_code,
                    duration_ms=round((time.monotonic()-start)*1000,2), **fields)
        return response

    def admin(request: Request):
        if admin_key is None:
            raise HTTPException(404,'Unknown operation')
        if not hmac.compare_digest(admin_key, bearer(request)):
            raise HTTPException(401,'Invalid administrator credential')

    async def app_id(request: Request):
        with closing(store.connect(root)) as db:
            owner = store.authenticate(db, bearer(request))
        request.state.fields.update(app_id=owner['id'],app_name=owner['name'])
        return owner['id']

    @app.get('/v1/admin/apps', dependencies=[Depends(admin)])
    def applications():
        with closing(store.connect(root)) as db:
            return store.administer(db, 'list')

    @app.post('/v1/admin/apps/{name}/{action}', dependencies=[Depends(admin)])
    def manage(name: str, action: str):
        with closing(store.connect(root)) as db:
            return store.administer(db, action, name)

    @app.post('/v1/registrations', status_code=201)
    async def register(request: Request):
        invitation = bearer(request)
        data = exact(parse_object(await request.body()), 'name')
        def redeem():
            with closing(store.connect(root)) as db:
                return store.provision(db, data['name'], invitation)
        owner = await run_in_threadpool(redeem)
        request.state.fields.update(app_id=owner['id'],app_name=owner['name'])
        return owner

    @app.get('/v1/me')
    async def identity(request: Request, owner=Depends(app_id)):
        return {'id':owner, 'name':request.state.fields['app_name']}

    @app.put('/v1/context')
    @app.put('/v1/suite-contexts/{name}')
    @app.put('/v1/child-contexts/{name}')
    async def configure(request: Request, name: str='', owner=Depends(app_id)):
        kind = {'context':'app_context', 'suite-contexts':'suite_context',
                'child-contexts':'child_context'}[request.url.path.split('/')[2]]
        data = exact(parse_object(await request.body()), 'instructions')
        with closing(store.connect(root)) as db:
            registry.put_context(db,owner,kind,name if kind!='app_context' else '',data['instructions'])
        return {'kind':kind, 'name':name}

    @app.get('/v1/jobs')
    def list_jobs(owner=Depends(app_id)):
        with closing(store.connect(root)) as db:
            return jobs.list_jobs(db,owner)

    @app.get('/v1/jobs/{job_id}')
    def poll(request: Request, job_id: str, owner=Depends(app_id)):
        with closing(store.connect(root)) as db:
            result = jobs.get_job(db,owner,job_id)
        request.state.fields.update(job_id=job_id, job_status=result['status'])
        return result

    @app.delete('/v1/jobs/{job_id}')
    def cancel(request: Request,job_id: str,owner=Depends(app_id)):
        with closing(store.connect(root)) as db:
            result = jobs.cancel(db,owner,job_id)
        request.state.fields['job_id'] = job_id
        return result

    @app.post('/v1/jobs', status_code=202)
    @app.post('/v1/inputs', status_code=202)
    async def submit(request: Request, owner=Depends(app_id)):
        # Reserve memory before parsing the upload, independently of persisted queue slots.
        if not admissions.acquire(blocking=False):
            raise HTTPException(429, 'Submissions busy', headers={'Retry-After': '5'})
        try:
            try:
                async with asyncio.timeout(UPLOAD_TIMEOUT_SECONDS):
                    data, audio, images = await submission(request)
            except TimeoutError:
                raise HTTPException(408, 'Input upload timed out') from None

            def enqueue():
                with closing(store.connect(root)) as db:
                    pub = resolve(db,owner,data,request.url.path.endswith('/inputs'))
                    return jobs.submit(db,root,owner,data,pub,audio,images)

            result = await run_in_threadpool(enqueue)
        finally:
            admissions.release()
        request.state.fields.update(job_id=result['job_id'],**{k:data[k] for k in ('decision_suite','decision','version') if k in data})
        return result

    def collection(kind):
        if kind not in ('suites','decisions'):
            raise HTTPException(404,'Unknown collection')
        return kind

    @app.post('/v1/{kind}/{name}/versions', status_code=201)
    async def publish(request: Request,kind: str,name: str,owner=Depends(app_id)):
        definition = parse_object(await request.body())
        def save():
            with closing(store.connect(root)) as db:
                return registry.publish(db,owner,collection(kind),name,definition)
        return await run_in_threadpool(save)

    @app.get('/v1/{kind}/{name}/versions/{version}')
    def version(kind: str,name: str,version: int,owner=Depends(app_id)):
        with closing(store.connect(root)) as db:
            if not 0 < version < 2**31:
                raise HTTPException(404,'Unknown version')
            return registry.get_version(db,owner,collection(kind),name,version)

    @app.get('/v1/{kind}')
    def versions(kind: str,owner=Depends(app_id)):
        with closing(store.connect(root)) as db:
            return registry.list_versions(db,owner,collection(kind))

    if shutil.disk_usage(root).free < 1024**3:
        logging.warning('Less than 1 GiB free on the service data volume')
    return app
