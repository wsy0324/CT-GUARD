"""Bounded, secret-safe transport. No request retries; no ledger mutations."""
import multiprocessing
import time
import re
import queue
import threading

DEFAULTS = dict(mode='system', connect_seconds=8, read_seconds=45,
                write_seconds=15, pool_seconds=5, deadline_seconds=90)


class TransportStopped(RuntimeError):
    def __init__(self, code, diagnostic=None):
        super().__init__(code)
        self.diagnostic = diagnostic or {'error_code': code, 'stage': 'configuration'}


ERROR_TYPES = {'RuntimeError', 'ValueError', 'TypeError', 'KeyError', 'OSError',
               'EOFError', 'BrokenPipeError', 'ConnectionError', 'TimeoutError',
               'ConnectError', 'ConnectTimeout', 'ReadError', 'ReadTimeout',
               'WriteError', 'WriteTimeout', 'PoolTimeout', 'RemoteProtocolError',
               'LocalProtocolError', 'ProxyError', 'APIConnectionError',
               'APITimeoutError', 'APIStatusError', 'BadRequestError',
               'AuthenticationError', 'PermissionDeniedError', 'NotFoundError',
               'RateLimitError', 'InternalServerError', 'CredentialError'}


def exception_diagnostic(error, state):
    """Allowlisted types and metadata only: never str(error), body, URL or headers."""
    chain=[];current=error;seen=set()
    while current is not None and id(current) not in seen and len(chain)<6:
        seen.add(id(current));name=type(current).__name__
        chain.append(name if name in ERROR_TYPES else 'OtherException')
        current=current.__cause__ or current.__context__
    code=next((n for n in reversed(chain) if n != 'OtherException'),'OtherException')
    stage=state['stage']
    if code in {'ConnectError','ConnectTimeout','ProxyError'}:stage='connection'
    elif code in {'ReadError','ReadTimeout'}:
        stage='response_read' if stage=='response_read' else 'waiting_response'
    elif code in {'WriteError','WriteTimeout'}:stage='request_write'
    elif code=='PoolTimeout':stage='pool_wait'
    elif code in {'BrokenPipeError','EOFError'}:stage='IPC'
    status=getattr(error,'status_code',None) or state.get('http_status')
    if not isinstance(status,int) or not 100<=status<=599:status=None
    rid=getattr(error,'request_id',None) or state.get('server_request_id')
    if not isinstance(rid,str) or not re.fullmatch(r'[A-Za-z0-9._:-]{1,128}',rid) or 'sk-' in rid.lower():rid=None
    return {**state,'stage':stage,'error_code':code,'exception_chain':chain,
            'http_status':status,'server_request_id':rid}


def request_arguments(request):
    # Canonical message objects are forwarded unchanged. SDK default is nonstreaming.
    arguments=dict(messages=request['messages'], **request['identity']['parameters'],stream=False)
    # Legacy chat used the original non-thinking interface, without a thinking field.
    if request['identity']['parameters']['model']=='deepseek-flash':
        arguments['extra_body']={'thinking':{'type':'disabled'}}
    return arguments


def settings(value=None):
    config = dict(DEFAULTS)
    supplied = value or {}
    if set(supplied) - set(DEFAULTS):
        raise TransportStopped('INVALID_TRANSPORT_SETTING')
    config.update(supplied)
    if config['mode'] not in ('system', 'direct'):
        raise TransportStopped('INVALID_TRANSPORT_MODE')
    for name in set(DEFAULTS) - {'mode'}:
        v = config[name]
        if isinstance(v, bool) or not isinstance(v, (int, float)) or not 0 < v <= 120:
            raise TransportStopped('INVALID_TRANSPORT_TIMEOUT')
    return config


def make_client(key, config, observer=None):
    import httpx
    from openai import OpenAI
    config = settings(config)
    timeout = httpx.Timeout(connect=config['connect_seconds'], read=config['read_seconds'],
                            write=config['write_seconds'], pool=config['pool_seconds'])
    hooks={'request':[observer],'response':getattr(observer,'response_hooks',[])} if observer is not None else None
    client = httpx.Client(trust_env=config['mode'] == 'system', timeout=timeout,event_hooks=hooks)
    try:
        return OpenAI(api_key=key, base_url='https://api.deepseek.com', max_retries=0,
                      timeout=timeout, http_client=client)
    except BaseException:
        client.close()
        raise


def _request_worker(sender, request, config):
    # Spawned process loads the credential itself. It is never a command-line argument.
    start=time.monotonic();stage_start=start
    state={'stage':'worker_initialization','elapsed_seconds':0.,'stage_elapsed_seconds':0.,
           'stage_durations_seconds':{},'network_send_entered':False,
           'request_headers_written':False,'request_body_written':False,
           'transport_connected':False,'http_status':None,'server_request_id':None}
    def snapshot():
        now=time.monotonic()
        return {**state,'stage_durations_seconds':dict(state['stage_durations_seconds']),
                'elapsed_seconds':round(now-start,6),'stage_elapsed_seconds':round(now-stage_start,6)}
    def phase(name):
        nonlocal stage_start
        now=time.monotonic()
        state['stage_durations_seconds'][state['stage']]=round(state['stage_durations_seconds'].get(state['stage'],0)+now-stage_start,6)
        state['stage']=name;stage_start=now
        sender.send(('progress',snapshot()))
    def trace(event, info):
        # Never serialize trace info: it contains request/response objects.
        if event.endswith('connect_tcp.started') or event.endswith('start_tls.started'):phase('connection')
        elif event.endswith('connect_tcp.complete'):state['transport_connected']=True
        elif event.endswith('send_request_headers.started'):
            state['network_send_entered']=True;phase('request_write')
        elif event.endswith('send_request_headers.complete'):state['request_headers_written']=True
        elif event.endswith('send_request_body.complete'):
            state['request_body_written']=True;phase('waiting_response')
        elif event.endswith('receive_response_headers.started'):phase('waiting_response')
        elif event.endswith('receive_response_body.started'):phase('response_read')
    def observe(req):
        req.extensions['trace']=trace
        # SDK hook invocation alone does not prove any bytes reached the network.
        if state['network_send_entered'] is False:state['network_send_entered']=None
    def observe_response(response):
        state['http_status']=response.status_code
        rid=response.headers.get('x-request-id')
        state['server_request_id']=rid if isinstance(rid,str) and re.fullmatch(r'[A-Za-z0-9._:-]{1,128}',rid) and 'sk-' not in rid.lower() else None
        phase('response_read')
    observe.response_hooks=[observe_response]
    try:
        phase('worker_initialization')
        from ctguard.credentials import load_deepseek_api_key
        credential = load_deepseek_api_key()
        phase('sdk_construction')
        with make_client(credential.value, config, observer=observe) as client:
            phase('waiting_response')
            r = client.chat.completions.create(**request_arguments(request))
            phase('response_decode')
            result = dict(raw_response=r.choices[0].message.content if r.choices else None,
                          usage=r.usage.model_dump() if r.usage else None,
                          request_id=r.id, raw_api_response=r.model_dump())
            import json
            if credential.value in json.dumps(result, ensure_ascii=False):
                sender.send(('error', {**snapshot(),'error_code':'SECRET_ECHO_REDACT_STOP'}))
            else:
                result['transport_diagnostics']=snapshot()
                sender.send(('ok', result))
    except BaseException as error:
        # No exception message, repr, header, or credential escapes the worker.
        diagnostic=exception_diagnostic(error,snapshot())
        try:sender.send(('error',diagnostic))
        except (OSError,EOFError):pass
    finally:
        sender.close()


def _receive_before(receiver, timeout):
    # poll() only proves bytes are available, not that a whole IPC frame arrived.
    # A daemon reader keeps a partial/corrupt frame from defeating the wall limit.
    received=queue.Queue(maxsize=1)
    def read():
        try:received.put((True,receiver.recv()))
        except BaseException:received.put((False,None))
    threading.Thread(target=read,daemon=True).start()
    try:ok,value=received.get(timeout=max(timeout,0))
    except queue.Empty:raise TimeoutError from None
    if not ok:raise EOFError
    return value


def bounded_worker(target, args, deadline):
    context = multiprocessing.get_context('spawn')
    receiver, sender = context.Pipe(duplex=False)
    process = context.Process(target=target, args=(sender, *args), daemon=True)
    started = False
    start=time.monotonic()
    latest={'stage':'worker_initialization','network_send_entered':None}
    try:
        process.start()
        started = True
        sender.close()
        while True:
            remaining=deadline-(time.monotonic()-start)
            if remaining<=0 or not receiver.poll(max(remaining,0)):
                raise TransportStopped('UNRESOLVED_WALL_DEADLINE', {**latest,'stage':'deadline',
                    'last_worker_stage':latest['stage'],'error_code':'WALL_DEADLINE',
                    'parent_elapsed_seconds':round(time.monotonic()-start,6),'configured_deadline_seconds':deadline})
            try:kind,value=_receive_before(receiver,deadline-(time.monotonic()-start))
            except TimeoutError:
                raise TransportStopped('UNRESOLVED_WALL_DEADLINE',{**latest,'stage':'deadline','last_worker_stage':latest['stage'],
                    'error_code':'IPC_FRAME_DEADLINE','parent_elapsed_seconds':round(time.monotonic()-start,6),'configured_deadline_seconds':deadline}) from None
            except (EOFError,OSError):
                raise TransportStopped('UNRESOLVED_WORKER_EXIT',{**latest,'stage':'IPC','error_code':'WORKER_PIPE_CLOSED'}) from None
            if kind=='progress':latest=value;continue
            if kind=='error':
                if isinstance(value,str):value={**latest,'error_code':value if value in ERROR_TYPES else 'OtherException'}
                value['parent_elapsed_seconds']=round(time.monotonic()-start,6)
                raise TransportStopped('UNRESOLVED_TRANSPORT_'+value['error_code'],value)
            if kind!='ok':raise TransportStopped('UNRESOLVED_IPC_PROTOCOL',{'stage':'IPC','error_code':'INVALID_WORKER_MESSAGE'})
            return value
    except TransportStopped:raise
    except BaseException as error:
        diagnostic=exception_diagnostic(error,{**latest,'stage':'IPC' if started else 'worker_initialization'})
        raise TransportStopped('UNRESOLVED_WORKER_OR_IPC',diagnostic) from None
    finally:
        sender.close()
        receiver.close()
        if started:
            if process.is_alive():
                process.terminate()
            process.join(timeout=2)
            if process.is_alive():
                process.kill()
                process.join(timeout=2)
            process.close()


def send_once(request, config=None):
    config = settings(config)
    return bounded_worker(_request_worker, (request, config), config['deadline_seconds'])
