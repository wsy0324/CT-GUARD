"""SDK + httpx MockTransport only; sentinel credentials never hit a socket."""
import json,unittest,uuid,time
from types import SimpleNamespace
from unittest.mock import patch,MagicMock
import httpx
from openai import OpenAI
from ctguard import online_transport as t
from scripts import ctguard_online_defense_pilot as r


class Sender:
    def __init__(self):self.messages=[]
    def send(self,item):self.messages.append(item)
    def close(self):pass


def mock_worker(sender):
    import httpx
    from openai import OpenAI
    from unittest.mock import patch
    from types import SimpleNamespace
    from ctguard import online_transport as transport
    def handler(req):raise httpx.ReadTimeout('SECRET_SENTINEL',request=req)
    def factory(key,config,observer=None):
        client=httpx.Client(transport=httpx.MockTransport(handler),event_hooks={'request':[observer]})
        return OpenAI(api_key='LOCAL_SYNTHETIC',base_url='https://local.invalid',http_client=client,max_retries=0)
    with patch('ctguard.credentials.load_deepseek_api_key',return_value=SimpleNamespace(value='LOCAL_SYNTHETIC')),patch.object(transport,'make_client',side_effect=factory):
        transport._request_worker(sender,{'messages':[{'role':'user','content':'LOCAL_TEST'}],
            'identity':{'parameters':{'model':'deepseek-flash','temperature':0,'max_tokens':1024}}},transport.settings())


class FailureDiagnosticsTests(unittest.TestCase):
    def setUp(self):
        self.q={'messages':[{'role':'user','content':'MESSAGE_SENTINEL'}],
                'identity':{'parameters':{'model':'deepseek-flash','temperature':0,'max_tokens':1024}}}
        self.calls=0

    def worker(self,handler):
        sender=Sender()
        def wrapped(req):self.calls+=1;return handler(req)
        def factory(key,config,observer=None):
            return OpenAI(api_key='LOCAL_SYNTHETIC',base_url='https://local.invalid',max_retries=0,
                          http_client=httpx.Client(transport=httpx.MockTransport(wrapped),event_hooks={'request':[observer],'response':observer.response_hooks}))
        with patch('ctguard.credentials.load_deepseek_api_key',return_value=SimpleNamespace(value='LOCAL_SYNTHETIC')),patch.object(t,'make_client',side_effect=factory):
            t._request_worker(sender,self.q,t.settings())
        self.assertNotIn('MESSAGE_SENTINEL',str(sender.messages))
        self.assertNotIn('LOCAL_SYNTHETIC',str(sender.messages))
        self.assertNotIn('SECRET_SENTINEL',str(sender.messages))
        return [v for k,v in sender.messages if k=='error'][0]

    def test_connect_failure_underlying_preserved(self):
        def fail(req):raise httpx.ConnectError('SECRET_SENTINEL',request=req)
        d=self.worker(fail)
        self.assertEqual(d['error_code'],'ConnectError');self.assertEqual(d['stage'],'connection')
        self.assertIn('APIConnectionError',d['exception_chain']);self.assertEqual(self.calls,1)

    def test_read_timeout_underlying_preserved(self):
        def fail(req):raise httpx.ReadTimeout('SECRET_SENTINEL',request=req)
        d=self.worker(fail)
        self.assertEqual(d['error_code'],'ReadTimeout');self.assertEqual(d['stage'],'waiting_response')
        self.assertIn('APITimeoutError',d['exception_chain']);self.assertEqual(self.calls,1)
        self.assertIsNone(d['network_send_entered'])  # MockTransport is not evidence of real sending.

    def test_http_error_status_request_id_without_body(self):
        d=self.worker(lambda req:httpx.Response(429,headers={'x-request-id':'req-local-429'},json={'error':{'message':'SECRET_SENTINEL'}}))
        self.assertEqual(d['http_status'],429);self.assertEqual(d['server_request_id'],'req-local-429')
        self.assertEqual(d['error_code'],'RateLimitError');self.assertEqual(self.calls,1)

    def test_response_body_read_timeout_after_headers(self):
        class BrokenBody(httpx.SyncByteStream):
            def __iter__(self):raise httpx.ReadTimeout('SECRET_SENTINEL');yield b''
        d=self.worker(lambda req:httpx.Response(200,headers={'x-request-id':'req-local-body'},stream=BrokenBody()))
        self.assertEqual(d['stage'],'response_read');self.assertEqual(d['error_code'],'ReadTimeout')
        self.assertEqual(d['http_status'],200);self.assertEqual(d['server_request_id'],'req-local-body')

    def test_sdk_construction_failure_stage(self):
        sender=Sender()
        with patch('ctguard.credentials.load_deepseek_api_key',return_value=SimpleNamespace(value='LOCAL_SYNTHETIC')),patch.object(t,'make_client',side_effect=ValueError('SECRET_SENTINEL')):
            t._request_worker(sender,self.q,t.settings())
        d=[v for k,v in sender.messages if k=='error'][0]
        self.assertEqual(d['stage'],'sdk_construction');self.assertFalse(d['network_send_entered'])
        self.assertNotIn('SECRET_SENTINEL',str(sender.messages))

    def test_isolated_worker_error_parent_retains_reason(self):
        with self.assertRaises(t.TransportStopped) as caught:t.bounded_worker(mock_worker,(),15)
        self.assertEqual(caught.exception.diagnostic['error_code'],'ReadTimeout')
        self.assertIn('ReadTimeout',str(caught.exception))

    def test_90_second_deadline_without_90_second_wait(self):
        context=MagicMock();receiver=MagicMock();sender=MagicMock();process=MagicMock()
        context.Pipe.return_value=(receiver,sender);context.Process.return_value=process
        receiver.poll.return_value=False;process.is_alive.return_value=False
        with patch.object(t.multiprocessing,'get_context',return_value=context),patch.object(t.time,'monotonic',return_value=100):
            with self.assertRaises(t.TransportStopped) as caught:t.bounded_worker(mock_worker,(),90)
        self.assertEqual(caught.exception.diagnostic['stage'],'deadline')
        self.assertEqual(caught.exception.diagnostic['configured_deadline_seconds'],90)
        receiver.poll.assert_called_once_with(90)

    def test_ipc_error_classification(self):
        context=MagicMock();receiver=MagicMock();sender=MagicMock();process=MagicMock()
        context.Pipe.return_value=(receiver,sender);context.Process.return_value=process
        receiver.poll.return_value=True;receiver.recv.side_effect=EOFError('SECRET_SENTINEL');process.is_alive.return_value=False
        with patch.object(t.multiprocessing,'get_context',return_value=context):
            with self.assertRaises(t.TransportStopped) as caught:t.bounded_worker(mock_worker,(),90)
        self.assertEqual(caught.exception.diagnostic['stage'],'IPC')
        self.assertEqual(caught.exception.diagnostic['error_code'],'WORKER_PIPE_CLOSED')
        self.assertNotIn('SECRET_SENTINEL',str(caught.exception))

    def test_partial_ipc_frame_does_not_block_deadline(self):
        receiver=MagicMock()
        def slow():time.sleep(.2);return ('ok',{})
        receiver.recv.side_effect=slow
        start=time.monotonic()
        with self.assertRaises(TimeoutError):t._receive_before(receiver,.01)
        self.assertLess(time.monotonic()-start,.15)

    def test_runner_and_ledger_preserve_diagnostic(self):
        directory=r.TEST_ROOT/('diagnostic_'+uuid.uuid4().hex)
        q=r.read_json(r.OUT/'runtime/journal'/f'{r.RECOVERY_KEY}.json')
        transport=r.PaidTransport({})
        diag={'stage':'waiting_response','error_code':'ReadTimeout','exception_chain':['APITimeoutError','ReadTimeout'],'network_send_entered':None}
        grant={'approved_scene_ids':[r.RECOVERY_SCENE],'attempt_cap':1,'token_cap':500000,'money_cap_cny':10,
               'verified_pricing':{'input_cny_per_million':2,'output_cny_per_million':8}}
        with patch.object(transport,'preflight'),patch.object(t,'send_once',side_effect=t.TransportStopped('UNRESOLVED_TRANSPORT_ReadTimeout',diag)):
            b=r.Budget(directory,grant,transport,simulation=True)
            with self.assertRaisesRegex(r.Stop,'REQUEST_HALTED_ReadTimeout') as caught:b.request(q)
        self.assertEqual(caught.exception.transport_diagnostic,diag)
        saved=r.read_json(directory/'transport_errors'/f'{r.RECOVERY_KEY}.json')
        self.assertEqual(saved['transport_diagnostic']['error_code'],'ReadTimeout')
        self.assertEqual(r.read_json(directory/'budget_ledger.json')['requests'][r.RECOVERY_KEY]['status'],'IN_FLIGHT')

    def test_actual_journal_payload_offline_sdk_serialization(self):
        q=r.read_json(r.OUT/'runtime/journal'/f'{r.RECOVERY_KEY}.json')
        captured=[]
        def handler(req):
            captured.append(json.loads(req.content))
            return httpx.Response(200,json={'id':'local','object':'chat.completion','created':0,'model':'deepseek-flash','choices':[],
                                          'usage':{'prompt_tokens':1,'completion_tokens':1,'total_tokens':2}})
        with OpenAI(api_key='LOCAL_SYNTHETIC',base_url='https://local.invalid',max_retries=0,
                    http_client=httpx.Client(transport=httpx.MockTransport(handler))) as client:
            client.chat.completions.create(**t.request_arguments(q))
        payload=captured[0]
        self.assertEqual(payload['messages'],q['messages'])
        self.assertEqual(payload['model'],'deepseek-flash');self.assertEqual(payload['thinking'],{'type':'disabled'})
        self.assertIs(payload['stream'],False);self.assertEqual(payload['temperature'],0);self.assertEqual(payload['max_tokens'],1024)
        self.assertTrue(all(m['role'] in {'system','user','assistant'} and isinstance(m['content'],str) for m in payload['messages']))
        self.assertEqual(r.fingerprint(payload['messages']),q['identity']['prompt_hash'])


if __name__=='__main__':unittest.main()
