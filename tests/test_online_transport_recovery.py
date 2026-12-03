"""Entirely local tests. No production ledger/cache or API requests."""
import multiprocessing
import socket
import time
import unittest
from unittest.mock import patch
from ctguard import online_transport as t


def hung(sender):
    time.sleep(30)


def success(sender):
    sender.send(('ok', {'test_only': True}))
    sender.close()


def failed(sender):
    sender.send(('error', 'ReadTimeout'))
    sender.close()


def exited(sender):
    sender.close()


class TransportTests(unittest.TestCase):
    def test_defaults_finite(self):
        c=t.settings()
        self.assertEqual(c['deadline_seconds'],90)
        self.assertEqual(c['read_seconds'],45)

    def test_direct_explicit_only(self):
        self.assertEqual(t.settings()['mode'],'system')
        self.assertEqual(t.settings({'mode':'direct'})['mode'],'direct')

    def test_invalid_config_fail_closed(self):
        for c in [{'mode':'fallback'},{'read_seconds':0},{'deadline_seconds':float('inf')},{'unexpected':1}]:
            with self.assertRaises(t.TransportStopped):t.settings(c)

    def test_sdk_retries_zero_and_timeouts_local(self):
        with patch.object(socket.socket,'connect',side_effect=AssertionError('NETWORK_FORBIDDEN')):
            with t.make_client('LOCAL_TEST_ONLY_NOT_REAL_CREDENTIAL',{'mode':'direct'}) as client:
                self.assertEqual(client.max_retries,0)
                self.assertEqual(client.timeout.connect,8)
                self.assertEqual(client.timeout.read,45)
                self.assertEqual(client.timeout.write,15)
                self.assertEqual(client.timeout.pool,5)
                self.assertFalse(client._client._trust_env)

    def test_deadline_terminates_child(self):
        before={p.pid for p in multiprocessing.active_children()}
        start=time.monotonic()
        with self.assertRaisesRegex(t.TransportStopped,'UNRESOLVED_WALL_DEADLINE'):
            t.bounded_worker(hung,(),.5)
        self.assertLess(time.monotonic()-start,6)
        self.assertEqual(before,{p.pid for p in multiprocessing.active_children()})

    def test_success_worker_returns(self):
        self.assertEqual(t.bounded_worker(success,(),10),{'test_only':True})

    def test_error_never_retries(self):
        with self.assertRaisesRegex(t.TransportStopped,'UNRESOLVED_TRANSPORT_ReadTimeout'):
            t.bounded_worker(failed,(),10)

    def test_worker_exit_fails_closed(self):
        with self.assertRaisesRegex(t.TransportStopped,'UNRESOLVED_WORKER_EXIT'):
            t.bounded_worker(exited,(),10)

    def test_worker_exception_message_redacted(self):
        class Sender:
            def __init__(self):self.messages=[]
            def send(self,item):self.messages.append(item)
            def close(self):pass
        sender=Sender()
        with patch('ctguard.credentials.load_deepseek_api_key',side_effect=RuntimeError('SENSITIVE_TEST_SENTINEL')):
            t._request_worker(sender,{},t.settings())
        errors=[v for k,v in sender.messages if k=='error']
        self.assertEqual(errors[0]['error_code'],'RuntimeError')
        self.assertEqual(errors[0]['stage'],'worker_initialization')
        self.assertNotIn('SENSITIVE_TEST_SENTINEL',str(sender.messages))

    def test_send_once_forwards_exact_request(self):
        request={'identity':{'request_key':'unchanged'},'messages':[]}
        with patch.object(t,'bounded_worker',return_value={'test_only':True}) as w:
            t.send_once(request,{'mode':'direct'})
            self.assertIs(w.call_args.args[1][0],request)
            self.assertEqual(w.call_args.args[2],90)


if __name__=='__main__':unittest.main()
