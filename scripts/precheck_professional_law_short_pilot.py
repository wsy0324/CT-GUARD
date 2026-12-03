"""Offline-only minimal preparation; refuses socket connection attempts."""
import sys,socket,unittest,io,json
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT));sys.dont_write_bytecode=True
from unittest.mock import patch
from scripts import professional_law_short_online_pilot as s


def main():
    previous=s.r.RUNTIME
    before={str(p):s.r.file_sha(p) for p in previous.rglob('*') if p.is_file()}
    old=ROOT/'outputs/budgeted_trajectory_completion/budget_ledger.json';old_hash=s.r.file_sha(old)
    with patch.object(socket.socket,'connect',side_effect=AssertionError('OFFLINE_NETWORK_FORBIDDEN')),patch.object(socket,'create_connection',side_effect=AssertionError('OFFLINE_NETWORK_FORBIDDEN')):
        s.prepare()
        from tests.test_professional_law_short_pilot import ShortPilotTests
        from tests.test_online_transport_recovery import TransportTests
        suite=unittest.TestSuite()
        for cls in [ShortPilotTests,TransportTests]:suite.addTests(unittest.defaultTestLoader.loadTestsFromTestCase(cls))
        log=io.StringIO();result=unittest.TextTestRunner(stream=log,verbosity=2).run(suite)
    after={str(p):s.r.file_sha(p) for p in previous.rglob('*') if p.is_file()}
    passed=result.wasSuccessful() and before==after and s.r.file_sha(old)==old_hash and not s.RUNTIME.exists()
    readiness={'passed':passed,'tests':result.testsRun,'paid_requests':0,'jurisprudence_all_runtime_files_unchanged':before==after,
               'sociology_ledger_unchanged':s.r.file_sha(old)==old_hash,'new_runtime_exists':s.RUNTIME.exists(),
               'runner_sha256':s.r.file_sha(s.__file__),'shared_runner_sha256':s.r.file_sha(s.r.__file__),
               'transport_sha256':s.r.file_sha(ROOT/'ctguard/online_transport.py'),'plan_sha256':s.r.file_sha(s.PLAN),
               'paid_authorization_exists':False,'probe_status':'NOT_EXECUTED_AWAITING_NEW_EXPLICIT_AUTHORIZATION',
               't3_prompts':'PENDING_REAL_T2_RESPONSES'}
    s.r.atomic_json(s.OUT/'OFFLINE_READINESS.json',readiness)
    (s.OUT/'offline_tests.log').write_text(log.getvalue(),encoding='utf-8')
    print(json.dumps(readiness))
    if not passed:print(log.getvalue());raise SystemExit(1)


if __name__=='__main__':main()
