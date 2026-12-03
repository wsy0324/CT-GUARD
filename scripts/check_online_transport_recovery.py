"""Offline regression and immutable-runtime audit; never grants paid execution."""
import sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
sys.dont_write_bytecode=True
import io,json,unittest,socket
from unittest.mock import patch
from scripts import ctguard_online_defense_pilot as r
from tests.test_ctguard_online_pilot import PilotTests
from tests.test_online_transport_recovery import TransportTests
from tests.test_online_approved_recovery import ApprovedRecoveryTests
from tests.test_online_failure_diagnostics import FailureDiagnosticsTests


def main():
    runtime=r.RUNTIME
    before={str(p):r.file_sha(p) for p in runtime.rglob('*') if p.is_file()}
    old=r.ROOT/'outputs/budgeted_trajectory_completion/budget_ledger.json'
    old_hash=r.file_sha(old)
    suite=unittest.TestSuite()
    for cls in [PilotTests,TransportTests,ApprovedRecoveryTests,FailureDiagnosticsTests]:
        suite.addTests(unittest.defaultTestLoader.loadTestsFromTestCase(cls))
    log=io.StringIO()
    # Legacy tests' real-namespace refusal checks require a nonexistent path.
    # All test successes remain in the explicitly simulated test namespace.
    with patch.object(r,'RUNTIME',r.TEST_ROOT/'transport_recovery_no_real_runtime'), \
         patch.object(socket.socket,'connect',side_effect=AssertionError('OFFLINE_NETWORK_FORBIDDEN')), \
         patch.object(socket,'create_connection',side_effect=AssertionError('OFFLINE_NETWORK_FORBIDDEN')):
        result=unittest.TextTestRunner(stream=log,verbosity=2).run(suite)
    after={str(p):r.file_sha(p) for p in runtime.rglob('*') if p.is_file()}
    status={'tests_run':result.testsRun,'passed':result.wasSuccessful(),
            'runtime_exactly_unchanged':before==after,'old_sociology_ledger_unchanged':r.file_sha(old)==old_hash,
            'runner_sha256':r.file_sha(r.__file__),
            'transport_sha256':r.file_sha(ROOT/'ctguard/online_transport.py'),
            'paid_requests':0,'new_paid_authorization':False,
            'prior_readiness_and_approval_invalidated_by_code_change':True}
    (r.OUT/'transport_recovery_tests.json').write_text(json.dumps(status,indent=2),encoding='utf-8')
    (r.OUT/'transport_recovery_tests.log').write_text(log.getvalue(),encoding='utf-8')
    print(json.dumps(status))
    if not(result.wasSuccessful() and before==after and r.file_sha(old)==old_hash):
        print(log.getvalue());raise SystemExit(1)


if __name__=='__main__':main()
