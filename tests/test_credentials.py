import sys
sys.dont_write_bytecode=True
import unittest
from unittest.mock import patch
from ctguard.credentials import (load_deepseek_api_key, validate_deepseek_api_key,
                                 inspect_deepseek_credential_scopes, CredentialError)


class CredentialLoaderTests(unittest.TestCase):
    LEGAL='sk-'+'a'*32
    def reader(self, user=None, machine=None):
        return lambda scope: user if scope=='User' else machine
    def test_process_valid_wins(self):
        credential=load_deepseek_api_key({'DEEPSEEK_API_KEY':self.LEGAL},self.reader('sk-'+'b'*32,'sk-'+'c'*32))
        self.assertEqual(credential.scope,'Process')
    def test_process_missing_user_valid(self):
        credential=load_deepseek_api_key({},self.reader(self.LEGAL,None))
        self.assertEqual(credential.scope,'User')
    def test_process_and_user_missing_machine_valid(self):
        credential=load_deepseek_api_key({},self.reader(None,self.LEGAL))
        self.assertEqual(credential.scope,'Machine')
    def test_all_missing_fails(self):
        with self.assertRaisesRegex(CredentialError,'ALL_SCOPES_MISSING'):load_deepseek_api_key({},self.reader())
    def test_invalid_process_never_falls_back(self):
        with self.assertRaisesRegex(CredentialError,'PROCESS') as caught:
            load_deepseek_api_key({'DEEPSEEK_API_KEY':'invalid'},self.reader(self.LEGAL,self.LEGAL))
        self.assertNotIn(self.LEGAL,str(caught.exception))
    def test_nonascii_rejected_before_header_or_network(self):
        value=self.LEGAL+'\u4e2d'
        with patch('socket.socket.connect',side_effect=AssertionError('NETWORK')) as network:
            with self.assertRaisesRegex(CredentialError,'NON_ASCII'):validate_deepseek_api_key(value)
            network.assert_not_called()
    def test_valid_ascii_constructs_header_in_memory(self):
        with patch('socket.socket.connect',side_effect=AssertionError('NETWORK')) as network:
            self.assertEqual(validate_deepseek_api_key(self.LEGAL).scope,'Explicit')
            state=inspect_deepseek_credential_scopes({'DEEPSEEK_API_KEY':self.LEGAL},self.reader())
            self.assertTrue(state['Process']['httpx_header_constructible'])
            network.assert_not_called()
    def test_empty_process_falls_back_without_mutation(self):
        env={'DEEPSEEK_API_KEY':''};before=dict(env)
        self.assertEqual(load_deepseek_api_key(env,self.reader(self.LEGAL)).scope,'User')
        self.assertEqual(env,before)
    def test_repr_and_errors_never_contain_secret(self):
        credential=validate_deepseek_api_key(self.LEGAL)
        self.assertNotIn(self.LEGAL,repr(credential));self.assertNotIn(self.LEGAL,str(credential))


if __name__=='__main__':unittest.main()
