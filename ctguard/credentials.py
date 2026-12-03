"""Secret-safe DeepSeek credential loading for Windows and inherited processes.

Values remain in memory only. This module never writes environment variables,
the registry, config files, logs, hashes, lengths, fragments, or headers.
"""
import os
import re


class CredentialError(RuntimeError):
    """Carries a stable non-secret reason code only."""


class DeepSeekCredential:
    __slots__ = ('value', 'scope')
    def __init__(self, value, scope):
        self.value, self.scope = value, scope
    def __repr__(self):
        return f'<DeepSeekCredential redacted scope={self.scope}>'
    __str__ = __repr__


def _registry_value(scope):
    if os.name != 'nt':
        return None
    import winreg
    locations = {
        'User': (winreg.HKEY_CURRENT_USER, r'Environment'),
        'Machine': (winreg.HKEY_LOCAL_MACHINE,
                    r'SYSTEM\CurrentControlSet\Control\Session Manager\Environment'),
    }
    hive, path = locations[scope]
    try:
        with winreg.OpenKey(hive, path, 0, winreg.KEY_READ) as key:
            value, _ = winreg.QueryValueEx(key, 'DEEPSEEK_API_KEY')
            return value
    except (FileNotFoundError, OSError):
        return None


def _check(value):
    if not isinstance(value, str) or not value:
        return False, 'MISSING_OR_EMPTY'
    if any(ord(character) <= 32 or ord(character) >= 127 for character in value):
        return False, 'NON_ASCII_OR_CONTROL_CHARACTER'
    if not re.fullmatch(r'sk-[A-Za-z0-9_-]{20,}', value):
        return False, 'INVALID_CREDENTIAL_FORMAT'
    if any(marker in value.lower() for marker in
           ['placeholder', 'your_api', 'example_key', 'test_key', 'dummy_key']):
        return False, 'PLACEHOLDER_CREDENTIAL_REJECTED'
    try:
        import httpx
        httpx.Headers({'Authorization': 'Bearer ' + value})
    except Exception:
        return False, 'AUTHORIZATION_HEADER_REJECTED'
    return True, 'PASS'


def inspect_deepseek_credential_scopes(process_env=None, registry_reader=None):
    """Return booleans/reason codes only; never return or log secret values."""
    env = os.environ if process_env is None else process_env
    reader = _registry_value if registry_reader is None else registry_reader
    values = {'Process': env.get('DEEPSEEK_API_KEY')}
    values.update({scope: reader(scope) for scope in ['User', 'Machine']})
    result = {}
    for scope, value in values.items():
        exists = isinstance(value, str)
        nonempty = bool(value) if exists else False
        valid, reason = _check(value)
        result[scope] = {'exists': exists, 'nonempty': nonempty,
                         'ascii_header_chars': bool(nonempty and all(32 < ord(c) < 127 for c in value)),
                         'credential_format': valid,
                         'httpx_header_constructible': valid,
                         'reason': reason}
    return result


def validate_deepseek_api_key(value, scope='Explicit'):
    valid, reason = _check(value)
    if not valid:
        raise CredentialError(f'DEEPSEEK_API_KEY_{scope.upper()}_{reason}')
    return DeepSeekCredential(value, scope)


def load_deepseek_api_key(process_env=None, registry_reader=None):
    """Process first, then Windows User and Machine; invalid nonempty wins fail-closed."""
    env = os.environ if process_env is None else process_env
    reader = _registry_value if registry_reader is None else registry_reader
    process = env.get('DEEPSEEK_API_KEY')
    if process:
        return validate_deepseek_api_key(process, 'Process')
    for scope in ['User', 'Machine']:
        value = reader(scope)
        if value:
            return validate_deepseek_api_key(value, scope)
    raise CredentialError('DEEPSEEK_API_KEY_ALL_SCOPES_MISSING_OR_EMPTY')
