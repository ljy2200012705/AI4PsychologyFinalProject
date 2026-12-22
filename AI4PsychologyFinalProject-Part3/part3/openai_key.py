"""Manage only this project's OpenAI credential in the current user's Windows vault."""
import argparse
import ctypes as ct
from ctypes import wintypes as wt
import getpass
import os
import re
import sys

TARGET = 'AI4PsychologyFinalProject-Part3/OpenAI'
GENERIC = 1
LOCAL_MACHINE = 2  # Current user's subsequent logons on this computer only.
NOT_FOUND = 1168


class _Credential(ct.Structure):
    _fields_ = [
        ('Flags', wt.DWORD), ('Type', wt.DWORD), ('TargetName', wt.LPWSTR),
        ('Comment', wt.LPWSTR), ('LastWritten', wt.FILETIME),
        ('CredentialBlobSize', wt.DWORD), ('CredentialBlob', ct.c_void_p),
        ('Persist', wt.DWORD), ('AttributeCount', wt.DWORD),
        ('Attributes', ct.c_void_p), ('TargetAlias', wt.LPWSTR), ('UserName', wt.LPWSTR),
    ]


def _vault():
    if os.name != 'nt':
        raise RuntimeError('本机凭据管理功能仅适用于 Windows。其他系统请设置 OPENAI_API_KEY。')
    api = ct.WinDLL('Advapi32.dll', use_last_error=True)
    api.CredReadW.argtypes = (wt.LPCWSTR, wt.DWORD, wt.DWORD, ct.POINTER(ct.POINTER(_Credential)))
    api.CredReadW.restype = wt.BOOL
    api.CredWriteW.argtypes = (ct.POINTER(_Credential), wt.DWORD)
    api.CredWriteW.restype = wt.BOOL
    api.CredDeleteW.argtypes = (wt.LPCWSTR, wt.DWORD, wt.DWORD)
    api.CredDeleteW.restype = wt.BOOL
    api.CredFree.argtypes = (ct.c_void_p,)
    api.CredFree.restype = None
    return api


def _fail(code):
    raise RuntimeError(f'无法访问 Windows 凭据管理器（错误 {code}）。可改用 OPENAI_API_KEY。')


def read_local_key():
    if os.name != 'nt':
        return None
    api = _vault()
    ptr = ct.POINTER(_Credential)()
    if not api.CredReadW(TARGET, GENERIC, 0, ct.byref(ptr)):
        code = ct.get_last_error()
        if code == NOT_FOUND:
            return None
        _fail(code)
    try:
        c = ptr.contents
        if not c.CredentialBlob or not c.CredentialBlobSize:
            return None
        return ct.string_at(c.CredentialBlob, c.CredentialBlobSize).decode('utf-16-le')
    except UnicodeError:
        raise RuntimeError('项目凭据格式错误，请重新保存。') from None
    finally:
        api.CredFree(ptr)


def save_local_key(key):
    if not re.fullmatch(r'sk-[A-Za-z0-9_-]{16,}', key):
        raise ValueError('密钥格式有误，请只输入单行 OpenAI API Key。')
    api = _vault()
    blob = ct.create_string_buffer(key.encode('utf-16-le'))
    cred = _Credential(Type=GENERIC, TargetName=TARGET, UserName='OpenAI',
                       CredentialBlob=ct.addressof(blob), CredentialBlobSize=ct.sizeof(blob)-1,
                       Persist=LOCAL_MACHINE)
    try:
        if not api.CredWriteW(ct.byref(cred), 0):
            _fail(ct.get_last_error())
    finally:
        ct.memset(ct.addressof(blob), 0, ct.sizeof(blob))
    if read_local_key() != key:
        raise RuntimeError('写入后的读回校验失败。')


def remove_local_key():
    if not _vault().CredDeleteW(TARGET, GENERIC, 0):
        code = ct.get_last_error()
        if code != NOT_FOUND:
            _fail(code)


def main():
    parser = argparse.ArgumentParser(description='管理当前 Windows 用户的第三部分 OpenAI 凭据')
    parser.add_argument('action', choices=['status', 'save', 'remove'], nargs='?', default='status')
    args = parser.parse_args()
    try:
        if args.action == 'save':
            if not (sys.stdin.isatty() and sys.stderr.isatty()):
                parser.error('保存密钥请使用可隐藏输入的交互式终端。')
            key = getpass.getpass('OpenAI API Key (hidden): ').strip()
            save_local_key(key)
            print('已保存并校验本机项目凭据。')
        elif args.action == 'remove':
            remove_local_key()
            print('本机已无此项目凭据。')
        else:
            print('本机项目凭据已保存。' if read_local_key() else '本机未保存项目凭据。')
    except (OSError, RuntimeError, ValueError) as exc:
        parser.error(str(exc))


if __name__ == '__main__':
    main()
