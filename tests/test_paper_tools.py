"""Exercise the paper bootstrap with local HTTP messages and small archives, never the network."""

import hashlib
from http.client import HTTPResponse
import io
from pathlib import Path
import runpy
import socket
import tarfile
import tempfile
import unittest


SCRIPT = Path(__file__).resolve().parents[1] / 'artifact' / 'paper_tools.py'
tools = runpy.run_path(str(SCRIPT))


def read_range(interval, data, status=206):
    client, server = socket.socketpair()
    with client, server:
        server.sendall(f'HTTP/1.0 {status} OK\r\nContent-Range: bytes {interval}\r\n\r\n'.encode() + data)
        server.shutdown(socket.SHUT_WR)
        with HTTPResponse(client) as reply:
            reply.begin()
            return tools['read_response'](reply, 4, 512)


def package(link=False):
    buffer = io.BytesIO()
    with tarfile.open(fileobj=buffer, mode='w:gz') as archive:
        info = tarfile.TarInfo('tex/paper.cls')
        if link:
            info.type = tarfile.SYMTYPE
            info.linkname = '../other.cls'
            archive.addfile(info)
        else:
            info.size = 4
            archive.addfile(info, io.BytesIO(b'test'))
    return buffer.getvalue()


def digest(data):
    return hashlib.sha256(data).hexdigest()


class PaperToolsTests(unittest.TestCase):
    def test_partial_response_includes_its_last_byte(self):
        self.assertEqual(read_range(f'512-515/{tools["TAR_BYTES"]}', b'test'), b'test')

    def test_wrong_range_or_unbounded_reply(self):
        size = tools['TAR_BYTES']
        for status, interval in ((200, f'512-515/{size}'), (206, f'511-514/{size}'), (206, '512-515/1024')):
            with self.subTest(interval=interval), self.assertRaisesRegex(ValueError, 'partial response'):
                read_range(interval, b'test', status)

    def test_misreported_response_size(self):
        for body in (b'tes', b'test!'):
            with self.subTest(body=body), self.assertRaisesRegex(ValueError, 'Expected 4 bytes'):
                read_range(f'512-515/{tools["TAR_BYTES"]}', body)

    def test_untrusted_or_changed_archive_member(self):
        good, link = package(), package(link=True)
        with tempfile.TemporaryDirectory() as temp:
            dest = Path(temp)
            for blob, archive_hash, member_hash, error in (
                (link, digest(good), digest(b'test'), 'input archive'),
                (link, digest(link), digest(b'test'), 'regular file'),
                (good, digest(good), digest(b'else'), 'SHA-256 mismatch: tex/paper.cls'),
            ):
                with self.subTest(error=error), self.assertRaisesRegex(ValueError, error):
                    tools['unpack'](blob, archive_hash, {'tex/paper.cls': member_hash}, dest)
                self.assertEqual(list(dest.iterdir()), [])

    def test_extract_only_named_file_without_overwrite(self):
        blob = package()
        with tempfile.TemporaryDirectory() as temp:
            dest = Path(temp)
            args = blob, digest(blob), {'tex/paper.cls': digest(b'test')}, dest
            tools['unpack'](*args)
            self.assertEqual((dest / 'paper.cls').read_bytes(), b'test')
            (dest / 'paper.cls').write_bytes(b'local')
            with self.assertRaises(FileExistsError):
                tools['unpack'](*args)
            self.assertEqual((dest / 'paper.cls').read_bytes(), b'local')


if __name__ == '__main__':
    unittest.main()
