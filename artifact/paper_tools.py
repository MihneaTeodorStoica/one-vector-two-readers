"""Prepare the paper's Linux x86-64 TeX inputs once; build with no network or prior cache."""

import argparse
import hashlib
import io
import os
from pathlib import Path
import re
import shutil
import subprocess
import tarfile
from typing import NamedTuple
from urllib.parse import urlsplit
from urllib.request import HTTPRedirectHandler, ProxyHandler, Request, build_opener
from xml.etree import ElementTree as ET
from zipfile import ZIP_DEFLATED, ZipFile


INDEX = Path(__file__).with_name('tex-files.tsv')
INDEX_SHA = '2fc81558d332172934e2ffa26df546d4b587c0bb63bfe0d3faa0c3c11ccd39e2'
TAR = 'https://data1b.fullyjustified.net/tlextras-2022.0r0.tar'
TAR_BYTES = 2_881_562_112
TECTONIC = ('https://github.com/tectonic-typesetting/tectonic/releases/download/'
            'tectonic%400.17.0/tectonic-0.17.0-x86_64-unknown-linux-musl.tar.gz')
SPRINGER = ('https://raw.githubusercontent.com/DanySK/Template-LaTeX-Springer-svjour3/'
            '3203d5a64d9b0971e4656c68a2324d6ead9c3c8c/')
BINARY = 'a98aa59ad5c1df39a6c9e56cbfc5088f2b11d6c179c0130b97998e4bd46a46da'
STYLES = {
    'svjour3.cls': (47_679, 'e9840b9fdd767d9ecf92e2c79319084b4764810ed27c792872ac8be8ceae0a07'),
    'svglov3.clo': (3_696, '7524d6ec8fc3fe6216e6ce97db64caff366e76312b2caf65b3a8437ef4c0c032'),
    'spmpsci.bst': (30_130, 'ad80c3ef28c671efbab5a3c624fe77414733898cff590b1f61ac177ce3334950'),
}


class Member(NamedTuple):
    start: int
    end: int  # exclusive, including for the last member of an HTTP range
    digest: str
    name: str


def check(data, expected, name):
    if hashlib.sha256(data).hexdigest() != expected:
        raise ValueError(f'SHA-256 mismatch: {name}')


def members():
    data = INDEX.read_bytes()
    check(data, INDEX_SHA, INDEX.name)
    files = []
    for row in data.decode('ascii').splitlines()[1:]:
        start, size, digest, name = row.split('\t')
        files.append(Member(int(start), int(start) + int(size), digest, name))
    return files


def groups(files):
    """Coalesce nearby members; don't download the entire 2.9 GB archive."""
    group = []
    for item in files:
        if group and (item.start - group[-1].end > 256 * 1024 or item.end - group[0].start > 8 * 1024**2):
            yield group
            group = []
        group.append(item)
    if group:
        yield group


class ReleaseRedirect(HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        target = urlsplit(newurl)
        if req.full_url != TECTONIC or (target.scheme, target.netloc) != ('https', 'release-assets.githubusercontent.com'):
            raise ValueError('Unexpected public download redirect')
        return super().redirect_request(req, fp, code, msg, headers, newurl)


def read_response(response, size, start=None):
    if start is not None:
        expected = f'bytes {start}-{start + size - 1}/{TAR_BYTES}'
        if response.status != 206 or response.headers.get('Content-Range') != expected:
            raise ValueError(f'Expected an exact partial response: {expected}')
    elif response.status != 200:
        raise ValueError(f'Unexpected HTTP status: {response.status}')
    data = response.read(size + 1)
    if len(data) != size:
        raise ValueError(f'Expected {size} bytes, got {len(data)}')
    return data


def unpack(data, digest, wanted, destination):
    """Never extract a supplied path, link or mode from either archive."""
    check(data, digest, 'input archive')
    with tarfile.open(fileobj=io.BytesIO(data)) as archive:
        for path, expected in wanted.items():
            member = archive.getmember(path)
            if not member.isfile():
                raise ValueError(f'Expected a regular file: {path}')
            content = archive.extractfile(member).read()
            check(content, expected, path)
            with (destination / Path(path).name).open('xb') as output:
                output.write(content)


def fingerprint(files):
    # The format-cache key must describe this subset, not the upstream tar.
    hashes = {f.name: f.digest for f in files}
    hashes.update({name: digest for name, (_, digest) in STYLES.items()})
    listing = ''.join(f'{hashes[name]}  {name}\n' for name in sorted(hashes)).encode()
    return hashes, hashlib.sha256(listing).hexdigest().encode()


def verify_file(path, expected):
    if path.is_symlink() or not path.is_file():
        raise ValueError(f'Expected a regular file: {path.name}')
    with path.open('rb') as f:
        if hashlib.file_digest(f, 'sha256').hexdigest() != expected:
            raise ValueError(f'SHA-256 mismatch: {path.name}')


def verify(tools, files):
    bundle = tools / 'bundle'
    hashes, key = fingerprint(files)
    hashes['SHA256SUM'] = hashlib.sha256(key).hexdigest()
    if bundle.is_symlink() or {p.name for p in bundle.iterdir()} != hashes.keys():
        raise ValueError('Unexpected or missing bundle files')
    verify_file(tools / 'tectonic', BINARY)
    for name, expected in hashes.items():
        verify_file(bundle / name, expected)
    print(f'Verified Tectonic 0.17.0, Springer SVJour3 and {len(files)} TeX resources.', flush=True)


def fetch(tools, files):
    tools.mkdir(mode=0o700)
    bundle = tools / 'bundle'
    bundle.mkdir()
    opener = build_opener(ProxyHandler({}), ReleaseRedirect())
    received = 0

    def get(url, size, start=None):
        nonlocal received
        headers = {'Accept-Encoding': 'identity', 'User-Agent': 'PaperTools/1.0 (Tectonic 0.17.0 bundle installer)'}
        if start is not None:
            headers['Range'] = f'bytes={start}-{start + size - 1}'
        with opener.open(Request(url, headers=headers), timeout=30) as response:
            data = read_response(response, size, start)
        received += len(data)
        return data

    for name, (size, digest) in STYLES.items():
        data = get(SPRINGER + name, size)
        check(data, digest, name)
        (bundle / name).write_bytes(data)
    unpack(get(TECTONIC, 10_151_914), '8533d07f9ccbd7a65824b9e0459041bca34af1eb33daba48f59215593753a3b7',
           {'tectonic': BINARY}, tools)
    for group in groups(files):
        start = group[0].start
        body = memoryview(get(TAR, group[-1].end - start, start))
        for item in group:
            data = body[item.start - start:item.end - start]
            check(data, item.digest, item.name)
            with (bundle / item.name).open('xb') as output:
                output.write(data)
    with (bundle / 'SHA256SUM').open('xb') as output:
        output.write(fingerprint(files)[1])
    (tools / 'tectonic').chmod(0o755)
    print(f'Received {received} bytes of public build inputs.')


def article_files(paper, bundle, destination):
    """Compile the very same flat source set that the journal will receive."""
    destination.mkdir()
    for name in STYLES:
        shutil.copyfile(bundle / name, destination / name)
    shutil.copyfile(paper / 'references.bib', destination / 'references.bib')
    text = (paper / 'main.tex').read_text(encoding='utf-8')

    # Both table inputs are complete tabular environments, with no nested inputs.
    def table(match):
        return (paper / (match[1] + '.tex')).read_text(encoding='utf-8').rstrip()

    text = re.sub(r'\\input\{([\w/-]+)\}', table, text)
    figures = re.findall(r'\{figures/([\w-]+\.pdf)\}', text)
    for i, name in enumerate(figures, 1):
        target = f'Fig{i}.pdf'
        shutil.copyfile(paper / 'figures' / name, destination / target)
        text = text.replace('{figures/' + name + '}', '{' + target + '}')
    (destination / 'main.tex').write_text(text, encoding='utf-8')


def build(tools, source, output):
    output.mkdir(mode=0o700)
    cache = output / 'cache'
    cache.mkdir()
    config = ET.Element('fontconfig')
    ET.SubElement(config, 'dir').text = str(tools / 'bundle')
    ET.SubElement(config, 'cachedir').text = str(cache / 'fonts')
    fonts = cache / 'fonts.conf'
    ET.ElementTree(config).write(fonts, encoding='utf-8', xml_declaration=True)
    env = dict(os.environ, HOME=str(cache), XDG_CACHE_HOME=str(cache), XDG_CONFIG_HOME=str(cache),
               FONTCONFIG_FILE=str(fonts), TMPDIR=str(cache), SOURCE_DATE_EPOCH='1796569800', TZ='UTC')
    flat = source / 'article'
    article_files(source / 'paper', tools / 'bundle', flat)
    for directory, name in ((flat, 'main.tex'), (source / 'paper', 'supplement.tex')):
        subprocess.run([tools / 'tectonic', '--bundle', tools / 'bundle', '--only-cached', '--untrusted',
                        '--outdir', output, name], cwd=directory, env=env, check=True)
    with ZipFile(output / 'article-source.zip', 'x', compression=ZIP_DEFLATED) as archive:
        for path in sorted(flat.iterdir()):
            archive.write(path, path.name)
    (output / 'supplement.pdf').rename(output / 'ESM_1.pdf')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest='operation', required=True)
    for name in ('fetch', 'verify', 'build'):
        cmd = commands.add_parser(name)
        cmd.add_argument('tools', type=Path, help='tool directory (must be new for fetch)')
        if name == 'build':
            cmd.add_argument('source', type=Path, help='tree containing paper/ with both manuscripts and regenerated displays')
            cmd.add_argument('output', type=Path, help='new output directory')
    args = parser.parse_args()
    files = members()
    tools = args.tools.absolute()
    if args.operation == 'fetch':
        fetch(tools, files)
    verify(tools, files)
    if args.operation == 'build':
        build(tools, args.source, args.output.absolute())


if __name__ == '__main__':
    main()
