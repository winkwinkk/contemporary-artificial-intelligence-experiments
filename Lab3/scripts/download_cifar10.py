"""使用已校验且支持断点续传的 HTTP Range 请求下载官方 CIFAR-10。"""
import hashlib
import shutil
import subprocess
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
URL = 'https://www.cs.toronto.edu/~kriz/cifar-10-python.tar.gz'
SIZE = 170498071
MD5 = 'c58f30108f718f92721af3b95e74349a'


def main():
    directory = ROOT / 'data' / 'download_parts'
    directory.mkdir(parents=True, exist_ok=True)
    count = 16
    chunk = (SIZE + count - 1) // count

    def download(i):
        start, end = i * chunk, min((i + 1) * chunk, SIZE) - 1
        part = directory / f'{i:02d}.part'
        if not part.exists() or part.stat().st_size != end - start + 1:
            subprocess.run(['curl.exe', '--silent', '--show-error', '--fail',
                            '--location', '--retry', '3', '--retry-all-errors', '--connect-timeout', '30',
                            '--max-time', '600', '--range', f'{start}-{end}',
                            '--output', str(part), URL], check=True)
        if part.stat().st_size != end - start + 1:
            raise RuntimeError(f'Unexpected range length: {part}')
        return i

    with ThreadPoolExecutor(max_workers=8) as pool:
        for job in as_completed([pool.submit(download, i) for i in range(count)]):
            print(f'Completed part {job.result() + 1}/{count}', flush=True)
    temporary = ROOT / 'data' / 'cifar-10-python.verified.tmp'
    with temporary.open('wb') as output:
        for i in range(count):
            with (directory / f'{i:02d}.part').open('rb') as source:
                shutil.copyfileobj(source, output)
    digest = hashlib.md5()
    with temporary.open('rb') as source:
        for block in iter(lambda: source.read(1024 * 1024), b''):
            digest.update(block)
    if digest.hexdigest() != MD5:
        raise RuntimeError('Official MD5 mismatch; refusing to use download')
    temporary.replace(ROOT / 'data' / 'cifar-10-python.tar.gz')
    for i in range(count):
        (directory / f'{i:02d}.part').unlink()
    directory.rmdir()
    print(f'Official archive verified: {MD5}', flush=True)


if __name__ == '__main__':
    main()
