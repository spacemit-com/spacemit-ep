# SPDX-License-Identifier: MIT
"""Retry a GitLab PyPI publication only when the project lacks this wheel."""
import argparse
import json
import os
import subprocess
import sys
import tarfile
from email.parser import BytesParser
from html.parser import HTMLParser
from pathlib import Path
from urllib.parse import urljoin, urlsplit
from zipfile import ZipFile

from scripts.release_assets import confirm, sha256, verify_sdk

REGISTRY = "https://git.spacemit.com/api/v4/projects/33/packages/pypi"


def prepare(distribution):
    from packaging.utils import canonicalize_name
    from packaging.version import Version

    # The tag or release may have changed while waiting for environment approval.
    version = os.environ["VERSION"]
    digests = json.loads(os.environ["DIGESTS"])
    confirm(digests)
    local = verify_sdk(Path("."), "riscv64", version, os.environ["GITHUB_SHA"])
    if not local.items() <= digests.items():
        raise ValueError("Linux SDK differs from the attached archive")

    sdk = f"spacemit-ort.riscv64.{version}"
    stem = f"{distribution.replace('-', '_')}-{Version(version)}"
    wheel = Path(f"dist/{stem}-py3-none-linux_riscv64.whl")
    with tarfile.open(f"{sdk}.tar.gz") as archive:
        member = archive.getmember(f"{sdk}/python/{wheel.name}")
        if not member.isfile():
            raise ValueError(f"Expected a regular wheel file: {member.name}")
        wheel.parent.mkdir()
        wheel.write_bytes(archive.extractfile(member).read())
    with ZipFile(wheel) as package:
        metadata = BytesParser().parsebytes(package.read(f"{stem}.dist-info/METADATA"))
        if canonicalize_name(metadata["Name"]) != distribution or Version(metadata["Version"]) != Version(version):
            raise ValueError(f"Unexpected distribution or version in {wheel.name}")


class ProjectIndex(HTMLParser):
    def __init__(self, wheel):
        super().__init__()
        self.filename = wheel.name
        self.digest = sha256(wheel)
        self.found = False

    def handle_starttag(self, tag, attrs):
        if tag != "a":
            return
        link = urlsplit(urljoin(REGISTRY + "/", dict(attrs).get("href", "")))
        if link.path.split("/")[-1] != self.filename:
            return
        if link.geturl() != f"{REGISTRY}/files/{self.digest}/{self.filename}#sha256={self.digest}":
            raise ValueError(f"Conflicting or unverifiable wheel: {self.filename}")
        self.found = True


def publish(wheel, distribution):
    import requests

    auth = (os.environ["TWINE_USERNAME"], os.environ["TWINE_PASSWORD"])
    response = requests.get(f"{REGISTRY}/simple/{distribution}", auth=auth, timeout=30, allow_redirects=False)
    if response.status_code == 200:
        index = ProjectIndex(wheel)
        index.feed(response.text)
        if index.found:
            print(f"Already published with matching SHA-256: {wheel.name}")
            return
    elif response.status_code != 404:
        raise RuntimeError(f"Unexpected project index status: {response.status_code}")
    subprocess.run([sys.executable, "-m", "twine", "upload", "--non-interactive",
                    "--repository-url", REGISTRY, str(wheel)], check=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--prepare", action="store_true")
    mode.add_argument("--upload", type=Path)
    args = parser.parse_args()
    if args.prepare:
        prepare(os.environ["DISTRIBUTION"])
    else:
        publish(args.upload, os.environ["DISTRIBUTION"])
