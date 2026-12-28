# SPDX-License-Identifier: MIT
"""Verify release SDKs and resume uploads to the original GitHub release."""
import argparse
import hashlib
import json
import os
import subprocess
import tarfile
from pathlib import Path

PLATFORMS = ("x86_64", "riscv64", "riscv64.ohos")


def sha256(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def verify_sdk(directory, arch, version, commit):
    sdk = f"spacemit-ort.{arch}.{version}"
    archive = directory / f"{sdk}.tar.gz"
    checksum = directory / f"{archive.name}.sha256"
    digest = sha256(archive)
    if checksum.read_bytes() != f"{digest}  {archive.name}\n".encode():
        raise ValueError(f"Invalid checksum for {archive.name}")
    with tarfile.open(archive) as bundle:
        member = bundle.getmember(f"{sdk}/manifest.json")
        if not member.isfile():
            raise ValueError(f"Invalid manifest in {archive.name}")
        manifest = json.load(bundle.extractfile(member))
        if (manifest["arch"], manifest["version"], manifest["git_commit_id"]) != (arch, version, commit):
            raise ValueError(f"Unexpected platform, version or commit in {archive.name}")
        for name in ("lib/libonnxruntime.so", "lib/libonnxruntime_ep_spacemit.so"):
            bundle.getmember(f"{sdk}/{name}")
        for name in ("LICENSE", "THIRD-PARTY-NOTICES.md", "LICENSES/Apache-2.0.txt", "LICENSES/BSL-1.0.txt",
                     "LICENSES/MIT.txt", "LICENSES/onnxruntime/LICENSE", "LICENSES/onnxruntime/ThirdPartyNotices.txt"):
            notice = bundle.getmember(f"{sdk}/{name}")
            if not notice.isfile() or not notice.size:
                raise ValueError(f"Invalid {name} in {archive.name}")
    return {archive.name: digest, checksum.name: sha256(checksum)}


def api(*args):
    return json.loads(subprocess.check_output(["gh", "api", *args]))


def release_state(expected):
    env = os.environ
    repo = f"repos/{env['GITHUB_REPOSITORY']}"
    tag = env["TAG"]
    if tag != Path("VERSION_NUMBER").read_text().strip() or env["GITHUB_REF"] != f"refs/tags/{tag}":
        raise ValueError("Release tag must match VERSION_NUMBER")
    commits = api("--method", "GET", f"{repo}/commits", "-f", f"sha={env['GITHUB_REF']}", "-F", "per_page=1")
    if commits[0]["sha"] != env["GITHUB_SHA"]:
        raise ValueError("Release tag no longer points to the build commit")
    endpoint = f"{repo}/releases/{env['RELEASE_ID']}"
    release = api(endpoint)
    if release["tag_name"] != tag or release["draft"]:
        raise ValueError("Expected the original published release")

    missing = set(expected)
    # Six expected names fit in one page. Any seventh asset is a conflict.
    for asset in release["assets"]:
        name = asset["name"]
        if (name not in missing or asset["state"] != "uploaded"
                or asset.get("digest") != f"sha256:{expected[name]}"):
            raise ValueError(f"Unexpected or conflicting release asset: {name}")
        missing.remove(name)
    return release, missing


def confirm(expected):
    _, missing = release_state(expected)
    if missing:
        raise ValueError(f"Incomplete release: {sorted(missing)}")


def attach(directory, expected):
    release, missing = release_state(expected)
    if not missing:
        return
    if release.get("immutable") is not False:
        raise ValueError("Cannot add files to an immutable or unverified release")
    url = release["upload_url"].split("{")[0]
    for name in sorted(missing):
        result = api("--method", "POST", f"{url}?name={name}", "-H", "Content-Type: application/octet-stream",
                     "--input", str(directory / name))
        if result["name"] != name or result["state"] != "uploaded" or result.get("digest") != f"sha256:{expected[name]}":
            raise ValueError(f"Upload verification failed: {name}")
    confirm(expected)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--verify", choices=PLATFORMS)
    mode.add_argument("--attach", action="store_true")
    args = parser.parse_args()
    directory = args.directory
    version = Path("VERSION_NUMBER").read_text().strip()
    if args.verify:
        verify_sdk(directory, args.verify, version, os.environ["GITHUB_SHA"])
    else:
        if os.environ["GITHUB_EVENT_NAME"] != "release":
            raise ValueError("Only a release event may attach assets")
        digests = {}
        for platform in PLATFORMS:
            digests.update(verify_sdk(directory, platform, version, os.environ["GITHUB_SHA"]))
        attach(directory, digests)
        with open(os.environ["GITHUB_OUTPUT"], "a") as output:
            print(f"digests={json.dumps(digests)}", file=output)
