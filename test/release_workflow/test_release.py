# SPDX-License-Identifier: MIT
"""Offline tests. Never contact GitHub or a package registry."""
import io
import json
import os
import tarfile
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from scripts import publish_wheel, release_assets


VERSION = Path("VERSION_NUMBER").read_text().strip()


class ReleaseTest(unittest.TestCase):
    def setUp(self):
        self.directory = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.enterContext(patch.dict(os.environ, GITHUB_REPOSITORY="example/project", GITHUB_SHA="build",
                                     GITHUB_REF=f"refs/tags/{VERSION}", TAG=VERSION, RELEASE_ID="1"))
        self.files = {"sdk.tar.gz": "a" * 64, "sdk.tar.gz.sha256": "b" * 64}
        self.release = dict(draft=False, immutable=False, assets=[], tag_name=VERSION, upload_url="fixture{?name}")
        self.api = self.enterContext(patch.object(release_assets, "api", side_effect=self.github))
        self.uploaded = []

    def asset(self, name):
        return dict(name=name, state="uploaded", digest="sha256:" + self.files[name])

    def github(self, *args):
        if args[0] == "repos/example/project/releases/1":
            return self.release
        if args[:2] == ("--method", "GET"):
            self.assertIn(f"sha=refs/tags/{VERSION}", args)
            return [{"sha": "build"}]
        self.assertEqual(args[:2], ("--method", "POST"))
        name = Path(args[-1]).name
        self.assertEqual(args[2], f"fixture?name={name}")
        self.uploaded.append(name)
        self.release["assets"].append(self.asset(name))
        return self.asset(name)

    def test_resume_and_recheck(self):
        self.release["assets"].append(self.asset("sdk.tar.gz"))
        release_assets.attach(self.directory, self.files)
        self.assertEqual(self.uploaded, ["sdk.tar.gz.sha256"])
        self.release["immutable"] = True
        release_assets.attach(self.directory, self.files)
        self.assertEqual(self.uploaded, ["sdk.tar.gz.sha256"])

    def test_incomplete_after_upload(self):
        self.api.side_effect = [[{"sha": "build"}], self.release, *map(self.asset, self.files),
                                [{"sha": "build"}], self.release]
        with self.assertRaisesRegex(ValueError, "Incomplete"):
            release_assets.attach(self.directory, self.files)

    def test_conflict_before_first_upload(self):
        for change in ({"digest": None}, {"digest": "sha256:wrong"}, {"state": "starter"}, {"name": "extra"}):
            with self.subTest(change=change), self.assertRaises(ValueError):
                self.release["assets"] = [self.asset("sdk.tar.gz.sha256") | change]
                release_assets.attach(self.directory, self.files)
        self.assertFalse(self.uploaded)

    def test_immutable_draft_or_moved_tag(self):
        for change in ({"immutable": True}, {"draft": True}, {"tag_name": "other"}):
            with patch.dict(self.release, change), self.assertRaises(ValueError):
                release_assets.attach(self.directory, self.files)
        with patch.dict(os.environ, TAG="other", GITHUB_REF="refs/tags/other"), self.assertRaises(ValueError):
            release_assets.attach(self.directory, self.files)
        with patch.dict(os.environ, GITHUB_SHA="other"), self.assertRaises(ValueError):
            release_assets.attach(self.directory, self.files)
        self.assertFalse(self.uploaded)

    def test_manifest_and_checksum(self):
        for arch in release_assets.PLATFORMS:
            sdk = f"spacemit-ort.{arch}.{VERSION}"
            archive = self.directory / f"{sdk}.tar.gz"
            checksum = self.directory / f"{archive.name}.sha256"
            for field in ("arch", "version", "git_commit_id", None):
                identity = dict(arch=arch, version=VERSION, git_commit_id="build")
                if field:
                    identity[field] = "other"
                with tarfile.open(archive, "w:gz") as bundle:
                    for name in ("manifest.json", "lib/libonnxruntime.so", "lib/libonnxruntime_ep_spacemit.so",
                                 "LICENSE", "THIRD-PARTY-NOTICES.md", "LICENSES/Apache-2.0.txt", "LICENSES/BSL-1.0.txt",
                                 "LICENSES/MIT.txt", "LICENSES/onnxruntime/LICENSE", "LICENSES/onnxruntime/ThirdPartyNotices.txt"):
                        member = tarfile.TarInfo(f"{sdk}/{name}")
                        content = json.dumps(identity).encode() if name == "manifest.json" else b"fixture"
                        member.size = len(content)
                        bundle.addfile(member, io.BytesIO(content))
                checksum.write_text(f"{release_assets.sha256(archive)}  {archive.name}\n")
                if field:
                    with self.subTest(arch=arch, field=field), self.assertRaisesRegex(ValueError, "Unexpected"):
                        release_assets.verify_sdk(self.directory, arch, VERSION, "build")
                else:
                    self.assertEqual(len(release_assets.verify_sdk(self.directory, arch, VERSION, "build")), 2)
                    archive.write_bytes(b"corrupt")
                    with self.assertRaisesRegex(ValueError, "checksum"):
                        release_assets.verify_sdk(self.directory, arch, VERSION, "build")

    def test_wheel_project_and_digest(self):
        wheel = self.directory / "test.whl"
        wheel.write_bytes(b"wheel")
        index = publish_wheel.ProjectIndex(wheel)
        link = f"{publish_wheel.REGISTRY}/files/{index.digest}/{wheel.name}#sha256={index.digest}"
        index.feed(f'<a href="{link.replace("test.whl", "other.whl")}">other</a>')
        self.assertFalse(index.found)
        index.feed(f'<a href="{link}">wheel</a>')
        self.assertTrue(index.found)
        for bad in (link.replace(index.digest, "wrong"), link.split("#")[0], link.replace("/33/", "/34/")):
            with self.assertRaises(ValueError):
                publish_wheel.ProjectIndex(wheel).feed(f'<a href="{bad}">wheel</a>')
