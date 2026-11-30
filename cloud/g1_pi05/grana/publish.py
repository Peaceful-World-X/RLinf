# Copyright 2026 The RLinf Authors.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     https://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Publish a complete Grana release and fully read it back before pinning it."""

import argparse
import json
import os
import re
import shutil
import subprocess
import sys
import tarfile
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from assets_io import ROOT, oss, save_json, sha, verified_get


def publish_file(path, uri, temp, *, expected_sha=None):
    obj = {
        "uri": uri,
        "bytes": path.stat().st_size,
        "sha256": expected_sha or sha(path),
    }
    oss("cp", path, uri, "-u", "--parallel", "12")
    verified_get(obj, temp / path.name)
    return obj


def audit(archive, ffmpeg):
    with tarfile.open(archive) as tf:
        members = tf.getmembers()
        names = {m.name for m in members}
        if len(names) != len(members) or any(
            Path(m.name).is_absolute()
            or ".." in Path(m.name).parts
            or not (m.isfile() or m.isdir())
            for m in members
        ):
            raise ValueError("Invalid release tar")
        report = json.load(tf.extractfile("grana_report.json"))
        if report["smoke"] or report["splits"] != [1537, 192, 192]:
            raise ValueError("Expected full G1 policy release")
        videos = [m.name for m in members if m.name.endswith(".mp4")]
        if (
            len(videos) != 5763
            or sum(s["frames"] for s in report["sources"]) != 1425148
        ):
            raise ValueError("Incomplete G1 frame or camera inventory")
        for s in report["sources"]:
            prefix = f"datasets/{s['source']}/"
            import hashlib

            with tf.extractfile(prefix + "meta/grana_s2.parquet") as fp:
                digest = hashlib.sha256(fp.read()).hexdigest()
            if digest != s["sidecar_sha256"]:
                raise ValueError(f"Sidecar digest differs for {prefix}")
            for suffix in ["cam_left_high", "cam_left_wrist", "cam_right_wrist"]:
                name = next(
                    n
                    for n in videos
                    if n.startswith(prefix)
                    and n.endswith(suffix + "/episode_000000.mp4")
                )
                with tempfile.NamedTemporaryFile(suffix=".mp4") as f:
                    shutil.copyfileobj(tf.extractfile(name), f)
                    f.flush()
                    subprocess.run(
                        [
                            ffmpeg,
                            "-v",
                            "error",
                            "-xerror",
                            "-threads",
                            "1",
                            "-i",
                            f.name,
                            "-f",
                            "null",
                            "-",
                        ],
                        check=True,
                    )
        return report


def publish_metadata(checkpoint, manifest, tmp, data, report):
    """Pin model assets and publish the verified dataset manifest as the final object."""
    if sha(checkpoint / "weights.safetensors") != report["checkpoint_sha256"]:
        raise ValueError("Frozen checkpoint differs from the audited dataset")
    prefix = data["uri"].rsplit("/", 1)[0]
    spec = json.loads(
        (Path(__file__).resolve().parents[1] / "assets/recap_g1_v4000.json").read_text()
    )
    model_uri = f"{ROOT}/models/grana_g1_s2/{report['checkpoint_sha256']}"
    model = {
        name: publish_file(checkpoint / name, model_uri + "/" + name, tmp)
        for name in ["weights.safetensors", "metadata.json"]
    }
    assets = {
        k: v
        for k, v in spec["objects"].items()
        if k
        in {
            "base_provenance",
            "runtime",
            "runtime_lock",
            "tokenizer",
            "ossutil",
            "pi05_norm",
        }
        or k.startswith("pi05/")
    }
    result = {
        "schema": 2,
        "release": "g1-grana-s2-" + data["sha256"][:16],
        "dataset": data,
        "objects": assets,
        "prelabelled_tag": report["tag"],
        "physical_model": model,
        "backbone": {
            "repo": "Qwen/Qwen3.5-0.8B",
            "revision": "2fc06364715b967f1860aea9cf38778875588b17",
        },
        "original_policy_checkpoint": spec["original_policy_checkpoint"],
        "training": {
            "policy_steps": 10000,
            "global_batch": 256,
            "micro_batch": 2,
            "source_weights": [3, 1, 1, 1],
            "splits": report["splits"],
        },
        "sources": report["sources"],
        "thresholds": report["thresholds"],
    }
    local = tmp / "release.json"
    save_json(local, result)
    oss("cp", local, prefix + "/release.json", "-f")
    fetched = tmp / "published.json"
    oss("cp", prefix + "/release.json", fetched)
    if sha(local) != sha(fetched):
        raise ValueError("Published release manifest differs")
    save_json(manifest, result)
    print(json.dumps(data), flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("archive", type=Path)
    p.add_argument("checkpoint", type=Path)
    p.add_argument("manifest", type=Path)
    p.add_argument("--ffmpeg", default="ffmpeg")
    p.add_argument(
        "--retain-readback",
        type=Path,
        help="Keep the verified OSS archive for downstream QA",
    )
    p.add_argument(
        "--from-identity",
        action="store_true",
        help="Read the already uploaded train.tar using the supplied package identity.json",
    )
    a = p.parse_args()
    identity = (
        json.loads(a.archive.read_text())
        if a.from_identity
        else {
            "sha256": sha(a.archive),
            "bytes": a.archive.stat().st_size,
        }
    )
    digest = identity["sha256"]
    if (
        not re.fullmatch(r"[a-f0-9]{64}", digest)
        or not isinstance(identity["bytes"], int)
        or identity["bytes"] <= 0
    ):
        raise ValueError("Invalid archive identity")
    prefix = f"{ROOT}/datasets/grana_g1_s2_wbc/{digest}"
    with tempfile.TemporaryDirectory(dir=a.archive.parent) as tmp:
        tmp = Path(tmp)
        uri = prefix + "/train.tar"
        restored = tmp / "train.tar"
        checkpoint_sha = sha(a.checkpoint / "weights.safetensors")
        if a.from_identity:
            data = {"sha256": digest, "bytes": identity["bytes"], "uri": uri}
            verified_get(data, restored)
        else:
            with tarfile.open(a.archive) as tf:
                report = json.load(tf.extractfile("grana_report.json"))
            if report["smoke"] or checkpoint_sha != report["checkpoint_sha256"]:
                raise ValueError("Dataset version or frozen checkpoint mismatch")
            data = publish_file(a.archive, uri, tmp, expected_sha=digest)
            restored = tmp / a.archive.name
        report = audit(restored, a.ffmpeg)
        if checkpoint_sha != report["checkpoint_sha256"]:
            raise ValueError("Frozen checkpoint differs from the verified dataset")
        if a.retain_readback:
            if a.retain_readback.exists():
                if sha(a.retain_readback) != data["sha256"]:
                    raise ValueError("Retained archive has a different checksum")
            else:
                os.link(restored, a.retain_readback)
        publish_metadata(a.checkpoint, a.manifest, tmp, data, report)


if __name__ == "__main__":
    main()
