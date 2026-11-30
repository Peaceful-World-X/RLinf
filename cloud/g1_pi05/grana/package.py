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

"""Package G1 LeRobot data and Grana weights into a self-contained policy release."""

import argparse
import hashlib
import json
import shutil
import subprocess
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
from score import CHECKPOINT, DEMO, check_provenance, provenance, read_jsonl

SMOKE_TRAIN = {DEMO: 582, "zd_89_261027": 1, "zd_105_261111": 22, "zd_50_261120": 1}


def save(path, obj):
    path.write_text(json.dumps(obj, sort_keys=True, indent=2) + "\n")


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def package(args):
    check_provenance(args.scores, provenance(args.data, args.labels))
    root = args.work / "payload"
    root.mkdir(parents=True, exist_ok=False)
    rows = read_jsonl(args.labels / "episodes.jsonl")
    reports = []
    split = {}
    specs = []
    for d in sorted(args.data.iterdir()):
        if not (d / "meta/info.json").is_file():
            continue
        records = sorted(
            (r for r in rows if r["source"] == d.name), key=lambda r: r["episode"]
        )
        info = json.loads((d / "meta/info.json").read_text())
        episodes = read_jsonl(d / "meta/episodes.jsonl")
        if [r["episode"] for r in records] != list(range(info["total_episodes"])):
            raise ValueError(f"Missing or duplicate episodes in {d}")
        out = root / "datasets" / d.name
        meta = out / "meta"
        meta.mkdir(parents=True)
        intervals = {}
        for record in records:
            ep = record["episode"]
            if record["physical"] is not None:
                intervals[ep] = [
                    record["s1"],
                    min(record["clock_end"] + 1, record["length"]),
                ]
        if args.smoke:
            train = next(
                r
                for r in records
                if r["episode"] == SMOKE_TRAIN[d.name] and r["split"] == "train"
            )
            val = min(
                (r for r in records if r["split"] == "val" and r["physical"] is None),
                key=lambda r: r["length"],
            )
            records = [val, train]
        else:
            for k in ("data", "videos"):
                (out / k).symlink_to((d / k).resolve(), target_is_directory=True)
        spec = {
            "path": str(out.relative_to(root)),
            "type": "sft" if d.name == DEMO else "rollout",
            "weight": 3 if d.name == DEMO else 1,
        }
        partitions = {"train": [], "val": [], "test": []}
        stage_ranges = {}
        episode_map = {}
        tables = []
        tally = defaultdict(Counter)
        reasons = defaultdict(Counter)
        controls = defaultdict(Counter)
        eligible = Counter()
        frame_count = 0
        for i, r in enumerate(records):
            ep, n = r["episode"], r["length"]
            eid = i if args.smoke else ep
            if n != episodes[ep]["length"] or ep != episodes[ep]["episode_index"]:
                raise ValueError(f"Frame count mismatch at {d}/{ep}")
            raw = {"episode_index": ep, "episode_chunk": ep // info["chunks_size"]}
            file = d / info["data_path"].format(**raw)
            side = args.scores / d.name / f"episode_{ep:06}.parquet"
            if args.smoke and not side.exists() and r["physical"] is None:
                from score import control_source, make_table

                tab = make_table(
                    r,
                    episodes[ep],
                    control_source(episodes[ep], n, d.name == DEMO),
                    None,
                    [],
                )
            else:
                tab = pq.read_table(side)
            keys = pq.read_table(file, columns=["frame_index", "episode_index"])
            for key in keys.column_names:
                if not np.array_equal(keys[key].to_numpy(), tab[key].to_numpy()):
                    raise ValueError(f"{d}/{ep}: {key} differs")
            if not np.array_equal(
                tab["frame_index"].to_numpy(), np.arange(n)
            ) or not np.all(tab["episode_index"].to_numpy() == ep):
                raise ValueError(f"Unaligned frames: {d}/{ep}")
            w = tab["weight"].to_numpy()
            if not np.isin(w, [0, 0.5, 1]).all():
                raise ValueError(f"Invalid weight: {d}/{ep}")
            partitions[r["split"]].append(eid)
            episode_map[eid] = ep
            if ep in intervals:
                stage_ranges[eid] = intervals[ep]
            tally[r["split"]].update(
                {str(v): int((w == v).sum()) for v in (0.0, 0.5, 1.0)}
            )
            reasons[r["split"]].update(tab["reason"].to_pylist())
            controls[r["split"]].update(tab["control"].to_pylist())
            eligible[r["split"]] += n - tab["delta"].null_count
            if args.smoke:

                def replace_column(t, name, vals):
                    idx = t.schema.get_field_index(name)
                    return t.set_column(
                        idx,
                        t.schema.field(idx),
                        pa.array(vals, type=t.schema.field(idx).type),
                    )

                tab = replace_column(tab, "episode_index", np.full(n, eid))
                new = {"episode_index": eid, "episode_chunk": 0}
                target = out / info["data_path"].format(**new)
                target.parent.mkdir(exist_ok=True, parents=True)
                sample = replace_column(
                    pq.read_table(file), "episode_index", np.full(n, eid)
                )
                pq.write_table(
                    replace_column(
                        sample, "index", np.arange(frame_count, frame_count + n)
                    ),
                    target,
                )
                for cam, feat in info["features"].items():
                    if feat["dtype"] == "video":
                        target = out / info["video_path"].format(**new, video_key=cam)
                        target.parent.mkdir(exist_ok=True, parents=True)
                        target.symlink_to(
                            (
                                d / info["video_path"].format(**raw, video_key=cam)
                            ).resolve()
                        )
            frame_count += n
            tables.append(tab)
        for name in ("stats.json", "tasks.jsonl"):
            shutil.copy2(d / "meta" / name, meta / name)
        for name in ("episodes.jsonl", "episodes_stats.jsonl"):
            if args.smoke:
                byid = {r["episode_index"]: r for r in read_jsonl(d / "meta" / name)}
                (meta / name).write_text(
                    "".join(
                        json.dumps(dict(byid[ep], episode_index=i)) + "\n"
                        for i, ep in episode_map.items()
                    )
                )
            else:
                shutil.copy2(d / "meta" / name, meta / name)
        if args.smoke:
            info.update(
                total_frames=frame_count,
                total_episodes=len(records),
                total_chunks=1,
                total_videos=3 * len(records),
                splits={"train": f"0:{len(records)}"},
            )
        save(meta / "info.json", info)
        pq.write_table(
            pa.concat_tables(tables), meta / "grana_s2.parquet", compression="zstd"
        )
        save(meta / "grana_s2_intervals.json", stage_ranges)
        split[d.name] = partitions
        spec["episodes"] = partitions["train"]
        specs.append(spec)
        reports.append(
            {
                "source": d.name,
                "episodes": len(records),
                "weights": tally,
                "reason_counts": reasons,
                "control_counts": controls,
                "scored_transitions": eligible,
                "frames": frame_count,
                "sidecar_sha256": sha(meta / "grana_s2.parquet"),
            }
        )
    train, val, test = [
        sum(len(s[k]) for s in split.values()) for k in ("train", "val", "test")
    ]
    if len(specs) != 4 or (not args.smoke and (train, val, test) != (1537, 192, 192)):
        raise ValueError(f"Unexpected split sizes: {train}, {val}, {test}")
    save(root / "datasets.json", specs)
    save(root / "episode_split.json", {"sources": split})
    shutil.copy2(args.norm, root / "norm_stats.json")
    report = {
        "tag": "grana_g1_s2_wbc",
        "smoke": args.smoke,
        "checkpoint_sha256": CHECKPOINT,
        "fps": 30,
        "thresholds": {"human": [0.0035, -0.0013], "policy": [0.005, -0.002]},
        "frame_history": [-21, -18, -15, -12, -9, -6, -3, 0],
        "rule_sha256": sha(Path(__file__).with_name("score.py")),
        "labels_sha256": sha(args.labels / "episodes.jsonl"),
        "reviewed_attempts_sha256": sha(args.labels / "reviewed_test_attempts.json"),
        "splits": [train, val, test],
        "sources": reports,
    }
    save(root / "grana_report.json", report)
    path = args.work / "train.tar"
    subprocess.run(
        [
            "tar",
            "--sort=name",
            "--dereference",
            "--hard-dereference",
            "--owner=0",
            "--group=0",
            "--mtime=@0",
            "-cf",
            str(path.resolve()),
            "-C",
            str(root),
            *sorted(p.name for p in root.iterdir()),
        ],
        check=True,
    )
    save(
        args.work / "identity.json", {"sha256": sha(path), "bytes": path.stat().st_size}
    )
    print(json.dumps(report), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ["data", "labels", "scores", "norm", "work"]:
        p.add_argument(key, type=Path)
    p.add_argument("--smoke", action="store_true")
    package(p.parse_args())
