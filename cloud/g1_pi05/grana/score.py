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

"""Rebuild native-frame G1 imitation weights with the frozen physical Grana head."""

import argparse
import hashlib
import json
import os
import tempfile
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
from PIL import Image

VIEWS = {"top": "cam_left_high", "left": "cam_left_wrist", "right": "cam_right_wrist"}
STAGES = [
    "Secure the zip tie locking head with the left gripper.",
    "Thread the tip through the lock with the right gripper and keep it engaged.",
    "Place the threaded zip tie in the destination box and release it.",
]
CHECKPOINT = "68fba385f24452c8dadce5fcc1077a3c08b9c4c9f2f8a7c3b6c2a1abefcd2b64"
DEMO = "20260826_0908_merged_delete14"
TASK = "Fasten the zip tie and place it in the destination box."


def read_jsonl(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


def provenance(data, labels):
    files = [labels / "episodes.jsonl", labels / "reviewed_test_attempts.json"]
    for d in sorted(data.iterdir()):
        if (d / "meta/info.json").is_file():
            files.extend([d / "meta/info.json", d / "meta/episodes.jsonl"])
    return {
        "checkpoint_sha256": CHECKPOINT,
        "rule": "g1_s2_native30_v1",
        "source": str(data.resolve()),
        "metadata_sha256": {
            str(
                p.relative_to(p.parents[2]) if p.parent.name == "meta" else p.name
            ): hashlib.sha256(p.read_bytes()).hexdigest()
            for p in files
        },
    }


def check_provenance(output, expected):
    output.mkdir(parents=True, exist_ok=True)
    marker = output / "provenance.json"
    if not marker.exists():
        if next(output.glob("*/episode_*.parquet"), None) is not None:
            raise ValueError("Existing labels have no provenance record")
        with tempfile.NamedTemporaryFile(mode="w", dir=output) as tmp:
            json.dump(expected, tmp, sort_keys=True)
            tmp.flush()
            try:
                os.link(tmp.name, marker)
            except FileExistsError:
                pass
    if json.loads(marker.read_text()) != expected:
        raise ValueError(
            "Use a new output directory for a different dataset, model or rule"
        )


def control_source(meta, n, demo):
    control = np.full(n, "human" if demo else "unknown", dtype="U7")
    for field, value in (
        ("rl_intervals", "policy"),
        ("human_intervention_intervals", "human"),
    ):
        for item in meta.get(field, []):
            a, b = item["start_frame"], item["end_frame"]
            if not 0 <= a <= b <= n:
                raise ValueError(f"Invalid interval {a}:{b} for {n} frames")
            control[a:b] = value
    return control


def score_frames(predictor, paths, start, end, batch_size, cache):
    from grana.data.video_window import read_window
    from grana.inference.predictor import InferenceRequest

    scores = np.full(end - start + 1, np.nan, dtype=np.float32)
    cache.mkdir(exist_ok=True, parents=True)
    with ThreadPoolExecutor(3) as pool:
        for first in range(start, end + 1, 96):
            stop = min(first + 96, end + 1)
            part = cache / f"{first}-{stop}.npy"
            if part.exists():
                block = np.load(part, allow_pickle=False)
            else:
                ids = tuple(range(max(first - 21, 0), stop))
                decoded = {
                    v: pool.submit(read_window, path, ids, 30.0, 240, 320)
                    for v, path in paths.items()
                }
                images = {
                    v: {i: Image.fromarray(im) for i, im in fut.result().items()}
                    for v, fut in decoded.items()
                }
                block = []
                for lo in range(first, stop, batch_size):
                    requests = []
                    for i in range(lo, min(stop, lo + batch_size)):
                        slots = [max(0, i - lag * 3) for lag in reversed(range(8))]
                        requests.append(
                            InferenceRequest(
                                images={
                                    v: [images[v][j] for j in slots] for v in VIEWS
                                },
                                task=TASK,
                                stage_prompts=STAGES,
                                focus_stage=1,
                                prediction_frame="last",
                                frame_indices=slots,
                            )
                        )
                    preds = predictor.predict_batch(
                        requests, roles=("B",), batch_size=batch_size
                    )
                    block.extend(p["progress"]["B"]["poi_score"] for p in preds)
                block = np.asarray(block, dtype=np.float32)
                tmp = part.with_suffix(".tmp")
                with tmp.open("wb") as f:
                    np.save(f, block)
                tmp.replace(part)
            if block.shape != (stop - first,) or not np.all(
                np.isfinite(block) & (block >= 0) & (block <= 1)
            ):
                raise ValueError(f"Invalid progress in {part}")
            scores[first - start : stop - start] = block
    return scores


def make_table(r, meta, control, scores, reviews):
    n = r["length"]
    weight = np.ones(n, dtype=np.float32)
    reason = np.full(n, "outside_or_unknown", dtype="U32")
    progress = np.full(n, np.nan, dtype=np.float32)
    delta = progress.copy()
    if scores is not None:
        a, end = r["s1"], min(r["clock_end"], n - 1)
        progress[a : end + 1] = scores
        delta[a:end] = np.diff(scores)
        human, policy = control == "human", control == "policy"
        eligible = np.isfinite(delta) & (human | policy)
        low = delta < np.where(human, -0.0013, -0.002)
        high = delta > np.where(human, 0.0035, 0.005)
        weight[eligible & ~high] = 0.5
        reason[eligible & high] = "positive_progress"
        reason[eligible & ~high] = "moderate_or_unconfirmed"
        for review in reviews:
            if not review["success"] and review["status"] == "reviewed_final":
                mask = np.zeros(n, dtype=bool)
                mask[review["start"] : review["end"]] = True
                zero = mask & eligible & low
                weight[zero], reason[zero] = 0.0, "reviewed_failed_attempt"
        for iv in meta.get("human_intervention_intervals", []):
            if r["physical"] and iv["start_frame"] <= r["stable"] < iv["end_frame"] + 1:
                ix = slice(max(a, iv["start_frame"]), min(end, iv["end_frame"]))
                weight[ix], reason[ix] = 1.0, "successful_human_correction"
    return pa.table(
        {
            "episode_index": np.full(n, r["episode"], dtype=np.int32),
            "frame_index": np.arange(n, dtype=np.int32),
            "control": control.tolist(),
            "weight": weight,
            "reason": reason.tolist(),
            "progress": pa.array(progress, mask=~np.isfinite(progress)),
            "delta": pa.array(delta, mask=~np.isfinite(delta)),
        }
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for key in ["data", "labels", "checkpoint", "output"]:
        p.add_argument(key, type=Path)
    p.add_argument("--shard", type=int, default=0)
    p.add_argument("--shards", type=int, default=1)
    p.add_argument("--batch-size", type=int, default=4)
    p.add_argument("--ids", nargs="+")
    args = p.parse_args()
    if (
        hashlib.sha256(
            (args.checkpoint / "weights.safetensors").read_bytes()
        ).hexdigest()
        != CHECKPOINT
    ):
        raise ValueError("Unexpected Grana checkpoint")
    check_provenance(args.output, provenance(args.data, args.labels))
    rows = read_jsonl(args.labels / "episodes.jsonl")
    reviews = defaultdict(list)
    for item in json.loads((args.labels / "reviewed_test_attempts.json").read_text()):
        reviews[item["id"]].append(item)
    predictor = None
    sources = {}
    for seq, r in enumerate(rows):
        if (args.ids and r["id"] not in args.ids) or seq % args.shards != args.shard:
            continue
        d = args.data / r["source"]
        if d not in sources:
            sources[d] = (
                json.loads((d / "meta/info.json").read_text()),
                {e["episode_index"]: e for e in read_jsonl(d / "meta/episodes.jsonl")},
            )
        info, episodes = sources[d]
        dest = args.output / r["source"] / f"episode_{r['episode']:06}.parquet"
        if dest.exists():
            continue
        meta = episodes[r["episode"]]
        n = r["length"]
        if meta["length"] != n or info["fps"] != 30:
            raise ValueError(f"Clock/length mismatch for {r['id']}")
        control = control_source(meta, n, r["source"] == DEMO)
        scores = None
        if r["physical"] is not None:
            a, b = r["s1"], min(r["clock_end"], n - 1)
            if not 0 <= a < b < n:
                raise ValueError(f"Invalid S2 interval for {r['id']}")
            if predictor is None:
                from grana.inference.predictor import GranaPredictor

                predictor = GranaPredictor(args.checkpoint, device="cuda:0")
            ep = r["episode"]
            paths = {
                v: d
                / info["video_path"].format(
                    episode_index=ep,
                    episode_chunk=ep // info["chunks_size"],
                    video_key="observation.images." + key,
                )
                for v, key in VIEWS.items()
            }
            scores = score_frames(
                predictor,
                paths,
                a,
                b,
                args.batch_size,
                args.output / ".scores" / r["id"],
            )
        table = make_table(r, meta, control, scores, reviews[r["id"]])
        dest.parent.mkdir(parents=True, exist_ok=True)
        tmp = dest.with_suffix(".partial")
        pq.write_table(table, tmp, compression="zstd")
        tmp.replace(dest)
        print(
            f"{r['id']} frames={n} weighted={sum(table['weight'].to_numpy() < 1)}",
            flush=True,
        )


if __name__ == "__main__":
    main()
