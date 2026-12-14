from collections import Counter
import json
from pathlib import Path
import sys

import pytest


sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import composition_ocat_data as ocat
from composition_pilot_data import write_rows


def test_pair_selection_prefers_common_draw_then_first_per_side(tmp_path):
    passing_by_pair = [((0, 2, 3), (1, 2, 3)), ((0, 2), (1, 3)), ((0,), ()), ((), ())]
    pairs, samples = [], {}
    for number, passing in enumerate(passing_by_pair):
        members = []
        for side, draws in enumerate(passing):
            key = f"prompt-{number}-{side}"
            image = tmp_path / key
            image.write_bytes(key.encode())
            members.append({"source": "round1", "prompt": {"id": key, "prompt": key}})
            samples[key] = {draw: {"id": f"{key}-d{draw}", "correct": draw in draws, "image": str(image)}
                            for draw in range(4)}
        pairs.append({"source_pair_id": str(number), "category": "position", "group_signature": str(number),
                      "members": members})
    selected, counts = ocat.select_pairs(pairs, {"round1": samples})
    assert [p["status"] for p in selected] == ["same_draw", "different_draw", "one_side_accepted", "neither_accepted"]
    assert [[m["selected"]["draw"] for m in p["members"]] for p in selected[:2]] == [[2, 2], [0, 1]]
    assert all(m["selected"] is None for p in selected[2:] for m in p["members"])
    assert all(m["selected"]["image_sha256"] == ocat.file_sha(Path(m["selected"]["image"]))
               for p in selected[:2] for m in p["members"])
    assert counts["position"]["both_accepted"] == 2


def test_training_schedule_keeps_pairs_adjacent_and_ids_unique():
    base = [{"image": f"real-{index}", "caption": str(index)} for index in range(ocat.TOTAL)]
    selections = []
    for category, size in ocat.MIN_VERIFIED.items():
        for index in range(size):
            source_id = f"{category}-{index}"
            members = []
            for side in range(2):
                key = f"{source_id}-{side}"
                members.append({"caption": key, "selected": {"candidate_id": key, "image": key, "image_sha256": key}})
            selections.append({"source_pair_id": source_id, "category": category, "status": "same_draw",
                               "members": members})
    rows, report = ocat.training_rows(base, selections)
    assert len(rows) == 51200
    assert report["synthetic_rows_by_category"] == {"position": 5120, "attribute_binding": 5120}
    pairs = Counter(row["pair_id"] for row in rows if "pair_id" in row)
    assert len(pairs) == 5120 and set(pairs.values()) == {2}
    assert [row for row in rows if "pair_id" not in row] == base[:40960]
    for index in range(0, len(rows), 4):
        micro = rows[index:index + 4]
        if index // 4 % 5 == 4:
            assert {r["category"] for r in micro} == ocat.MIN_VERIFIED.keys()
            for offset in (0, 2):
                a, b = micro[offset:offset + 2]
                assert a["pair_id"] == b["pair_id"]
                assert a["source_pair_id"] == b["source_pair_id"]
                assert a["image"] != b["image"]
        else:
            assert all("pair_id" not in r for r in micro)


def test_candidate_pool_checks_score_fingerprint_and_draw_metadata(tmp_path):
    prompt = {"id": "prompt-a", "category": "position", "prompt": "Show a cup above a spoon."}
    prompt_path = tmp_path / "prompts.jsonl"
    write_rows(prompt_path, [prompt])
    protocol = {"model": "9B", "draw_seeds": list(ocat.DRAW_SEEDS), "resolution": 512, "steps": 20, "cfg": 4.0,
                "prompt_sha256": ocat.file_sha(prompt_path)}
    (tmp_path / "candidate_protocol.json").write_text(json.dumps(protocol))
    candidates = [dict(prompt, prompt_id=prompt["id"], id=f"{prompt['id']}-d{draw}", draw=draw, seed=seed)
                  for draw, seed in enumerate(ocat.DRAW_SEEDS)]
    candidate_path, meta_path = (tmp_path / name for name in ("candidates.jsonl", "candidate_prompts.jsonl"))
    write_rows(candidate_path, candidates)
    write_rows(meta_path, [dict(prompt, id=row["id"]) for row in candidates])
    scores = {"results": [{"id": row["id"], "category": row["category"], "correct": row["draw"] == 2}
                          for row in candidates],
              "provenance": {"counting_policy": "target_only_v2", "image_index_sha256": ocat.file_sha(candidate_path),
                             "prompt_sha256": ocat.file_sha(meta_path)}}
    score_path = tmp_path / "scores.json"
    score_path.write_text(json.dumps(scores))
    draws, report = ocat.candidate_pool(tmp_path, [prompt], protocol["prompt_sha256"], "9B")
    assert [i for i, row in draws[prompt["id"]].items() if row["correct"]] == [2]
    assert report["accepted_candidates"] == 1

    candidates[0]["seed"] += 1
    candidate_path.write_bytes(ocat.encode_rows(candidates))
    with pytest.raises(ValueError, match="Scores do not match"):
        ocat.candidate_pool(tmp_path, [prompt], protocol["prompt_sha256"], "9B")
    scores["provenance"]["image_index_sha256"] = ocat.file_sha(candidate_path)
    score_path.write_text(json.dumps(scores))
    with pytest.raises(ValueError, match="Candidate metadata or score mismatch"):
        ocat.candidate_pool(tmp_path, [prompt], protocol["prompt_sha256"], "9B")


def test_frozen_publication_verifies_reuse(tmp_path):
    payload = {"data/rows.jsonl": b'{"id":"fixture"}\n'}
    state = ocat.publish(tmp_path, payload, "manifest.json", {"phase": "test"})
    assert ocat.publish(tmp_path, payload, "manifest.json", {"phase": "test"}) == state
    (tmp_path / "data/rows.jsonl").write_bytes(b"changed\n")
    with pytest.raises(ValueError, match="Frozen output differs"):
        ocat.publish(tmp_path, payload, "manifest.json", {"phase": "test"})
