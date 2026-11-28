"""Causal 2 s history replay on non-overlapping mini_val camera-blackout episodes.

Run with real injected model outputs, or explicitly opt into a clean box proxy.
No detector outputs are synthesized in model mode. State labels are score-time only.
"""
import argparse
from collections import Counter, defaultdict
from dataclasses import dataclass
from functools import lru_cache
import json
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from archived_proxy import Context, OFFICIAL_MINI_VAL, digest, eval_labels, lidar_box, outside_racks, read
from evaluate import CLASSES, distance, eligible, match
from independent_states import IndependentStates
from soft_history import age_weight, propagate_xyz, ray_weights

BRANCHES = ("current", "velocity", "velocity_soft")


def windows(packets, samples, scenes):
    grouped = defaultdict(list)
    for packet in packets:
        token = packet["sample_token"]
        s = samples[token]
        name = scenes[s["scene_token"]]["name"]
        if name != packet["scene_name"] or s["timestamp"] != packet["timestamp_us"]:
            raise ValueError(f"Sample metadata mismatch: {token}")
        grouped[name].append(packet)
    expected = {t for t, s in samples.items() if scenes[s["scene_token"]]["name"] in OFFICIAL_MINI_VAL}
    tokens = {p["sample_token"] for p in packets}
    if len(tokens) != len(packets) or tokens != expected:
        raise ValueError("Packets must cover exactly official mini_val (including the trailing sample).")
    clips, remainder = [], []
    for name, seq in sorted(grouped.items()):
        seq.sort(key=lambda p: p["timestamp_us"])
        for left, right in zip(seq, seq[1:]):
            if samples[right["sample_token"]]["prev"] != left["sample_token"]:
                raise ValueError(f"Broken sample sequence: {name}")
        end = len(seq) - len(seq) % 4
        clips += [seq[i:i+4] for i in range(0, end, 4)]
        remainder += [p["sample_token"] for p in seq[end:]]
    return clips, remainder


def validate_model(run, clips):
    meta = run.get("replay", {})
    names = {"front-black", "front-black-sector"}
    if (meta.get("protocol") != "one_clean_three_blind_v1" or meta.get("condition") not in names
            or meta.get("source") != "BEVFusion_native_forward"):
        raise ValueError("Real input requires a model-exported event and fault manifest.")
    declared = meta.get("event_frames", {})
    needed = set()
    for clip in clips:
        anchor = clip[0]["sample_token"]
        for step, packet in enumerate(clip):
            token = packet["sample_token"]
            expected = {"scene_token": packet["scene_token"], "anchor_token": anchor, "step": step,
                        "phase": "blind" if step else "clean"}
            if any(declared.get(token, {}).get(k) != v for k, v in expected.items()):
                raise ValueError(f"Fault/anchor provenance mismatch at {token}")
            needed.add(token)
    if set(declared) != needed or set(run.get("results", {})) != needed:
        raise ValueError("Incomplete or extraneous real predictions for this window protocol")
    if meta["condition"] == "front-black-sector" and "sector_half_deg" not in meta:
        raise ValueError("Combined fault run lacks sector_half_deg.")
    return meta


def load_official(ctx, boxes, token, score_floor):
    selected = defaultdict(list)
    for i, box in enumerate(boxes):
        name = box["detection_name"]
        score = float(box["detection_score"])
        if name not in CLASSES or score < score_floor:
            continue
        if box.get("sample_token", token) != token:
            raise ValueError("Invalid sample_token within the prediction array")
        xyz = np.asarray(box["translation"], dtype=float)
        vel = np.asarray(box["velocity"], dtype=float)
        size = np.asarray(box["size"], dtype=float)
        if (xyz.shape != (3,) or vel.shape != (2,) or size.shape != (3,)
                or not np.isfinite(np.r_[xyz,vel,size,score]).all() or min(size) <= 0):
            raise ValueError("Nonfinite/invalid prediction geometry")
        axis = Rotation.from_quat(np.roll(box["rotation"], -1)).as_matrix()[:, 0]
        key = f"{token}_{i}"
        ctx.box_geometry[key] = (axis, size)
        ctx.velocity_xy[key] = np.r_[vel, 0.]
        selected[name].append(ctx.item(key, xyz, score))
    return selected


@dataclass
class Frame:
    packet: dict
    ctx: Context
    detections: dict

    @property
    def token(self):
        return self.packet["sample_token"]


def candidates(current, history, cls, horizon, score_min, radius):
    raw = [p for p in current.detections[cls] if p.in_range]
    carried = []
    sources = {}
    opportunities = Counter()
    for source in reversed(history):
        age = (current.packet["timestamp_us"] - source.packet["timestamp_us"]) / 1e6
        if not 0 < age <= horizon:
            continue
        opportunities[source.token] = 0
        items = sorted(source.detections[cls], key=lambda p: -p.score)
        for p in items:
            if not p.in_range:
                continue
            xyz = propagate_xyz(p.xyz, source.ctx.velocity_xy[p.key][:2], age)
            q = current.ctx.item(p.key, xyz, p.score * age_weight(age))
            if not q.in_range or not q.front or q.score < score_min:
                continue
            if any(distance(q, d) < radius for d in raw) or any(distance(q, d) < radius for d in carried):
                continue
            carried.append(q)
            sources[p.key] = (source, age)
            opportunities[source.token] += 1
    return raw, carried, sources, opportunities


def variants(current, history, points, horizon, score_min, radius):
    bundles, checks = {}, []
    by_class = {}
    for cls in CLASSES:
        raw, carried, sources, opportunities = candidates(current, history, cls, horizon, score_min, radius)
        bundles[cls] = raw, carried, sources, opportunities
        for p in carried:
            src, age = sources[p.key]
            checks.append((cls, p, age, lidar_box(current.ctx, p.xyz, *src.ctx.box_geometry[p.key])))
    decisions = {}
    if checks:
        reports = ray_weights(points, [c[3] for c in checks], [c[0] for c in checks], [c[2] for c in checks])
        if len(reports) != len(checks):
            raise ValueError("Incomplete geometric evidence")
        decisions = {r[1].key: v for r, v in zip(checks, reports)}
    for cls, (raw, carried, sources, opportunities) in bundles.items():
        soft = []
        for p in carried:
            w = float(decisions[p.key]["geometry_weight"])
            if not 0 < w <= 1:
                raise ValueError("Geometry weights must be in (0,1].")
            score = p.score * w
            if score >= score_min:
                soft.append(current.ctx.item(p.key, p.xyz, score))
        by_class[cls] = {"current":raw, "velocity":raw+carried, "velocity_soft":raw+soft}, sources, opportunities
    return by_class, decisions


def score(run_args):
    cfg = run_args
    packets = read(cfg.packets)
    meta = cfg.meta
    samples = {q["token"]: q for q in read(meta / "sample.json")}
    scenes = {q["token"]: q for q in read(meta / "scene.json")}
    clips, remainder = windows(packets, samples, scenes)
    feature_paths = [cfg.feature_current, cfg.feature_velocity, cfg.feature_soft]
    feature_mode = bool(cfg.feature_current)
    branch_records = {}
    native_traces = {}
    if feature_mode or cfg.model_results:
        model = read(cfg.feature_current or cfg.model_results)
        provenance = validate_model(model, clips)
        mode = provenance["condition"]
        sector = float(provenance["sector_half_deg"]) if mode == "front-black-sector" else None
        record = model["results"]
        if feature_mode:
            if not np.isclose(cfg.horizon,float(provenance["horizon_s"])):
                raise ValueError("Scoring --horizon must match feature replay's horizon_s.")
            if provenance.get("gate_lidar_rings") != "ring % 4 != 0; detector retains all available rings":
                raise ValueError("Independent B evidence requires rays withheld from online geometric gating.")
            if not provenance.get("run_id"):
                raise ValueError("Native feature outputs require a common inference run_id.")
            if provenance.get("branch") != "current":
                raise ValueError("Expected current baseline for --feature-current")
            trace_path = cfg.feature_current.parent / "feature_history.json"
            if trace_path.exists():
                traces_file = read(trace_path)
                if traces_file["replay"].get("run_id") != provenance["run_id"]:
                    raise ValueError("Feature history trace from a different run.")
                native_traces = {r["sample_token"]:r for r in traces_file["frames"]}
                if set(native_traces) != set(record):
                    raise ValueError("Incomplete feature history trace.")
            for b,path in zip(BRANCHES[1:], feature_paths[1:]):
                decoded = read(path)
                manifest = validate_model(decoded, clips)
                if any(manifest.get(k) != provenance.get(k) for k in
                       ("run_id","resolved_config_sha256","gate_lidar_rings","event_frames","protocol","condition","sector_half_deg","sector_axis","checkpoint_sha256","config_sha256","horizon_s","half_life_s","sweeps","precision","fusion_center_mode")):
                    raise ValueError(f"{b} does not use the same replay inputs/checkpoint as current")
                if manifest.get("branch") != b:
                    raise ValueError(f"Incorrect branch tag for {b}: {manifest.get('branch')}")
                branch_records[b] = decoded["results"]
        elif provenance.get("branch") not in (None, "current"):
            raise ValueError("Avoid applying the box diagnostic a second time to decoded feature history.")
        proxy = None
    else:
        provenance = {}
        proxy = cfg.proxy
        mode = proxy
        sector = 30. if proxy == "front-box-removal-sector" else None
        record = {r["sample_token"]: r for r in read(cfg.archive_predictions)}
        if set(record) != {p["sample_token"] for p in packets}:
            raise ValueError("Clean archive incomplete.")
    labels, racks = eval_labels(meta, set(samples))
    states = IndependentStates(meta, packets, dataroot=meta.parent, sector_deg=sector)
    get_state = lru_cache(maxsize=None)(states.classify)
    frames = {}
    for clip in clips:
        for step, p in enumerate(clip):
            token = p["sample_token"]
            ctx = Context(p)
            d = (ctx.predictions(record[token], cfg.score) if proxy else
                 load_official(ctx, record[token], token, cfg.score))
            if proxy in ("front-box-removal","front-box-removal-sector") and step:
                d = defaultdict(list, {cls:[q for q in ds if not q.front] for cls, ds in d.items()})
            frames[token] = Frame(p, ctx, d)

    @lru_cache(maxsize=None)
    def truth(tok, cls):
        ctx = frames[tok].ctx
        out = [ctx.item(a["instance_token"], a["translation"],
                        observed=a["num_lidar_pts"] + a["num_radar_pts"] > 0)
               for c, a in labels[tok] if c == cls]
        return outside_racks(out, racks[tok]) if cls == "bicycle" else out

    @lru_cache(maxsize=None)
    def raw_assoc(tok, cls):
        ds = [p for p in frames[tok].detections[cls] if p.in_range]
        if cls == "bicycle":
            ds = outside_racks(ds, racks[tok])
        return match(ds, eligible(truth(tok, cls)), cfg.match)

    traces, metrics = [], {branch:Counter() for branch in BRANCHES}
    subgroup_counts = Counter()
    examples = defaultdict(set)
    sets = {branch:defaultdict(set) for branch in BRANCHES}
    by_class_total = {b:defaultdict(Counter) for b in BRANCHES}
    opportunity_by_step = Counter()
    for clip in clips:
        anchor = clip[0]["sample_token"]
        history = [frames[anchor]]
        for step, packet in enumerate(clip[1:], 1):
            token = packet["sample_token"]
            cur = frames[token]
            sweep_path = meta.parent / packet["sensors"]["LIDAR_TOP"]["relative_path"]
            if feature_mode:
                decoded_items = {"current":cur.detections}
                for b,records in branch_records.items():
                    decoded_items[b] = load_official(Context(packet), records[token], token, cfg.score)
                generated = {
                    c:({b:[p for p in ds[c] if p.in_range] for b,ds in decoded_items.items()}, {},{})
                    for c in CLASSES}
                decisions = {}
            else:
                points = np.fromfile(sweep_path, dtype="<f4").reshape(-1,5)
                points = points[points[:,4].astype(int) % 4 != 0]
                if sector is not None:
                    from sweep_fault import filter_sector
                    rot = packet["sensors"]["LIDAR_TOP"]["T_sensor_to_ego"]
                    quat = np.roll(Rotation.from_matrix(np.asarray(rot)[:3,:3]).as_quat(),1)
                    points = filter_sector(points, quat, sector)
                generated, decisions = variants(cur, history, points, cfg.horizon, cfg.score, cfg.match)
            valid_sources = [f for f in history if 0 < (packet["timestamp_us"] - f.packet["timestamp_us"]) * 1e-6 <= cfg.horizon]
            a_age = (packet["timestamp_us"]-clip[0]["timestamp_us"])/1e6
            if any(f.token == anchor for f in valid_sources):
                opportunity_by_step[f"anchor_in_horizon_step{step}"] += 1
            if token in native_traces:
                trace = native_traces[token]
                expected_sources = {f.token for f in valid_sources}
                if set(trace["eligible_tokens"]) != expected_sources or not set(trace["used_tokens"]) <= expected_sources:
                    raise ValueError(f"Feature source provenance conflicts with the window: {token}")
                if anchor in trace["used_tokens"]:
                    opportunity_by_step[f"anchor_contributed_feature_cells_step{step}"] += 1
                opportunity_by_step["frames_with_history_cells"] += int(trace["used_history_cells"] > 0)
                opportunity_by_step["frames_with_softened_history_cells"] += int(trace["softened_history_cells"] > 0)
            if not feature_mode and any(any(f.token == anchor for f,_ in pairs.values()) for _,pairs,_ in generated.values()):
                opportunity_by_step[f"anchor_contributed_candidate_step{step}"] += 1
            by_src = {f.token:get_state(f.token,token) for f in valid_sources}
            # All labels are read after the model branches and their scores were finalized.
            a_ids = set(by_src[anchor]["A"]) if anchor in by_src else set()
            b_ids = set().union(*(v["B"] for v in by_src.values()))
            future_ids = set().union(*(v.get("B_future", {}) for v in by_src.values()))
            weak_ids = set().union(*(v.get("B_gt_only", {}) for v in by_src.values()))
            scene = packet["scene_name"]
            subgroup_counts.update(A=len(a_ids), B=len(b_ids), B_future=len(future_ids), B_gt_only=len(weak_ids))
            # 'counts' is from the clean anchor only, for interpretable rejected-opportunity accounting.
            if anchor in by_src:
                subgroup_counts.update({f"anchor_diagnostic_{k}":v for k,v in by_src[anchor]["counts"].items() if isinstance(v,int)})
            examples["A_instances"].update(a_ids)
            examples["B_instances"].update(b_ids)
            examples["B_future_instances"].update(future_ids)
            examples["B_gt_only_instances"].update(weak_ids)
            counts = {b:Counter() for b in BRANCHES}
            detail = {"scene":scene,"anchor":anchor,"sample":token,"step":step,"anchor_age_s":a_age,
                      "queue_source_tokens":[f.token for f in valid_sources],"A":sorted(a_ids),"B":sorted(b_ids),
                      "B_future":sorted(future_ids),"B_gt_only":sorted(weak_ids),"state_anchor_counts":by_src.get(anchor,{}).get("counts",{}),
                      "future_reference_status_by_source":{s:v.get("future_scan_status") for s,v in by_src.items()},
                      "gating":dict(Counter(str(x["evidence"]) for x in decisions.values())),"classes":{}}
            for cls in CLASSES:
                active_gt = eligible(truth(token, cls))
                eval_ids = {g.key for g in active_gt if g.front}
                prior_ids = {t:{g.key for g in truth(t,cls)} for t in by_src}
                class_by_b = {t:set(v["B"]) & prior_ids[t] for t,v in by_src.items()}
                class_by_future = {t:set(v.get("B_future",{})) & prior_ids[t] for t,v in by_src.items()}
                class_by_weak = {t:set(v["B_gt_only"]) & prior_ids[t] for t,v in by_src.items()}
                branches, src_for, opp = generated[cls]
                class_info = {"source_candidate_counts":dict(opp),"history_candidates":len(src_for),"rows":{}}
                for b, ds in branches.items():
                    d = outside_racks(ds, racks[token]) if cls == "bicycle" else ds
                    matches = match(d, active_gt, cfg.match)
                    tp_ids = set(matches.values())
                    fp = [p for p in d if p.front and p.in_range and p.key not in matches]
                    a = a_ids & eval_ids
                    a_tp = tp_ids & a
                    b_fp = []
                    b_hist_fp = []
                    future_fp = []
                    future_hist_fp = []
                    weak_fp = []
                    weak_hist_fp = []
                    for p in fp:
                        weak_spatial = {(s,i) for s,ids in class_by_weak.items() for i in ids
                                        if states.contains_vacated(s,i,p.xyz)}
                        if weak_spatial:
                            weak_fp.append(p.key)
                            if p.key in src_for:
                                source = src_for[p.key][0].token
                                identity = raw_assoc(source,cls).get(p.key)
                                if (source,identity) in weak_spatial:
                                    weak_hist_fp.append(p.key)
                        future_spatial = {(s,i) for s,i in weak_spatial if i in class_by_future[s]}
                        if future_spatial:
                            future_fp.append(p.key)
                            if p.key in src_for:
                                source = src_for[p.key][0].token
                                identity = raw_assoc(source,cls).get(p.key)
                                if (source,identity) in future_spatial:
                                    future_hist_fp.append(p.key)
                        spatial = {(s,i) for s,i in weak_spatial if i in class_by_b[s]}
                        if not spatial:
                            continue
                        b_fp.append(p.key)
                        if p.key in src_for:
                            source = src_for[p.key][0].token
                            i = raw_assoc(source,cls).get(p.key)
                            if (source,i) in spatial:
                                b_hist_fp.append(p.key)
                                sets[b]["B_hist_fp_instances"].add(i)
                    row = dict(front_gt=len(eval_ids),front_tp=len(tp_ids & eval_ids),front_fp=len(fp),
                               A_gt=len(a), A_tp=len(a_tp), B_any_fp=len(b_fp), B_linked_history_fp=len(b_hist_fp),
                               B_future_any_fp=len(future_fp), B_future_linked_history_fp=len(future_hist_fp),
                               B_gt_only_any_fp=len(weak_fp), B_gt_only_linked_history_fp=len(weak_hist_fp))
                    historical_fp = [p.key for p in fp if p.key in src_for]
                    fp_origins = []
                    gt_by_id = {g.key:g for g in active_gt}
                    for p in fp:
                        if p.key not in src_for:
                            continue
                        source = src_for[p.key][0].token
                        identity = raw_assoc(source,cls).get(p.key)
                        current_target = gt_by_id.get(identity)
                        if identity is None:
                            reason = "unmatched_source"
                        elif current_target is None:
                            reason = "source_match_now_unresolved"
                        elif distance(p,current_target) >= cfg.match:
                            reason = "outside_associated_gt_match_radius"
                        else:
                            reason = "associated_gt_in_radius_already_matched"
                        origin_record = next(d for d in frames[source].detections[cls] if d.key == p.key)
                        ev = decisions[p.key]
                        fp_origins.append({"prediction":p.key,"source_token":source,"instance":identity,"reason":reason,
                                           "age_s":src_for[p.key][1],"raw_source_score":origin_record.score,"output_score":p.score,
                                           "ray_evidence":ev["evidence"],"geometry_weight":ev["geometry_weight"],
                                           "current_gt_distance_m":distance(p,current_target) if current_target else None})
                    for reason in ("unmatched_source","source_match_now_unresolved","outside_associated_gt_match_radius",
                                   "associated_gt_in_radius_already_matched"):
                        row["history_fp_"+reason] = sum(log["reason"] == reason for log in fp_origins)
                    row["front_history_fp"] = len(historical_fp)
                    row["front_history_tp"] = sum(key in src_for and identity in eval_ids
                                                  for key,identity in matches.items())
                    counts[b].update(row)
                    by_class_total[b][cls].update(row)
                    if feature_mode:
                        row.update({k:None for k in row if k.startswith("history_fp_")})
                        row.update(B_linked_history_fp=None,B_gt_only_linked_history_fp=None,B_future_linked_history_fp=None,front_history_fp=None,front_history_tp=None)
                    sets[b]["A_tp_instances"].update(a_tp)
                    class_info["rows"][b] = {**row,"A_tp_ids":sorted(a_tp),"front_fp_ids":[p.key for p in fp],"front_history_fp_ids":None if feature_mode else historical_fp,"history_fp_source_audit":None if feature_mode else fp_origins,"B_fp_ids":b_fp,"B_history_fp_ids":None if feature_mode else b_hist_fp,"future_fp_ids":future_fp,"future_history_fp_ids":None if feature_mode else future_hist_fp,"gt_only_fp_ids":weak_fp,"gt_only_history_fp_ids":None if feature_mode else weak_hist_fp}
                detail["classes"][cls] = class_info
            for b in BRANCHES:
                metrics[b].update(counts[b])
            traces.append(detail)
            history.append(cur)  # Only native detections, never propagated predictions.
    output = {
        "input_mode":mode, "is_actual_faulted_inference":not bool(proxy),
        "scoring_mode":"three_separately_decoded_feature_branches" if feature_mode else "box_history_diagnostic",
        "proxy_note": ({"clean":"All observations are clean archived network outputs; the blackout epochs are scheduling labels only.",
                         "front-box-removal-sector":"Identical post-detection box dropout proxy with front ±30-degree sector removed from the geometric input; no model inference under the joint fault.",
                         "front-box-removal":"Clean archived post-detection output; all front-center boxes removed from current and new history in nominal blind steps. Geometric stress only; no black pixels entered the network."}.get(proxy)),
        "split":"mini_val","protocol":"one_clean_three_blind_v1","inputs_timeline":len(packets),
        "windows":len(clips),"anchor_frames":len(clips),"scored_frames":len(traces),"trailing_tokens":remainder,
        "score_floor":cfg.score,"match_m":cfg.match,"horizon_s":cfg.horizon,"natural_half_life_s":float(provenance["half_life_s"]) if feature_mode else 2.0,
        "score_region":"Front camera projected center, horizontal range <40 m; per-class global matching before slicing. Input age is explicit detection timestamp age.",
        "evidence_rings":"Rings divisible by 4 reserved from geometry weights for independent reference evidence.",
        "state_protocol":"A requires the last clean anchor, B unions independent opportunities across actual prior measurement times in the active episode queue. B numerator includes any unmatched front prediction centered in a verified vacated original footprint. Linked history column additionally requires matched source identity.",
        "source_sha256":{"packets":digest(cfg.packets),"detections":digest(cfg.feature_current or cfg.model_results or cfg.archive_predictions)},
        "fault_sector_half_angle_deg":sector,
        "per_class_results":{b:{cls:dict(counts) for cls,counts in rows.items()} for b,rows in by_class_total.items()},
        "feature_trace_available":bool(native_traces) if feature_mode else None,
        "source_coverage":dict(opportunity_by_step),"independent_denominators":dict(subgroup_counts),
        "unique_instances":{k:len(v) for k,v in examples.items()},
        "results":{b:{**metrics[b],"A_tp_instances":len(sets[b]["A_tp_instances"]),
                     "B_linked_history_fp_instances":len(sets[b]["B_hist_fp_instances"])} for b in BRANCHES},
        "per_frame":traces,
    }
    if not feature_mode:
        for b,row in output["results"].items():
            origins = [(frame["anchor"], rec) for frame in traces
                       for value in frame["classes"].values()
                       for rec in value["rows"][b]["history_fp_source_audit"]]
            row["distinct_history_fp_predictions"] = len({q["prediction"] for _,q in origins})
            row["distinct_history_fp_episode_anchors"] = len({anchor for anchor,_ in origins})
            row["distinct_history_fp_source_matched_instances"] = len({q["instance"] for _,q in origins if q["instance"]})
    if feature_mode:
        output["source_sha256"]["velocity_features_decoded"] = digest(cfg.feature_velocity)
        output["source_sha256"]["soft_features_decoded"] = digest(cfg.feature_soft)
        for rows in [output["results"], *output["per_class_results"].values()]:
            for row in rows.values():
                row.update({k:None for k in row if k.startswith("history_fp_")})
                row.update(B_linked_history_fp=None,B_gt_only_linked_history_fp=None,B_future_linked_history_fp=None,front_history_fp=None,front_history_tp=None)
                if "B_linked_history_fp_instances" in row:
                    row["B_linked_history_fp_instances"] = None
    output["independent_denominators"]["A_scored"]=output["results"]["current"]["A_gt"]
    for row in output["results"].values():
        row["A_recall"] = row["A_tp"] / row["A_gt"] if row["A_gt"] else None
        row["B_estimable"] = bool(subgroup_counts["B"])
        row["B_future_estimable"] = bool(subgroup_counts["B_future"])
    return output


def main():
    parser = argparse.ArgumentParser(__doc__)
    parser.add_argument("--meta", type=Path, required=True, help="Directory v1.0-mini within nuScenes.")
    parser.add_argument("--packets", type=Path, required=True)
    sources = parser.add_mutually_exclusive_group(required=True)
    sources.add_argument("--model-results", type=Path, help="Fault-injected official nuScenes prediction JSON plus replay.event_frames.")
    sources.add_argument("--feature-current", type=Path, help="Current-only predictions from the real three-branch model exporter.")
    parser.add_argument("--feature-velocity", type=Path, help="Separately decoded velocity-history feature output.")
    parser.add_argument("--feature-soft", type=Path, help="Separately decoded geometry-weighted feature output.")
    sources.add_argument("--proxy", choices=["clean","front-box-removal","front-box-removal-sector"], help="Explicitly request non-model fault proxy.")
    parser.add_argument("--archive-predictions", type=Path, help="Native clean CARperception boxes (proxy modes only).")
    parser.add_argument("--score", default=.2, type=float)
    parser.add_argument("--match", default=2., type=float)
    parser.add_argument("--horizon", default=2., type=float)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if not (bool(args.feature_current) == bool(args.feature_velocity) == bool(args.feature_soft)):
        parser.error("Scoring native feature branches requires all three --feature-* inputs.")
    if bool(args.archive_predictions) != bool(args.proxy):
        parser.error("--archive-predictions is required only with --proxy")
    if args.horizon <= 0 or args.match <= 0 or not 0 <= args.score <= 1:
        parser.error("Invalid horizon, match or score.")
    output = score(args)
    args.out.parent.mkdir(parents=True,exist_ok=True)
    args.out.write_text(json.dumps(output,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
    print(json.dumps({k:v for k,v in output.items() if k!="per_frame"}, ensure_ascii=False))


if __name__ == "__main__":
    main()
