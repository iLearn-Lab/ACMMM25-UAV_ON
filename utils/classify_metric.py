#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Compute UAV-ON evaluation metrics from saved task folders.

Supported layouts:

1. Flat baseline output:
   base_root/
     SeenThings_test.json/
     success_SeenThings_test.json/
     oracle_SeenThings_test.json/

2. Nested multi-dataset output:
   base_root/
     SeenThings_test/
       SeenThings_test.json/
       success_SeenThings_test.json/
       oracle_SeenThings_test.json/
     OtherDataset/
       OtherDataset.json/
       success_OtherDataset.json/
       oracle_OtherDataset.json/
"""

import os
import json
import argparse
from collections import defaultdict


argparser = argparse.ArgumentParser()
argparser.add_argument('--base_root', type=str, default='./random_logs')
argparser.add_argument(
    '--dataset',
    type=str,
    default=None,
    help='Optional dataset/result group name to report, e.g. SeenThings_test. By default all groups are reported.',
)
args = argparser.parse_args()

base_root = args.base_root


# ===== Utility Functions =====
def get_last_distance(file_path):
    """Read the 'distance_to_end' from the last line of trajectory.jsonl."""
    try:
        with open(file_path, 'r') as f:
            lines = f.readlines()
            if lines:
                last = json.loads(lines[-1])
                return last.get("distance_to_end", None)
    except Exception as e:
        print(f"Failed to read {file_path}: {e}")
    return None


def get_final_move_distance(traj_path):
    """Read the 'move_distance' from the last line of trajectory.jsonl."""
    try:
        with open(traj_path, 'r') as f:
            lines = f.readlines()
            if lines:
                last = json.loads(lines[-1])
                return last.get("move_distance", None)
    except Exception as e:
        print(f"Error reading {traj_path}: {e}")
    return None


def task_dirs(folder_path):
    if not os.path.isdir(folder_path):
        return []
    return [
        os.path.join(folder_path, f)
        for f in os.listdir(folder_path)
        if f.startswith("task_") and os.path.isdir(os.path.join(folder_path, f))
    ]


def count_task_folder(folder_path):
    """Safely count number of task folders in a directory. Return 0 if not exists."""
    return len(task_dirs(folder_path))


def get_geodesic_distance(desc_path):
    try:
        with open(desc_path, 'r', encoding='utf-8') as f:
            data = json.load(f)
            return data["info"]["geodesic_distance"]
    except Exception as e:
        print(f"Error reading {desc_path}: {e}")
    return None


def count_actions(traj_path):
    """Count the number of lines (actions) in trajectory.jsonl."""
    try:
        with open(traj_path, 'r') as f:
            return len(f.readlines()) - 1
    except Exception as e:
        print(f"Error reading {traj_path}: {e}")
        return None


def parse_result_dir_name(name):
    """Return (dataset_name, outcome) for a result directory name, or None."""
    if not name.endswith('.json'):
        return None
    if name.startswith('success_'):
        return name[len('success_'):-len('.json')], 'success'
    if name.startswith('oracle_'):
        return name[len('oracle_'):-len('.json')], 'oracle'
    return name[:-len('.json')], 'fail'


def add_result_dirs(groups, parent):
    """Discover result dirs directly under parent."""
    if not os.path.isdir(parent):
        return
    for entry in os.listdir(parent):
        path = os.path.join(parent, entry)
        if not os.path.isdir(path):
            continue
        parsed = parse_result_dir_name(entry)
        if parsed is None:
            continue
        dataset_name, outcome = parsed
        groups[dataset_name][outcome].append(path)


def discover_result_groups(root):
    """Discover flat and one-level nested metric result groups."""
    groups = defaultdict(lambda: {'success': [], 'oracle': [], 'fail': []})

    add_result_dirs(groups, root)

    if os.path.isdir(root):
        for entry in os.listdir(root):
            path = os.path.join(root, entry)
            if not os.path.isdir(path):
                continue
            if entry.startswith('task_') or parse_result_dir_name(entry) is not None:
                continue
            add_result_dirs(groups, path)

    return dict(groups)


# ===== DTS Calculation =====
def compute_dts(folders):
    """Compute Distance to Success (DTS) over all tasks."""
    if isinstance(folders, str):
        folders = [folders]

    distances = []
    for folder_path in folders:
        for task_path in task_dirs(folder_path):
            traj_path = os.path.join(task_path, "log", "trajectory.jsonl")
            if os.path.exists(traj_path):
                d = get_last_distance(traj_path)
                if d is not None:
                    distances.append(d)

    if distances:
        return sum(distances) / len(distances), len(distances)
    return None, 0


# ===== SPL Calculation (success + failure) =====
def compute_spl(fail_folders, success_folders, oracle_folders):
    all_tasks = set()
    success_tasks = set()

    for folder in fail_folders + success_folders + oracle_folders:
        all_tasks.update(task_dirs(folder))

    for folder in success_folders:
        success_tasks.update(task_dirs(folder))

    spl_sum = 0.0
    total_count = 0

    for task_path in all_tasks:
        total_count += 1
        if task_path in success_tasks:
            traj_path = os.path.join(task_path, "log", "trajectory.jsonl")
            desc_path = os.path.join(task_path, "object_description.json")
            p_i = get_final_move_distance(traj_path)
            l_i = get_geodesic_distance(desc_path)

            if p_i and l_i and p_i > 0:
                spl_sum += l_i / max(p_i, l_i)

    return spl_sum / total_count if total_count else None, total_count


def classify_tasks_by_size(folders):
    size_groups = {"small": [], "mid": [], "big": []}
    for folder in folders:
        for task_path in task_dirs(folder):
            desc_path = os.path.join(task_path, "object_description.json")
            if not os.path.exists(desc_path):
                continue
            try:
                with open(desc_path, 'r', encoding='utf-8') as f:
                    desc = json.load(f)
                    size_str = desc.get("size", "")
                    if "small" in size_str:
                        size_groups["small"].append(task_path)
                    elif "mid" in size_str:
                        size_groups["mid"].append(task_path)
                    elif "big" in size_str:
                        size_groups["big"].append(task_path)
                    else:
                        print(f"[WARN] Unknown size format in {desc_path}: {size_str}")
            except Exception as e:
                print(f"Error reading {desc_path}: {e}")
    return size_groups


def compute_dts_from_tasks(paths):
    distances = []
    for task_path in paths:
        traj_path = os.path.join(task_path, "log", "trajectory.jsonl")
        if os.path.exists(traj_path):
            d = get_last_distance(traj_path)
            if d is not None:
                distances.append(d)

    if distances:
        return sum(distances) / len(distances), len(distances)
    return None, 0


def compute_spl_from_tasks(all_tasks, success_tasks):
    spl_sum = 0.0
    total_count = len(all_tasks)
    success_tasks = set(success_tasks)

    for task_path in all_tasks:
        if task_path in success_tasks:
            traj_path = os.path.join(task_path, "log", "trajectory.jsonl")
            desc_path = os.path.join(task_path, "object_description.json")
            p_i = get_final_move_distance(traj_path)
            l_i = get_geodesic_distance(desc_path)

            if p_i and l_i and p_i > 0:
                spl_sum += l_i / max(p_i, l_i)

    return spl_sum / total_count if total_count else None, total_count


def get_termination_type(task_folder):
    traj_path = os.path.join(task_folder, "log", "trajectory.jsonl")
    if os.path.exists(traj_path):
        try:
            with open(traj_path, 'r') as f:
                lines = f.readlines()
                if not lines:
                    return "unknown"
                last = json.loads(lines[-1])
                frame = last.get("frame", -1)
                is_collision = last.get("is_collision", False)
                if is_collision:
                    return "collision"
                elif frame == 150 or len(lines) == 151:
                    return "step_limit"
                else:
                    return "stop"
        except Exception as e:
            print(f"[ERROR] reading {traj_path}: {e}")
            return "error"
    return "missing"


def print_optional_float(prefix, value, suffix=""):
    if value is None:
        print(f"{prefix}N/A")
    else:
        print(f"{prefix}{value:.3f}{suffix}")


def print_metrics(label, success_dirs, oracle_dirs, fail_dirs):
    success_tasks = sum(count_task_folder(d) for d in success_dirs)
    oracle_tasks = sum(count_task_folder(d) for d in oracle_dirs)
    fail_tasks = sum(count_task_folder(d) for d in fail_dirs)
    total_tasks = success_tasks + oracle_tasks + fail_tasks

    sr = success_tasks / total_tasks if total_tasks > 0 else 0
    osr = (oracle_tasks + success_tasks) / total_tasks if total_tasks > 0 else 0

    dts_total, _ = compute_dts(success_dirs + oracle_dirs + fail_dirs)
    spl_value, _ = compute_spl(
        fail_folders=fail_dirs,
        success_folders=success_dirs,
        oracle_folders=oracle_dirs,
    )

    print(f"===== Evaluation Results: {label} =====")
    print(f"Total Tasks      : {total_tasks}")
    print(f"Success Rate (SR): {sr:.2%} ({success_tasks})")
    print(f"Oracle  Rate (OSR): {osr:.2%} ({oracle_tasks})\n")

    print("Distance to Success (DTS):")
    print_optional_float("- All     : ", dts_total)

    print("Success-weighted Path Length (SPL):")
    if spl_value is None:
        print("- SPL (Success + Failure): N/A")
    else:
        print(f"- SPL (Success + Failure): {spl_value * 100:.3f}%")

    termination_stats = {
        "collision": 0,
        "step_limit": 0,
        "stop": 0,
        "error": 0,
        "missing": 0,
        "unknown": 0,
    }

    all_task_folders = []
    for folders in [success_dirs, oracle_dirs, fail_dirs]:
        for folder in folders:
            all_task_folders.extend(task_dirs(folder))

    for task_path in all_task_folders:
        term_type = get_termination_type(task_path)
        termination_stats[term_type] += 1

    print("\n===== Termination Type Statistics =====")
    for k, v in termination_stats.items():
        print(f"{k:<12}: {v}")

    print("\n===== Termination Type Ratios =====")
    total_known = (
        termination_stats["collision"]
        + termination_stats["step_limit"]
        + termination_stats["stop"]
    )

    if total_known > 0:
        for k in ["collision", "step_limit", "stop"]:
            ratio = termination_stats[k] / total_known
            print(f"{k:<12}: {ratio:.2%} ({termination_stats[k]})")
    else:
        print("No valid termination types to calculate ratios.")

    total_frame = 0
    total_distance = 0.0
    valid_frame_count = 0
    valid_distance_count = 0

    for task_path in all_task_folders:
        traj_path = os.path.join(task_path, "log", "trajectory.jsonl")
        if os.path.exists(traj_path):
            try:
                with open(traj_path, 'r') as f:
                    lines = f.readlines()
                    if lines:
                        last = json.loads(lines[-1])
                        if "frame" in last:
                            total_frame += last["frame"]
                            valid_frame_count += 1
                        if "move_distance" in last:
                            total_distance += last["move_distance"]
                            valid_distance_count += 1
            except Exception as e:
                print(f"[ERROR] reading {traj_path}: {e}")

    avg_frame = total_frame / valid_frame_count if valid_frame_count > 0 else 0
    avg_move_distance = total_distance / valid_distance_count if valid_distance_count > 0 else 0

    print("\n===== Additional Statistics =====")
    print(f"Average Final Frame Number     : {avg_frame:.2f}")
    print(f"Average Final Move Distance    : {avg_move_distance:.2f}")

    success_by_size = classify_tasks_by_size(success_dirs)
    oracle_by_size = classify_tasks_by_size(oracle_dirs)
    fail_by_size = classify_tasks_by_size(fail_dirs)

    for size in ["small", "mid", "big"]:
        print(f"\n===== Size Category: {size.upper()} =====")

        all_tasks = success_by_size[size] + oracle_by_size[size] + fail_by_size[size]
        total = len(all_tasks)
        size_sr = len(success_by_size[size]) / total if total else 0
        size_osr = (len(success_by_size[size]) + len(oracle_by_size[size])) / total if total else 0

        dts, _ = compute_dts_from_tasks(all_tasks)
        spl, _ = compute_spl_from_tasks(all_tasks, success_by_size[size])

        print(f"Total Tasks      : {total}")
        print(f"Success Rate (SR): {size_sr:.2%} ({len(success_by_size[size])})")
        print(f"Oracle  Rate (OSR): {size_osr:.2%} ({len(oracle_by_size[size])})")
        print(f"Distance to Success (DTS): {dts:.3f}" if dts is not None else "DTS: N/A")
        print(f"SPL: {spl * 100:.3f}%" if spl is not None else "SPL: N/A")


def merge_groups(groups):
    merged = {'success': [], 'oracle': [], 'fail': []}
    for group in groups.values():
        for outcome in merged:
            merged[outcome].extend(group[outcome])
    return merged


groups = discover_result_groups(base_root)
if args.dataset:
    groups = {k: v for k, v in groups.items() if k == args.dataset or f"{k}.json" == args.dataset}

if not groups:
    print(f"No result folders found under {base_root}")
    raise SystemExit(1)

for dataset_name in sorted(groups):
    group = groups[dataset_name]
    print_metrics(
        dataset_name,
        success_dirs=group['success'],
        oracle_dirs=group['oracle'],
        fail_dirs=group['fail'],
    )
    print()

if len(groups) > 1:
    merged = merge_groups(groups)
    print_metrics(
        'ALL_DATASETS',
        success_dirs=merged['success'],
        oracle_dirs=merged['oracle'],
        fail_dirs=merged['fail'],
    )
