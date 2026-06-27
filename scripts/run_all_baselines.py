#!/usr/bin/env python3
import argparse
import datetime
import json
import os
import shlex
import shutil
import socket
import subprocess
import sys
from pathlib import Path

try:
    import fcntl
except ImportError:  # pragma: no cover - this project runs on Linux
    fcntl = None


REPO_ROOT = Path(__file__).resolve().parents[1]

BASELINES = [
    {
        "name": "aoa_fixed",
        "label": "AOA fixed-step",
        "script": "src/eval_2.py",
        "is_fixed": "true",
    },
    {
        "name": "aoa_variable",
        "label": "AOA variable-step",
        "script": "src/eval_2.py",
        "is_fixed": "false",
    },
    {
        "name": "clip_h",
        "label": "CLIP-H",
        "script": "src/eval_cliph.py",
        "is_fixed": "true",
    },
]

EXPECTED_ENV_DIRS = [
    "Barnyard",
    "BrushifyRoad",
    "BrushifyUrban",
    "CabinLake",
    "CityPark",
    "CityStreet",
    "DownTown",
    "Neighborhood",
    "NYC",
    "Slum",
    "UrbanJapan",
    "Venice",
    "WesternTown",
    "WinterTown",
]


class PreflightError(RuntimeError):
    pass


def q(value):
    return shlex.quote(str(value))


def shell_join(parts):
    return " ".join(q(part) for part in parts)


def utc_timestamp():
    return datetime.datetime.now().strftime("%Y%m%d-%H%M%S")


def append_worklog(path, text):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a") as f:
        if fcntl is not None:
            fcntl.flock(f.fileno(), fcntl.LOCK_EX)
        f.write(text)
        if not text.endswith("\n"):
            f.write("\n")
        if fcntl is not None:
            fcntl.flock(f.fileno(), fcntl.LOCK_UN)


def run_capture(command):
    return subprocess.run(
        command,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        check=False,
    )


def load_env_file(env_file):
    env_file = Path(env_file).expanduser().resolve()
    if not env_file.exists():
        raise PreflightError("env_file does not exist: {}".format(env_file))
    if not env_file.is_file():
        raise PreflightError("env_file is not a file: {}".format(env_file))

    result = subprocess.run(
        ["bash", "-c", "set -a; source \"$1\"; env -0", "bash", str(env_file)],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        check=False,
    )
    if result.returncode != 0:
        raise PreflightError(
            "failed to source env_file {}: {}".format(
                env_file, result.stderr.decode(errors="replace").strip()
            )
        )

    for item in result.stdout.split(b"\0"):
        if not item or b"=" not in item:
            continue
        key, value = item.split(b"=", 1)
        os.environ[key.decode(errors="replace")] = value.decode(errors="replace")
    return env_file


def env_default(name, fallback=None):
    value = os.environ.get(name)
    if value is None or value == "":
        return fallback
    return value


def load_gpustat():
    if shutil.which("gpustat") is None:
        raise PreflightError("gpustat is not installed or is not on PATH")

    json_result = run_capture(["gpustat", "--json"])
    if json_result.returncode != 0:
        raise PreflightError(
            "gpustat --json failed:\n{}".format(json_result.stderr.strip() or json_result.stdout.strip())
        )

    try:
        data = json.loads(json_result.stdout)
    except json.JSONDecodeError as exc:
        raise PreflightError("gpustat --json did not return valid JSON: {}".format(exc))

    plain_result = run_capture(["gpustat"])
    snapshot = plain_result.stdout.strip() if plain_result.returncode == 0 else json_result.stdout.strip()
    gpus = data.get("gpus", [])
    if not gpus:
        raise PreflightError("gpustat returned no GPUs")

    ranked = []
    for item in gpus:
        index = item.get("index")
        if index is None:
            continue
        memory_used = item.get("memory.used", item.get("memory_used", 0)) or 0
        memory_total = item.get("memory.total", item.get("memory_total", 0)) or 0
        utilization = item.get("utilization.gpu", item.get("utilization_gpu", 0)) or 0
        ranked.append(
            {
                "index": int(index),
                "memory_used": int(memory_used),
                "memory_total": int(memory_total),
                "utilization": int(utilization),
                "name": item.get("name", "GPU {}".format(index)),
            }
        )

    ranked.sort(key=lambda gpu: (gpu["memory_used"], gpu["utilization"], gpu["index"]))
    if not ranked:
        raise PreflightError("gpustat returned GPUs but none had usable index fields")
    return ranked, snapshot


def validate_dataset(dataset_path):
    dataset_path = Path(dataset_path).expanduser().resolve()
    if not dataset_path.exists():
        raise PreflightError("dataset_path does not exist: {}".format(dataset_path))
    if not dataset_path.is_file():
        raise PreflightError("dataset_path is not a file: {}".format(dataset_path))
    try:
        with dataset_path.open("r") as f:
            data = json.load(f)
    except Exception as exc:
        raise PreflightError("dataset_path is not readable JSON: {} ({})".format(dataset_path, exc))
    if not isinstance(data, list):
        raise PreflightError("dataset_path JSON must be a list of episodes: {}".format(dataset_path))
    return dataset_path, len(data)


def validate_root_path(root_path):
    root_path = Path(root_path).expanduser().resolve()
    if not root_path.exists():
        raise PreflightError("root_path does not exist: {}".format(root_path))
    if not root_path.is_dir():
        raise PreflightError("root_path is not a directory: {}".format(root_path))

    search_roots = [root_path]
    for child in ("TEST_ENVS", "TRAIN_ENVS", "Train_envs"):
        candidate = root_path / child
        if candidate.is_dir():
            search_roots.append(candidate)

    found = []
    for search_root in search_roots:
        for name in EXPECTED_ENV_DIRS:
            if (search_root / name).is_dir():
                found.append(str((search_root / name).relative_to(root_path)))
    if not found:
        raise PreflightError(
            "root_path does not contain expected UAV-ON environment folders, either directly or under TEST_ENVS/TRAIN_ENVS: {}".format(root_path)
        )
    return root_path, sorted(set(found))


def check_port_free(port):
    sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    try:
        sock.bind(("127.0.0.1", int(port)))
    except OSError:
        return False
    finally:
        sock.close()
    return True


def choose_backend(requested):
    if requested == "tmux":
        if shutil.which("tmux") is None:
            raise PreflightError("tmux was requested but is not installed or not on PATH")
        return "tmux"
    if requested == "nohup":
        if shutil.which("nohup") is None:
            raise PreflightError("nohup was requested but is not installed or not on PATH")
        return "nohup"
    if shutil.which("tmux") is not None:
        return "tmux"
    if shutil.which("nohup") is not None:
        return "nohup"
    raise PreflightError("neither tmux nor nohup is installed or on PATH")


def credential_status():
    keys = [
        "OPENAI_API_KEY",
        "DASHSCOPE_API_KEY",
        "DASH_SCOPE_API_KEY",
    ]
    return {key: bool(os.environ.get(key)) for key in keys}


def validate_baseline_prerequisites(baselines, python_executable):
    names = {baseline["name"] for baseline in baselines}
    if not ({"aoa_fixed", "aoa_variable"} & names):
        return

    creds = credential_status()
    missing = []
    if not creds.get("OPENAI_API_KEY"):
        missing.append("OPENAI_API_KEY")
    if not (creds.get("DASHSCOPE_API_KEY") or creds.get("DASH_SCOPE_API_KEY")):
        missing.append("DASHSCOPE_API_KEY or DASH_SCOPE_API_KEY")

    dashscope_check = run_capture([str(python_executable), "-c", "import dashscope"])
    if dashscope_check.returncode != 0:
        missing.append("python package 'dashscope'")

    if missing:
        raise PreflightError(
            "AOA baselines require external caption/action API prerequisites; missing: {}".format(
                ", ".join(missing)
            )
        )


def selected_baselines(names):
    if not names:
        return BASELINES
    by_name = {baseline["name"]: baseline for baseline in BASELINES}
    selected = []
    for name in names:
        if name not in by_name:
            raise PreflightError("unknown baseline '{}'; choose from {}".format(name, ", ".join(by_name)))
        selected.append(by_name[name])
    return selected


def parse_graphics_adapter_map(raw):
    mapping = {}
    if not raw:
        return mapping
    for item in str(raw).replace(",", " ").split():
        if ":" not in item:
            raise PreflightError("invalid graphics adapter map item '{}'; expected CUDA_GPU:ADAPTER".format(item))
        cuda_id, adapter_id = item.split(":", 1)
        mapping[int(cuda_id)] = int(adapter_id)
    return mapping


def graphics_adapter_for_gpu(args, gpu_index):
    if gpu_index in args.graphics_adapter_map:
        return args.graphics_adapter_map[gpu_index]
    return gpu_index + args.graphics_adapter_offset


def build_jobs(args, ranked_gpus, output_root, baselines):
    max_parallel = args.max_parallel_jobs or len(baselines)
    worker_count = min(len(ranked_gpus), max_parallel, len(baselines))
    if worker_count <= 0:
        raise PreflightError("no GPUs are available for baseline launch")

    selected_gpus = ranked_gpus[:worker_count]
    jobs = []
    for index, baseline in enumerate(baselines):
        gpu = selected_gpus[index % worker_count]
        graphics_adapter = graphics_adapter_for_gpu(args, gpu["index"])
        server_port = args.server_port_start + index * args.port_gap
        output_dir = output_root / baseline["name"]
        server_log = output_dir / "server.log"
        client_log = output_dir / "client.log"
        metrics_log = output_dir / "metrics.log"
        commands_log = output_dir / "commands.sh"
        server_cmd = shell_join(
            [
                args.python,
                "-u",
                REPO_ROOT / "airsim_plugin" / "AirVLNSimulatorServerTool.py",
                "--port",
                server_port,
                "--root_path",
                args.root_path,
                "--gpus",
                graphics_adapter,
            ]
        )
        client_cmd = "CUDA_VISIBLE_DEVICES={} {}".format(
            q(gpu["index"]),
            shell_join(
                [
                    args.python,
                    "-u",
                    REPO_ROOT / baseline["script"],
                    "--maxActions",
                    args.maxActions,
                    "--eval_save_path",
                    output_dir,
                    "--dataset_path",
                    args.dataset_path,
                    "--is_fixed",
                    baseline["is_fixed"],
                    "--gpu_id",
                    graphics_adapter,
                    "--batchSize",
                    args.batchSize,
                    "--simulator_tool_port",
                    server_port,
                ]
            ),
        )
        metric_cmd = shell_join(
            [
                args.python,
                "-u",
                REPO_ROOT / "utils" / "classify_metric.py",
                "--base_root",
                output_dir,
            ]
        )
        jobs.append(
            {
                "baseline": baseline,
                "gpu": gpu,
                "graphics_adapter": graphics_adapter,
                "server_port": server_port,
                "output_dir": output_dir,
                "server_log": server_log,
                "client_log": client_log,
                "metrics_log": metrics_log,
                "commands_log": commands_log,
                "server_cmd": server_cmd,
                "client_cmd": client_cmd,
                "metric_cmd": metric_cmd,
                "worker_index": index % worker_count,
            }
        )
    return jobs, selected_gpus


def build_worker_script(args, worker_name, worker_jobs, script_path):
    lines = [
        "#!/usr/bin/env bash",
        "set -u",
        "cd {}".format(q(REPO_ROOT)),
        "PYTHON={}".format(q(args.python)),
        "WORKLOG={}".format(q(args.worklog)),
    ]
    if args.env_file:
        lines.extend([
            "ENV_FILE={}".format(q(args.env_file)),
            "set -a",
            "source \"$ENV_FILE\"",
            "set +a",
        ])
    lines.extend([
        "",
        "wait_for_port() {",
        "  local port=\"$1\"",
        "  local timeout=\"$2\"",
        "  \"$PYTHON\" - \"$port\" \"$timeout\" <<'PY'",
        "import socket",
        "import sys",
        "import time",
        "port = int(sys.argv[1])",
        "timeout = float(sys.argv[2])",
        "deadline = time.time() + timeout",
        "while time.time() < deadline:",
        "    sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)",
        "    sock.settimeout(1)",
        "    try:",
        "        sock.connect(('127.0.0.1', port))",
        "        sock.close()",
        "        sys.exit(0)",
        "    except OSError:",
        "        time.sleep(1)",
        "sys.exit(1)",
        "PY",
        "}",
        "",
        "echo '[worker] {} started at '$(date -Is)".format(worker_name),
        "",
    ])

    for job in worker_jobs:
        name = job["baseline"]["name"]
        output_dir = job["output_dir"]
        commands_log = job["commands_log"]
        server_pid_path = output_dir / "server.pid"
        lines.extend(
            [
                "echo '[job] {} starting at '$(date -Is)".format(name),
                "mkdir -p {}".format(q(output_dir)),
                "cat > {} <<'CMDS'".format(q(commands_log)),
                "# {}".format(job["baseline"]["label"]),
                "# CUDA/GPU: {}".format(job["gpu"]["index"]),
                "# Unreal graphics adapter: {}".format(job["graphics_adapter"]),
                "# Server port: {}".format(job["server_port"]),
                "# Server log: {}".format(job["server_log"]),
                "# Client log: {}".format(job["client_log"]),
                "# Metrics log: {}".format(job["metrics_log"]),
                "",
                "{} > {} 2>&1 &".format(job["server_cmd"], q(job["server_log"])),
                "{} > {} 2>&1".format(job["client_cmd"], q(job["client_log"])),
                "{} > {} 2>&1".format(job["metric_cmd"], q(job["metrics_log"])),
                "CMDS",
                "{} > {} 2>&1 &".format(job["server_cmd"], q(job["server_log"])),
                "server_pid=$!",
                "echo \"$server_pid\" > {}".format(q(server_pid_path)),
                "client_status=124",
                "metric_status=125",
                "if wait_for_port {} {}; then".format(job["server_port"], args.wait_server_timeout),
                "  {} > {} 2>&1".format(job["client_cmd"], q(job["client_log"])),
                "  client_status=$?",
                "else",
                "  echo 'Server port {} did not become ready within {} seconds.' >> {}".format(
                    job["server_port"], args.wait_server_timeout, q(job["client_log"])
                ),
                "fi",
                "if [ \"$client_status\" -eq 0 ]; then",
                "  {} > {} 2>&1".format(job["metric_cmd"], q(job["metrics_log"])),
                "  metric_status=$?",
                "else",
                "  echo 'Skipped metrics because client exited with status '$client_status > {}".format(q(job["metrics_log"])),
                "fi",
                "\"$PYTHON\" {} --append-result --worklog \"$WORKLOG\" --baseline {} --output_dir {} --client_status \"$client_status\" --metric_status \"$metric_status\" --metrics_log {} --client_log {}".format(
                    q(Path(__file__).resolve()),
                    q(name),
                    q(output_dir),
                    q(job["metrics_log"]),
                    q(job["client_log"]),
                ),
                "if kill -0 \"$server_pid\" 2>/dev/null; then",
                "  kill \"$server_pid\" 2>/dev/null || true",
                "  sleep 2",
                "  kill -9 \"$server_pid\" 2>/dev/null || true",
                "fi",
                "echo '[job] {} finished at '$(date -Is)' client_status='$client_status' metric_status='$metric_status".format(name),
                "",
            ]
        )

    lines.append("echo '[worker] {} finished at '$(date -Is)".format(worker_name))
    script_path.write_text("\n".join(lines) + "\n")
    script_path.chmod(0o755)


def append_launch_record(args, output_root, ranked_gpus, selected_gpus, jobs, workers, gpustat_snapshot, backend):
    creds = credential_status()
    timestamp = datetime.datetime.now().isoformat(timespec="seconds")
    lines = [
        "\n## {} — UAV-ON baseline evaluation launch\n".format(timestamp),
        "### Preconditions",
        "- Dataset: `{}`".format(args.dataset_path),
        "- Environment root: `{}`".format(args.root_path),
        "- Output root: `{}`".format(output_root),
        "- Launcher backend: `{}`".format(backend),
        "- `OPENAI_API_KEY` present: `{}`".format(creds.get("OPENAI_API_KEY")),
        "- `DASHSCOPE_API_KEY` present: `{}`".format(creds.get("DASHSCOPE_API_KEY")),
        "- `DASH_SCOPE_API_KEY` present: `{}`".format(creds.get("DASH_SCOPE_API_KEY")),
        "",
        "### gpustat snapshot",
        "```text",
        gpustat_snapshot,
        "```",
        "",
        "### GPU ranking used",
        "| rank | gpu | memory used/total MiB | util % | name |",
        "| --- | ---: | ---: | ---: | --- |",
    ]
    for rank, gpu in enumerate(ranked_gpus, start=1):
        lines.append(
            "| {} | {} | {}/{} | {} | {} |".format(
                rank, gpu["index"], gpu["memory_used"], gpu["memory_total"], gpu["utilization"], gpu["name"]
            )
        )

    lines.extend(
        [
            "",
            "### Workers launched",
            "| worker | gpu | backend handle | script | baselines |",
            "| --- | ---: | --- | --- | --- |",
        ]
    )
    for worker in workers:
        baselines = ", ".join(job["baseline"]["name"] for job in worker["jobs"])
        lines.append(
            "| {} | {} | `{}` | `{}` | {} |".format(
                worker["name"], worker["gpu"], worker.get("handle", "dry-run"), worker["script"], baselines
            )
        )

    lines.extend(
        [
            "",
            "### Jobs",
            "| baseline | cuda gpu | unreal adapter | server port | output dir | commands |",
            "| --- | ---: | ---: | ---: | --- | --- |",
        ]
    )
    for job in jobs:
        lines.append(
            "| {} | {} | {} | {} | `{}` | `{}` |".format(
                job["baseline"]["name"],
                job["gpu"]["index"],
                job["graphics_adapter"],
                job["server_port"],
                job["output_dir"],
                job["commands_log"],
            )
        )
    lines.append("")
    append_worklog(args.worklog, "\n".join(lines))


def append_result(args):
    metrics_log = Path(args.metrics_log)
    client_log = Path(args.client_log)
    metrics_text = ""
    if metrics_log.exists():
        metrics_text = metrics_log.read_text(errors="replace")
        if len(metrics_text) > 12000:
            metrics_text = metrics_text[-12000:]
            metrics_text = "[truncated to last 12000 chars]\n" + metrics_text
    else:
        metrics_text = "metrics log not found: {}".format(metrics_log)

    timestamp = datetime.datetime.now().isoformat(timespec="seconds")
    text = """
### Results: {baseline} ({timestamp})

- Output dir: `{output_dir}`
- Client log: `{client_log}`
- Metrics log: `{metrics_log}`
- Client exit status: `{client_status}`
- Metric exit status: `{metric_status}`

```text
{metrics_text}
```
""".format(
        baseline=args.baseline,
        timestamp=timestamp,
        output_dir=args.output_dir,
        client_log=client_log,
        metrics_log=metrics_log,
        client_status=args.client_status,
        metric_status=args.metric_status,
        metrics_text=metrics_text.rstrip(),
    )
    append_worklog(args.worklog, text)


def print_dry_run(args, output_root, jobs, workers, gpustat_snapshot, backend):
    print("Dry run only. No files, tmux sessions, nohup processes, or WORKLOG entries were created.")
    print("Output root would be:", output_root)
    print("Backend would be:", backend)
    print("\ngpustat snapshot:\n{}".format(gpustat_snapshot))
    print("\nWorkers:")
    for worker in workers:
        baselines = ", ".join(job["baseline"]["name"] for job in worker["jobs"])
        print("  - {} on GPU {}: {}".format(worker["name"], worker["gpu"], baselines))
    print("\nJobs:")
    for job in jobs:
        print("\n[{}]".format(job["baseline"]["name"]))
        print("CUDA/GPU:", job["gpu"]["index"])
        print("Unreal graphics adapter:", job["graphics_adapter"])
        print("Server port:", job["server_port"])
        print("Output dir:", job["output_dir"])
        print("Server command:", job["server_cmd"])
        print("Client command:", job["client_cmd"])
        print("Metric command:", job["metric_cmd"])


def launch_workers(args, workers, backend):
    for worker in workers:
        if backend == "tmux":
            session = worker["name"]
            command = ["tmux", "new-session", "-d", "-s", session, "-n", "run", "bash", str(worker["script"])]
            result = run_capture(command)
            if result.returncode != 0:
                raise PreflightError(
                    "failed to launch tmux session {}: {}".format(session, result.stderr.strip() or result.stdout.strip())
                )
            worker["handle"] = "tmux:{}".format(session)
        else:
            log_path = Path(worker["script"]).with_suffix(".nohup.log")
            out = log_path.open("ab")
            process = subprocess.Popen(
                ["nohup", "bash", str(worker["script"])],
                stdin=subprocess.DEVNULL,
                stdout=out,
                stderr=subprocess.STDOUT,
                start_new_session=True,
            )
            worker["handle"] = "pid:{} log:{}".format(process.pid, log_path)


def main():
    parser = argparse.ArgumentParser(description="Launch UAV-ON baselines on least-occupied GPUs.")
    parser.add_argument("--env_file", type=str, default=str(REPO_ROOT / "scripts" / "uavon_env.sh"))
    parser.add_argument("--dataset_path", type=str)
    parser.add_argument("--root_path", type=str)
    parser.add_argument("--output_root", type=str)
    parser.add_argument("--maxActions", type=int)
    parser.add_argument("--batchSize", type=int)
    parser.add_argument("--server_port_start", type=int)
    parser.add_argument("--port_gap", type=int, default=1000)
    parser.add_argument("--graphics_adapter_offset", type=int)
    parser.add_argument(
        "--graphics_adapter_map",
        type=str,
        help="Optional CUDA-to-Unreal adapter map, e.g. '5:6 2:3'. Overrides --graphics_adapter_offset for listed GPUs.",
    )
    parser.add_argument("--max_parallel_jobs", type=int)
    parser.add_argument(
        "--baselines",
        nargs="+",
        choices=[baseline["name"] for baseline in BASELINES],
        default=[baseline["name"] for baseline in BASELINES],
        help="Baselines to launch. Default: all documented baselines.",
    )
    parser.add_argument("--dry_run", action="store_true")
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--launch_backend", choices=["auto", "tmux", "nohup"], default="auto")
    parser.add_argument("--wait_server_timeout", type=int, default=180)
    parser.add_argument("--worklog", type=str, default=str(REPO_ROOT / "WORKLOG.md"))
    parser.add_argument("--python", type=str)

    parser.add_argument("--append-result", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--baseline", type=str, help=argparse.SUPPRESS)
    parser.add_argument("--output_dir", type=str, help=argparse.SUPPRESS)
    parser.add_argument("--client_status", type=int, help=argparse.SUPPRESS)
    parser.add_argument("--metric_status", type=int, help=argparse.SUPPRESS)
    parser.add_argument("--metrics_log", type=str, help=argparse.SUPPRESS)
    parser.add_argument("--client_log", type=str, help=argparse.SUPPRESS)

    args = parser.parse_args()

    if args.append_result:
        append_result(args)
        return 0

    try:
        if args.env_file:
            args.env_file = load_env_file(args.env_file)

        args.python = args.python or env_default("UAVON_PYTHON", sys.executable)
        args.dataset_path = args.dataset_path or env_default("UAVON_DATASET_PATH")
        args.root_path = args.root_path or env_default("UAVON_ROOT_PATH")
        args.maxActions = args.maxActions or int(env_default("UAVON_MAX_ACTIONS", 150))
        args.batchSize = args.batchSize or int(env_default("UAVON_BATCH_SIZE", 1))
        args.server_port_start = args.server_port_start or int(env_default("UAVON_SERVER_PORT_START", 30000))
        args.graphics_adapter_offset = args.graphics_adapter_offset if args.graphics_adapter_offset is not None else int(env_default("UAVON_GRAPHICS_ADAPTER_OFFSET", 0))
        args.graphics_adapter_map = parse_graphics_adapter_map(args.graphics_adapter_map or env_default("UAVON_GRAPHICS_ADAPTER_MAP", ""))

        if not args.dataset_path or not args.root_path:
            raise PreflightError("--dataset_path/--root_path are required, or set UAVON_DATASET_PATH/UAVON_ROOT_PATH in --env_file")

        args.dataset_path, episode_count = validate_dataset(args.dataset_path)
        args.root_path, found_env_dirs = validate_root_path(args.root_path)
        ranked_gpus, gpustat_snapshot = load_gpustat()
        backend = choose_backend(args.launch_backend)

        output_root = Path(args.output_root).expanduser().resolve() if args.output_root else REPO_ROOT / "baseline_runs" / utc_timestamp()
        baselines = selected_baselines(args.baselines)
        validate_baseline_prerequisites(baselines, args.python)
        jobs, selected_gpus = build_jobs(args, ranked_gpus, output_root, baselines)

        for job in jobs:
            if not check_port_free(job["server_port"]):
                raise PreflightError("server port is already in use: {}".format(job["server_port"]))
            if not check_port_free(job["server_port"] + 100):
                raise PreflightError("first derived AirSim scene port is already in use: {}".format(job["server_port"] + 100))

        if output_root.exists() and any(output_root.iterdir()) and not args.force and not args.dry_run:
            raise PreflightError("output_root already exists and is not empty; pass --force or choose another path: {}".format(output_root))

        worker_count = len(selected_gpus)
        workers = []
        for worker_index in range(worker_count):
            worker_jobs = [job for job in jobs if job["worker_index"] == worker_index]
            if not worker_jobs:
                continue
            gpu_id = worker_jobs[0]["gpu"]["index"]
            name = "uavon_{}_gpu{}".format(output_root.name.replace("-", "_"), gpu_id)
            script = output_root / "workers" / "{}.sh".format(name)
            workers.append({"name": name, "gpu": gpu_id, "script": script, "jobs": worker_jobs})

        if args.dry_run:
            print("Dataset episodes:", episode_count)
            print("Environment folders found:", ", ".join(found_env_dirs))
            print_dry_run(args, output_root, jobs, workers, gpustat_snapshot, backend)
            return 0

        for job in jobs:
            job["output_dir"].mkdir(parents=True, exist_ok=True)
        (output_root / "workers").mkdir(parents=True, exist_ok=True)

        for worker in workers:
            build_worker_script(args, worker["name"], worker["jobs"], worker["script"])

        launch_workers(args, workers, backend)
        append_launch_record(args, output_root, ranked_gpus, selected_gpus, jobs, workers, gpustat_snapshot, backend)

        print("Launched UAV-ON baseline workers with backend: {}".format(backend))
        for worker in workers:
            print("- {} on GPU {}: {}".format(worker["name"], worker["gpu"], worker["handle"]))
        print("Output root:", output_root)
        print("WORKLOG updated:", args.worklog)
        return 0
    except PreflightError as exc:
        print("Preflight failed: {}".format(exc), file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
