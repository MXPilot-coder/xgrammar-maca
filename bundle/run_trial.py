"""Launch a pinned Qwen3 snapshot with vLLM-MetaX and capture single-C500 evidence."""

import argparse
import hashlib
from importlib.metadata import version
import json
import os
from pathlib import Path
import re
import signal
import subprocess
import sys
import time
from urllib.error import URLError

from evaluate import evaluate, request, require


ROOT = Path(__file__).resolve().parent
MANIFEST = ROOT / "model-manifest.json"
VERSIONS = {
    "vllm": "0.12.0",
    "vllm-metax": "0.12.0+g9da6d9.d20260116.maca3.3.0.15.torch2.8",
    "mcoplib": "0.3.0+maca3.3.0.15.torch2.8",
    "torch": "2.8.0+metax3.3.0.2",
}


def digest(path):
    sha = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            sha.update(chunk)
    return sha.hexdigest()


def verify_model(model_dir, manifest):
    for entry in manifest["files"]:
        path = model_dir / entry["path"]
        require(path.stat().st_size == entry["bytes"] and digest(path) == entry["sha256"],
                f"Snapshot differs from pin: {entry['path']}")


def preflight():
    import torch

    installed = {name: version(name) for name in VERSIONS}
    require(installed == VERSIONS, f"Unexpected runtime packages: {installed}")
    maca = Path("/opt/maca/Version.txt").read_text().strip().removeprefix("Version:").strip()
    require(maca == "3.3.0.15", f"Unexpected MACA version: {maca}")
    require(torch.cuda.device_count() == 1, "Exactly one GPU must be visible")
    gpu = torch.cuda.get_device_properties(0)
    require("MetaX C500" in gpu.name, f"Unexpected GPU: {gpu.name}")
    return {"device": gpu.name, "visible_vram_bytes": gpu.total_memory, "maca_version": maca, "packages": installed}


def wait_ready(server, origin):
    deadline = time.monotonic() + 180
    while time.monotonic() < deadline:
        if server.poll() is not None:
            raise RuntimeError(f"API server exited with code {server.returncode}; see service.log")
        try:
            with request(origin, "/health") as response:
                if response.status == 200:
                    return
        except (URLError, TimeoutError):
            time.sleep(0.5)
    raise TimeoutError("vLLM readiness timed out; see service.log")


def gpu_processes(server_pid):
    children = [(int(pid), int(parent)) for pid, parent in
                (line.split() for line in subprocess.check_output(["ps", "-eo", "pid=,ppid="], text=True).splitlines())]
    descendants = {server_pid}
    while True:
        known = descendants | {pid for pid, parent in children if parent in descendants}
        if known == descendants:
            break
        descendants = known
    smi = subprocess.check_output(["mx-smi", "--show-process"], text=True, timeout=10)
    matches = re.findall(r"^\|\s*(\d+)\s+(\d+)\s+(.+?)\s+(\d+)\s*\|", smi, re.MULTILINE)
    return [{"gpu_index": int(gpu), "process": process, "allocated_mib": int(memory)}
            for gpu, pid, process, memory in matches if int(pid) in descendants and int(memory) > 0]


def command(model_dir, model, port):
    return [sys.executable, "-m", "vllm.entrypoints.openai.api_server",
            "--model", str(model_dir), "--served-model-name", model, "--host", "127.0.0.1", "--port", str(port),
            "--tensor-parallel-size", "1", "--dtype", "half", "--enforce-eager", "--max-model-len", "2048",
            "--max-num-seqs", "4", "--gpu-memory-utilization", "0.20"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-dir", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--port", default=18086, type=int)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)
    model_dir = args.model_dir.resolve()
    manifest = json.loads(MANIFEST.read_text(encoding="utf-8"))
    report = {"passed": False, "execution": "single_node", "checks": {},
              "model": manifest["model"], "model_revision": manifest["revision"],
              "sources": {name: digest(ROOT / name) for name in ("evaluate.py", "run_trial.py", MANIFEST.name)}}
    phase = "preflight"
    server = None
    try:
        report["environment"] = preflight()
        phase = "model_snapshot"
        verify_model(model_dir, manifest)
        phase = "service_start"
        origin = f"http://127.0.0.1:{args.port}"
        env = {**os.environ, "HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1", "USE_PRECOMPILED_KERNEL": "1",
               "VLLM_PLUGINS": "metax,metax_A_patch,metax_enhanced_model,metax_enhanced_ops,metax_enhanced_quant_conf"}
        log = args.out / "service.log"
        with log.open("wb") as stream:
            server = subprocess.Popen(command(model_dir, manifest["model"], args.port), env=env,
                                      stdout=stream, stderr=subprocess.STDOUT, start_new_session=True)
        wait_ready(server, origin)
        phase = "evaluation"
        observed = evaluate(origin)
        report.update(recorded_at=observed["recorded_at"], checks=observed["checks"])
        phase = "hardware_evidence"
        processes = gpu_processes(server.pid)
        metax_backend = "Platform plugin metax is activated" in log.read_text(encoding="utf-8", errors="replace")
        report["checks"]["gpu_execution"] = {"passed": bool(processes and metax_backend),
                                               "metax_backend": metax_backend, "processes": processes}
        report["passed"] = all(case["passed"] for case in report["checks"].values())
    except (OSError, ValueError, RuntimeError, subprocess.SubprocessError) as error:
        report["error"] = {"phase": phase, "message": str(error)}
    finally:
        if server is not None and server.poll() is None:
            os.killpg(server.pid, signal.SIGTERM)
            try:
                server.wait(timeout=15)
            except subprocess.TimeoutExpired:
                os.killpg(server.pid, signal.SIGKILL)
                server.wait()
        (args.out / "evaluation.json").write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
