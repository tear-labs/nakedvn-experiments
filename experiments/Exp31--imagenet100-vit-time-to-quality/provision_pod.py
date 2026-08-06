"""RunPod GraphQL provisioning for Exp31 (deploy / status / terminate / price).

Reads RUNPOD_API_KEY from the environment or the repo-root .env (gitignored).
Injects WANDB_API_KEY (from ~/.netrc api.wandb.ai) and HF_TOKEN (from .env
HF_API_KEY) into the pod so W&B and Hub rate headroom work without any secret
ever entering the git tree. Never touches pods it did not create: terminate
requires an explicit pod id and refuses ids not recorded in logs/_pods.json.
"""
from __future__ import annotations

import argparse
import json
import os
import time
import urllib.request
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parent.parent
POD_LOG = HERE / "logs" / "_pods.json"
ENDPOINT = "https://api.runpod.io/graphql"
IMAGE = "runpod/pytorch:2.4.0-py3.11-cuda12.4.1-devel-ubuntu22.04"
# Predeclared preference order: matched A100-80 silicon first, H100 fallback.
GPU_TYPES = (
    "NVIDIA A100 80GB PCIe",
    "NVIDIA A100-SXM4-80GB",
    "NVIDIA H100 80GB HBM3",
)


def _dotenv() -> dict[str, str]:
    values = {}
    path = REPO_ROOT / ".env"
    if path.exists():
        for line in path.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if line and not line.startswith("#") and "=" in line:
                key, _, value = line.partition("=")
                values[key.strip()] = value.strip().strip('"').strip("'")
    return values


def _api_key() -> str:
    key = os.environ.get("RUNPOD_API_KEY") or _dotenv().get("RUNPOD_API_KEY")
    if not key:
        raise SystemExit("RUNPOD_API_KEY missing from environment and repo .env")
    return key


def _wandb_key() -> str:
    netrc = Path.home() / ".netrc"
    if netrc.exists():
        lines = netrc.read_text(encoding="utf-8").split()
        for index, token in enumerate(lines):
            if token == "machine" and index + 1 < len(lines) and lines[index + 1] == "api.wandb.ai":
                for offset in range(index, min(index + 8, len(lines) - 1)):
                    if lines[offset] == "password":
                        return lines[offset + 1]
    return os.environ.get("WANDB_API_KEY", "")


def _graphql(query: str) -> dict:
    request = urllib.request.Request(
        ENDPOINT,
        data=json.dumps({"query": query}).encode(),
        headers={
            "Content-Type": "application/json",
            "Authorization": f"Bearer {_api_key()}",
            # Cloudflare 403s the default Python-urllib agent.
            "User-Agent": "whitejepa-exp31/1.0",
        },
    )
    with urllib.request.urlopen(request, timeout=60) as response:
        payload = json.loads(response.read())
    if payload.get("errors"):
        raise SystemExit(f"GraphQL error: {json.dumps(payload['errors'], indent=2)}")
    return payload["data"]


def _record_pod(pod: dict) -> None:
    POD_LOG.parent.mkdir(exist_ok=True)
    pods = json.loads(POD_LOG.read_text()) if POD_LOG.exists() else {}
    pods[pod["id"]] = {"created_unix": int(time.time()), **pod}
    POD_LOG.write_text(json.dumps(pods, indent=2, sort_keys=True) + "\n")


def _gql_str(value: str) -> str:
    return json.dumps(value)


def price(args) -> None:
    for gpu_type in GPU_TYPES:
        query = (
            "query { gpuTypes(input: {id: " + _gql_str(gpu_type) + "}) { id memoryInGb "
            f"lowestPrice(input: {{gpuCount: {args.gpu_count}}}) "
            "{ uninterruptablePrice minimumBidPrice stockStatus } } }"
        )
        data = _graphql(query)
        print(json.dumps(data["gpuTypes"], indent=2))


def deploy(args) -> None:
    public_key = Path(args.ssh_key).read_text(encoding="utf-8").strip()
    env_entries = [("PUBLIC_KEY", public_key)]
    wandb_key = _wandb_key()
    if wandb_key:
        env_entries.append(("WANDB_API_KEY", wandb_key))
    hf_token = _dotenv().get("HF_API_KEY", "")
    if hf_token:
        env_entries.append(("HF_TOKEN", hf_token))
    env_block = ", ".join(
        f"{{key: {_gql_str(key)}, value: {_gql_str(value)}}}" for key, value in env_entries
    )
    gpu_types = [args.gpu_type] if args.gpu_type else list(GPU_TYPES)
    for gpu_type in gpu_types:
        mutation = (
            "mutation { podFindAndDeployOnDemand(input: {"
            f"cloudType: {args.cloud_type}, gpuCount: {args.gpu_count}, "
            f"volumeInGb: {args.disk}, containerDiskInGb: 50, "
            f"minVcpuCount: {args.min_vcpu}, minMemoryInGb: {args.min_memory}, "
            f"gpuTypeId: {_gql_str(gpu_type)}, name: {_gql_str(args.name)}, "
            f"imageName: {_gql_str(IMAGE)}, ports: \"22/tcp\", "
            "volumeMountPath: \"/workspace\", "
            f"env: [{env_block}]"
            "}) { id imageName machineId machine { podHostId } } }"
        )
        try:
            data = _graphql(mutation)
        except SystemExit as error:
            print(f"[DEPLOY_FAIL] {gpu_type}: {error}", flush=True)
            continue
        pod = data["podFindAndDeployOnDemand"]
        if pod:
            pod["gpuTypeId"] = gpu_type
            _record_pod(pod)
            print(json.dumps(pod, indent=2))
            print(f"[DEPLOYED] id={pod['id']} gpu={gpu_type}", flush=True)
            return
        print(f"[NO_CAPACITY] {gpu_type}", flush=True)
    raise SystemExit("no capacity on any preferred GPU type; rerun price/deploy later")


def status(args) -> None:
    query = (
        "query { pod(input: {podId: " + _gql_str(args.pod_id) + "}) { id desiredStatus "
        "costPerHr runtime { uptimeInSeconds ports { ip isIpPublic privatePort publicPort type } } } }"
    )
    data = _graphql(query)
    pod = data["pod"]
    print(json.dumps(pod, indent=2))
    for port in ((pod.get("runtime") or {}).get("ports") or []):
        if port.get("privatePort") == 22 and port.get("isIpPublic"):
            print(f"[SSH] ssh -p {port['publicPort']} root@{port['ip']}", flush=True)


def terminate(args) -> None:
    pods = json.loads(POD_LOG.read_text()) if POD_LOG.exists() else {}
    if args.pod_id not in pods:
        raise SystemExit(
            f"refusing to terminate {args.pod_id}: not recorded in {POD_LOG} "
            "(this tool only terminates pods it created)"
        )
    _graphql("mutation { podTerminate(input: {podId: " + _gql_str(args.pod_id) + "}) }")
    pods[args.pod_id]["terminated_unix"] = int(time.time())
    POD_LOG.write_text(json.dumps(pods, indent=2, sort_keys=True) + "\n")
    print(f"[TERMINATED] {args.pod_id}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)

    price_parser = sub.add_parser("price", help="show on-demand prices/stock")
    price_parser.add_argument("--gpu-count", type=int, default=2)
    price_parser.set_defaults(func=price)

    deploy_parser = sub.add_parser("deploy", help="find and deploy an on-demand pod")
    deploy_parser.add_argument("--gpu-type", default=None, help="exact gpuTypeId; default tries the preference list")
    deploy_parser.add_argument("--gpu-count", type=int, default=2)
    deploy_parser.add_argument("--disk", type=int, default=150)
    deploy_parser.add_argument("--min-vcpu", type=int, default=32)
    deploy_parser.add_argument("--min-memory", type=int, default=128)
    deploy_parser.add_argument("--cloud-type", default="SECURE", choices=("SECURE", "COMMUNITY", "ALL"))
    deploy_parser.add_argument("--name", default="whitejepa-exp31")
    deploy_parser.add_argument("--ssh-key", default=str(Path.home() / ".ssh" / "id_ed25519.pub"))
    deploy_parser.set_defaults(func=deploy)

    status_parser = sub.add_parser("status", help="pod status + ssh endpoint")
    status_parser.add_argument("--pod-id", required=True)
    status_parser.set_defaults(func=status)

    terminate_parser = sub.add_parser("terminate", help="terminate a pod this tool created")
    terminate_parser.add_argument("--pod-id", required=True)
    terminate_parser.set_defaults(func=terminate)

    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
