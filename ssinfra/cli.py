"""SSH-friendly CLI entrypoint for ssinfra (zero frontend required).

Examples:
  python -m ssinfra server start --port 9000 --data-dir ./ssinfra_data
  python -m ssinfra sim submit --server http://127.0.0.1:9000 --config configs/exp_demo.json
  python -m ssinfra worker join --server http://127.0.0.1:9000 --provider local_npu --endpoint http://127.0.0.1:8000/v1
  python -m ssinfra status --server http://127.0.0.1:9000 --watch
  python -m ssinfra sim fork --server http://127.0.0.1:9000 --parent sim_demo --new-sim sim_demo_cf --from-block 2
  python -m ssinfra eval run
  python -m ssinfra demo
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import platform
import shutil
import socket
import subprocess
import sys
import time
from typing import Any, Dict, Optional, Tuple
from urllib import error as urlerror
from urllib import request as urlrequest

from ssinfra.coordinator.server import start_coordinator_server
from ssinfra.eval.checklist_suite import run_full_checklist_suite
from ssinfra.eval.med_jev_checklist import run_full_med_jev_checklist
from ssinfra.protocol.schemas import (
    HardwareProfile,
    ModelBinding,
    NodePolicy,
    RuntimeProfile,
    WorkerCapabilities,
    WorkerManifest,
)
from ssinfra.worker.adapters import DecisionAdapter, MockHeteroAdapter, OpenAICompatAdapter
from ssinfra.worker.agent_worker import CrowdsourcedWorker
from ssinfra.worker.system15_adapter import System15Adapter


def detect_local_hardware() -> Dict[str, Any]:
    """Best-effort, zero-dependency local hardware auto-detection (NVIDIA / Ascend / ROCm / Apple Silicon / CPU)."""
    host = socket.gethostname().split(".")[0][:24] or "node"

    # 1. NVIDIA CUDA via nvidia-smi
    if shutil.which("nvidia-smi"):
        try:
            proc = subprocess.run(
                ["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader,nounits"],
                capture_output=True,
                text=True,
                timeout=3.0,
                check=False,
            )
            if proc.returncode == 0 and proc.stdout.strip():
                first = proc.stdout.strip().splitlines()[0]
                parts = [p.strip() for p in first.split(",")]
                dev_name = parts[0] if parts else "NVIDIA GPU"
                vram_mb = float(parts[1]) if len(parts) > 1 and parts[1].replace(".", "", 1).isdigit() else 24576.0
                return {
                    "provider": "local_cuda",
                    "device": dev_name,
                    "vram_gb": round(vram_mb / 1024.0, 1),
                    "precision": "bf16",
                    "default_node_name": f"cuda-{host}",
                }
        except Exception:
            pass

    # 2. Huawei Ascend NPU via npu-smi
    if shutil.which("npu-smi"):
        try:
            proc = subprocess.run(
                ["npu-smi", "info", "-l"],
                capture_output=True,
                text=True,
                timeout=3.0,
                check=False,
            )
            if proc.returncode == 0 and proc.stdout.strip():
                return {
                    "provider": "local_npu",
                    "device": "Huawei Ascend NPU",
                    "vram_gb": 64.0,
                    "precision": "bf16",
                    "default_node_name": f"ascend-{host}",
                }
        except Exception:
            pass

    # 3. AMD ROCm via rocm-smi
    if shutil.which("rocm-smi"):
        try:
            proc = subprocess.run(
                ["rocm-smi", "--showproductname"],
                capture_output=True,
                text=True,
                timeout=3.0,
                check=False,
            )
            if proc.returncode == 0 and proc.stdout.strip():
                return {
                    "provider": "local_rocm",
                    "device": "AMD Instinct / Radeon ROCm GPU",
                    "vram_gb": 24.0,
                    "precision": "bf16",
                    "default_node_name": f"rocm-{host}",
                }
        except Exception:
            pass

    # 4. Apple Silicon (macOS arm64)
    if platform.system() == "Darwin" and platform.machine().lower() in ("arm64", "aarch64"):
        return {
            "provider": "local_mps",
            "device": "Apple Silicon Unified Memory (MPS)",
            "vram_gb": 16.0,
            "precision": "fp16",
            "default_node_name": f"mac-{host}",
        }

    # 5. CPU fallback
    cpu_cnt = os.cpu_count() or 8
    return {
        "provider": "local_cpu",
        "device": f"{platform.processor() or platform.machine() or 'CPU'} ({cpu_cnt} cores)",
        "vram_gb": 16.0,
        "precision": "fp32",
        "default_node_name": f"cpu-{host}",
    }


def _resolve_hardware_args(
    provider: Optional[str],
    device: Optional[str],
    vram_gb: Optional[float],
    precision: Optional[str],
    node_name: Optional[str],
) -> Tuple[str, str, float, str, str]:
    detected: Optional[Dict[str, Any]] = None
    need_detect = (
        not provider
        or provider == "auto"
        or not device
        or str(device).lower() == "auto"
        or (vram_gb is not None and float(vram_gb) <= 0.0)
        or not node_name
        or str(node_name).lower() == "auto"
    )
    if need_detect:
        detected = detect_local_hardware()
    eff_provider = (detected["provider"] if detected else "local_cpu") if (not provider or provider == "auto") else provider
    eff_device = (detected["device"] if detected else "Generic Accelerator") if (not device or str(device).lower() == "auto") else device
    eff_vram = (
        float(detected["vram_gb"])
        if (vram_gb is None or float(vram_gb) <= 0.0) and detected
        else (float(vram_gb) if vram_gb and float(vram_gb) > 0.0 else 24.0)
    )
    eff_prec = (detected["precision"] if detected else "bf16") if (not precision or precision == "auto") else precision
    eff_name = (
        (detected["default_node_name"] if detected else f"{eff_provider}-node")
        if (not node_name or str(node_name).lower() == "auto")
        else node_name
    )
    return eff_provider, eff_device, eff_vram, eff_prec, eff_name


def _load_config_file(path: str) -> Dict[str, Any]:
    p = Path(path)
    text = p.read_text(encoding="utf-8")
    if p.suffix.lower() in (".yaml", ".yml"):
        try:
            import yaml  # type: ignore[import-not-found]
        except ImportError as exc:
            raise RuntimeError(
                "PyYAML is not installed. Either use .json config or run `pip install pyyaml`."
            ) from exc
        return yaml.safe_load(text) or {}
    return json.loads(text)


def _api_call(
    server_url: str,
    method: str,
    path: str,
    body: Optional[Dict[str, Any]] = None,
    join_key: Optional[str] = None,
) -> Dict[str, Any]:
    url = f"{server_url.rstrip('/')}{path}"
    headers = {"Content-Type": "application/json"}
    if join_key:
        headers["Authorization"] = f"Bearer {join_key}"
    data = json.dumps(body, ensure_ascii=False).encode("utf-8") if body is not None else None
    req = urlrequest.Request(url, data=data, headers=headers, method=method)
    try:
        with urlrequest.urlopen(req, timeout=15.0) as resp:
            return json.loads(resp.read().decode("utf-8"))
    except urlerror.HTTPError as exc:
        detail = exc.read().decode("utf-8", errors="replace")
        print(f"HTTP {exc.code} error: {detail}", file=sys.stderr)
        sys.exit(1)


def _cmd_server_start(args: argparse.Namespace) -> None:
    httpd, engine = start_coordinator_server(
        host=args.host,
        port=args.port,
        data_dir=args.data_dir,
        join_key=args.join_key,
        lease_ttl_sec=args.lease_ttl,
        block_interval_sec=args.block_interval,
        domain=args.domain,
        results_dir=args.results_dir,
    )
    print(f"[ssinfra] CPU Brain Coordinator listening on http://{args.host}:{args.port} (domain={args.domain})", flush=True)
    print(f"[ssinfra] Live Web Console: http://127.0.0.1:{args.port}/console", flush=True)
    print(f"[ssinfra] Data dir: {Path(args.data_dir).resolve()}", flush=True)
    if engine.recovery_report:
        print(f"[ssinfra] Recovered simulations: {json.dumps(engine.recovery_report, ensure_ascii=False)}", flush=True)
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        print("\n[ssinfra] Shutting down coordinator & flushing pending blocks...", flush=True)
    finally:
        httpd.shutdown()
        engine.shutdown()


def _cmd_sim_submit(args: argparse.Namespace) -> None:
    cfg = _load_config_file(args.config)
    res = _api_call(args.server, "POST", "/v1/sims/create", body=cfg, join_key=args.join_key)
    print(json.dumps(res, indent=2, ensure_ascii=False))


def _cmd_sim_fork(args: argparse.Namespace) -> None:
    overlay = None
    if args.intervention_json:
        overlay = json.loads(args.intervention_json)
    body = {
        "parent_sim_id": args.parent,
        "new_sim_id": args.new_sim,
        "from_block_height": args.from_block,
        "extra_steps": args.extra_steps,
        "intervention_overlay": overlay,
    }
    res = _api_call(args.server, "POST", "/v1/sims/fork", body=body, join_key=args.join_key)
    print(json.dumps(res, indent=2, ensure_ascii=False))


def _cmd_worker_join(args: argparse.Namespace) -> None:
    cfg: Dict[str, Any] = _load_config_file(args.config) if args.config else {}
    server = args.server or cfg.get("server", "http://127.0.0.1:9000")
    join_key = args.join_key or cfg.get("join_key", "lab_secret_2026")
    node_name = args.node_name or cfg.get("node_name", f"{args.provider}-node")
    provider = args.provider or cfg.get("provider_type", "local_cuda")
    device = args.device or cfg.get("device_model", "generic-accelerator")
    engine_name = args.engine or cfg.get("engine", "vllm")
    model_id = args.model_id or cfg.get("model_id", "jeff-7b-v1")
    endpoint = args.endpoint or cfg.get("endpoint")
    api_key = args.api_key or cfg.get("api_key", "EMPTY")
    rpm_limit = args.rpm_limit if args.rpm_limit is not None else cfg.get("rpm_limit")
    max_requests = args.max_requests if args.max_requests is not None else cfg.get("max_requests")
    yield_busy = bool(args.yield_on_busy or cfg.get("yield_on_local_busy", False))
    active_hours = args.active_hours or cfg.get("active_hours")
    is_ref = bool(args.reference or cfg.get("is_trusted_reference", False))

    manifest = WorkerManifest(
        node_name=node_name,
        hardware=HardwareProfile(
            provider_type=provider,
            device_model=device,
            precision=cfg.get("precision", "bf16"),
        ),
        runtime=RuntimeProfile(engine=engine_name, openai_compat=True),
        model=ModelBinding(
            model_id=model_id,
            base_model=cfg.get("base_model", "Qwen/Qwen2.5-7B-Instruct"),
            adapter_sha256=cfg.get("adapter_sha256"),
        ),
        capabilities=WorkerCapabilities(
            prob_mode=cfg.get("prob_mode", "topk_logprobs"),
            rpm_limit=rpm_limit,
        ),
        policy=NodePolicy(
            yield_on_local_busy=yield_busy,
            active_hours=active_hours,
            max_requests=max_requests,
            is_trusted_reference=is_ref,
        ),
    )

    adapter: DecisionAdapter
    if args.mock or not endpoint:
        adapter = MockHeteroAdapter(
            latency_per_agent_ms=args.mock_latency_ms,
            drift_bias=args.mock_drift,
            max_requests=max_requests,
        )
    else:
        s1_adapter = OpenAICompatAdapter(
            endpoint=endpoint,
            model_name=args.serving_model or model_id,
            api_key=api_key,
            use_chat_api=args.chat_api,
            rpm_limit=rpm_limit,
            max_requests=max_requests,
        )
        s15_mode = args.system15_mode or cfg.get("system15_mode", "fast_only")
        if s15_mode in ("novelty_stakes", "adaptive_habituation", "always_slow"):
            s2_ep = args.s2_endpoint or cfg.get("s2_endpoint") or endpoint
            s2_mdl = args.s2_model or cfg.get("s2_model") or (args.serving_model or model_id)
            s2_adapter = OpenAICompatAdapter(
                endpoint=s2_ep,
                model_name=s2_mdl,
                api_key=api_key,
                use_chat_api=True,
                rpm_limit=rpm_limit,
                max_requests=max_requests,
            )
            adapter = System15Adapter(
                s1_adapter=s1_adapter,
                s2_adapter=s2_adapter,
                routing_mode=s15_mode,
                kappa=float(args.kappa),
            )
        else:
            adapter = s1_adapter

    worker = CrowdsourcedWorker(
        server_url=server,
        join_key=join_key,
        manifest=manifest,
        adapter=adapter,
        desired_shards=args.shards_per_pull,
        concurrency=args.concurrency,
        stop_on_sim_finished=args.exit_when_done,
    )
    stats = worker.run_forever(install_signal_handlers=True)
    print(f"[worker:{node_name}] Exiting. Summary: {json.dumps(stats, ensure_ascii=False)}")


def _cmd_quick_join(args: argparse.Namespace) -> None:
    if getattr(args, "backend", "openai") == "mock":
        args.mock = True
    eff_provider, eff_device, eff_vram, eff_prec, eff_name = _resolve_hardware_args(
        provider=args.provider,
        device=args.device,
        vram_gb=args.vram_gb,
        precision=args.precision,
        node_name=args.node_name,
    )
    manifest = WorkerManifest(
        node_name=eff_name,
        hardware=HardwareProfile(
            provider_type=eff_provider,
            device_model=eff_device,
            vram_gb=eff_vram,
            precision=eff_prec,
        ),
        runtime=RuntimeProfile(engine=args.engine, openai_compat=True),
        model=ModelBinding(model_id=args.model_id, base_model=args.serving_model),
        capabilities=WorkerCapabilities(prob_mode="topk_logprobs", max_concurrency=args.concurrency),
        policy=NodePolicy(
            yield_on_local_busy=bool(args.yield_on_busy),
            active_hours=args.active_hours,
            max_requests=args.max_requests,
            is_trusted_reference=bool(args.reference),
        ),
    )
    print(
        f"[join:{eff_name}] Hardware resolved -> provider={eff_provider}, device={eff_device}, "
        f"vram={eff_vram}GB, engine={args.engine}",
        flush=True,
    )
    if args.mock or not args.endpoint:
        adapter: DecisionAdapter = MockHeteroAdapter(
            latency_per_agent_ms=args.mock_latency_ms,
            drift_bias=args.mock_drift,
            max_requests=args.max_requests,
        )
    else:
        s1_adapter = OpenAICompatAdapter(
            endpoint=args.endpoint,
            model_name=args.serving_model,
            api_key=args.api_key,
            use_chat_api=args.chat_api,
            rpm_limit=args.rpm_limit,
            max_requests=args.max_requests,
        )
        if args.system15_mode in ("novelty_stakes", "adaptive_habituation", "always_slow"):
            s2_adapter = OpenAICompatAdapter(
                endpoint=args.s2_endpoint or args.endpoint,
                model_name=args.s2_model or args.serving_model,
                api_key=args.api_key,
                use_chat_api=True,
                rpm_limit=args.rpm_limit,
                max_requests=args.max_requests,
            )
            adapter = System15Adapter(
                s1_adapter=s1_adapter,
                s2_adapter=s2_adapter,
                routing_mode=args.system15_mode,
                kappa=float(args.kappa),
            )
        else:
            adapter = s1_adapter
    worker = CrowdsourcedWorker(
        server_url=args.server,
        join_key=args.join_key,
        manifest=manifest,
        adapter=adapter,
        desired_shards=args.shards_per_pull,
        concurrency=args.concurrency,
        stop_on_sim_finished=args.exit_when_done,
    )
    stats = worker.run_forever(install_signal_handlers=True)
    print(f"[join:{args.node_name}] Exiting. Summary: {json.dumps(stats, ensure_ascii=False)}")


def _render_status(data: Dict[str, Any]) -> str:
    lines = ["=" * 78, " ssinfra Crowdsourced Social-Simulation Cluster Status", "=" * 78]
    lines.append("\n[Simulations]")
    sims = data.get("simulations", {})
    if not sims:
        lines.append("  (none)")
    for sid, s in sims.items():
        lines.append(
            f"  - {sid:18s} | {s['status']:9s} | step={s['watermark_min_step']}/{s['total_steps']} "
            f"(max={s['max_shard_step']}, S={s['staleness_window_s']}) | "
            f"blk=#{s['head_block_height']} ({s['head_block_hash']}..) | "
            f"mempool={s['mempool_pending_txs']} | cut={s['partition'].get('cut_ratio')}"
        )

    lines.append("\n[Heterogeneous Workers]")
    workers = data.get("workers", {})
    if not workers:
        lines.append("  (none)")
    for wid, w in workers.items():
        lines.append(
            f"  - {w['node_name']:20s} | {w['provider']:10s} | {w['status']:11s} | "
            f"grade={w['trust_grade']:6s} | JSD={w['mean_jsd']:.4f} | "
            f"{w['agents_per_sec']:6.1f} ag/s | done={w['completed_agents']} ag"
        )

    lines.append(
        f"\n[Runtime] active_leases={data.get('active_leases', 0)} | "
        f"spot_check_audits={data.get('spot_check_audits', 0)}"
    )
    lines.append("=" * 78)
    return "\n".join(lines)


def _cmd_status(args: argparse.Namespace) -> None:
    while True:
        data = _api_call(args.server, "GET", "/v1/status")
        if args.json:
            print(json.dumps(data, indent=2, ensure_ascii=False))
        else:
            if args.watch:
                print("\033[2J\033[H", end="")
            print(_render_status(data), flush=True)
        if not args.watch:
            break
        try:
            time.sleep(args.interval)
        except KeyboardInterrupt:
            break


def _cmd_eval_run(args: argparse.Namespace) -> None:
    if args.endpoint:
        adapter: DecisionAdapter = OpenAICompatAdapter(
            endpoint=args.endpoint,
            model_name=args.model,
            api_key=args.api_key,
            use_chat_api=args.chat_api,
        )
        peers: Dict[str, DecisionAdapter] = {}
        if args.peer_endpoint:
            peers[args.peer_name] = OpenAICompatAdapter(
                endpoint=args.peer_endpoint,
                model_name=args.peer_model or args.model,
                api_key=args.api_key,
                use_chat_api=args.chat_api,
            )
        if args.domain == "med_jev_care":
            res = run_full_med_jev_checklist(reference_adapter=adapter, peer_adapters=peers)
        else:
            res = run_full_checklist_suite(adapter=adapter, peer_adapters=peers)
    else:
        res = run_full_checklist_suite()
    print(json.dumps(res, indent=2, ensure_ascii=False))


def _cmd_demo(_args: argparse.Namespace) -> None:
    from scripts.demo_hetero_async import run_end_to_end_demo

    run_end_to_end_demo()


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="ssinfra", description="Social-Simulation Crowdsourced Infra CLI")
    sub = parser.add_subparsers(dest="command", required=True)

    # server
    p_srv = sub.add_parser("server", help="Manage central coordinator server")
    srv_sub = p_srv.add_subparsers(dest="subcmd", required=True)
    p_srv_start = srv_sub.add_parser("start", help="Start central coordinator + block sequencer")
    p_srv_start.add_argument("--host", default="0.0.0.0")
    p_srv_start.add_argument("--port", type=int, default=9000)
    p_srv_start.add_argument("--data-dir", default="./ssinfra_data")
    p_srv_start.add_argument("--join-key", default="lab_secret_2026")
    p_srv_start.add_argument("--lease-ttl", type=int, default=30)
    p_srv_start.add_argument("--block-interval", type=float, default=3.0)
    p_srv_start.add_argument(
        "--domain",
        default="med_jev_care",
        choices=["med_jev_care", "info_cascade", "fin_market_run", "generic"],
    )
    p_srv_start.add_argument("--results-dir", default="./results")
    p_srv_start.set_defaults(func=_cmd_server_start)

    # join (top-level streamlined crowdsourced worker onboarding)
    p_join = sub.add_parser("join", help="One-command join for heterogeneous compute nodes (Auto/NVIDIA/Ascend/Apple/ROCm/CPU/API)")
    p_join.add_argument("--coordinator", "--server", dest="server", default="http://127.0.0.1:18080")
    p_join.add_argument("--join-key", default="ssinfra_demo_2026")
    p_join.add_argument("--node-name", default="auto")
    p_join.add_argument(
        "--provider",
        default="auto",
        choices=["auto", "local_cuda", "local_npu", "local_mps", "local_rocm", "local_cpu", "remote_api", "mock"],
    )
    p_join.add_argument("--device-model", "--device", dest="device", default="auto")
    p_join.add_argument("--vram-gb", type=float, default=0.0)
    p_join.add_argument("--precision", default="auto")
    p_join.add_argument("--engine", default="vllm")
    p_join.add_argument("--model-id", default="*")
    p_join.add_argument("--served-model", "--serving-model", dest="serving_model", default="med-jev-llama3-8b")
    p_join.add_argument("--backend", default="openai", choices=["openai", "mock"])
    p_join.add_argument("--endpoint", default=None)
    p_join.add_argument("--api-key", default="EMPTY")
    p_join.add_argument("--chat-api", action="store_true")
    p_join.add_argument("--system15-mode", default="adaptive_habituation", choices=["fast_only", "novelty_stakes", "adaptive_habituation", "always_slow"])
    p_join.add_argument("--s2-endpoint", default=None)
    p_join.add_argument("--s2-model", default=None)
    p_join.add_argument("--kappa", type=float, default=0.22)
    p_join.add_argument("--concurrency", type=int, default=16)
    p_join.add_argument("--shards-per-pull", type=int, default=1)
    p_join.add_argument("--trusted-reference", dest="reference", action="store_true")
    p_join.add_argument("--exit-when-done", action="store_true")
    p_join.add_argument("--rpm-limit", type=int, default=None)
    p_join.add_argument("--max-requests", type=int, default=None)
    p_join.add_argument("--yield-on-busy", action="store_true")
    p_join.add_argument("--active-hours", default=None)
    p_join.add_argument("--mock-latency-ms", type=float, default=4.0)
    p_join.add_argument("--mock-drift", type=float, default=0.0)
    p_join.set_defaults(config=None, mock=False, func=_cmd_quick_join)

    # sim
    p_sim = sub.add_parser("sim", help="Submit or fork social simulation experiments")
    sim_sub = p_sim.add_subparsers(dest="subcmd", required=True)

    p_sim_sub = sim_sub.add_parser("submit", help="Submit a new simulation from config JSON/YAML")
    p_sim_sub.add_argument("--server", default="http://127.0.0.1:9000")
    p_sim_sub.add_argument("--join-key", default="lab_secret_2026")
    p_sim_sub.add_argument("--config", required=True)
    p_sim_sub.set_defaults(func=_cmd_sim_submit)

    p_sim_fork = sim_sub.add_parser("fork", help="Counterfactual fork from a historical block")
    p_sim_fork.add_argument("--server", default="http://127.0.0.1:9000")
    p_sim_fork.add_argument("--join-key", default="lab_secret_2026")
    p_sim_fork.add_argument("--parent", required=True)
    p_sim_fork.add_argument("--new-sim", required=True)
    p_sim_fork.add_argument("--from-block", type=int, required=True)
    p_sim_fork.add_argument("--extra-steps", type=int, default=3)
    p_sim_fork.add_argument("--intervention-json", default=None)
    p_sim_fork.set_defaults(func=_cmd_sim_fork)

    # worker
    p_wk = sub.add_parser("worker", help="Join a heterogeneous accelerator/API to the compute pool")
    wk_sub = p_wk.add_subparsers(dest="subcmd", required=True)
    p_wk_join = wk_sub.add_parser("join", help="Register, calibrate and start pulling async shards")
    p_wk_join.add_argument("-c", "--config", default=None, help="Path to worker JSON/YAML config")
    p_wk_join.add_argument("--server", default=None)
    p_wk_join.add_argument("--join-key", default=None)
    p_wk_join.add_argument("--node-name", default=None)
    p_wk_join.add_argument(
        "--provider",
        default="auto",
        choices=["auto", "local_cuda", "local_npu", "local_mps", "local_rocm", "local_cpu", "remote_api", "mock"],
    )
    p_wk_join.add_argument("--device", "--device-model", dest="device", default="auto")
    p_wk_join.add_argument("--engine", default=None)
    p_wk_join.add_argument("--model-id", default=None)
    p_wk_join.add_argument("--serving-model", default=None, help="Model name exposed by local OpenAI endpoint")
    p_wk_join.add_argument("--endpoint", default=None, help="OpenAI-compatible base URL, e.g. http://127.0.0.1:8000/v1")
    p_wk_join.add_argument("--api-key", default=None)
    p_wk_join.add_argument("--chat-api", action="store_true", help="Use /chat/completions instead of /completions")
    p_wk_join.add_argument("--rpm-limit", type=int, default=None)
    p_wk_join.add_argument("--max-requests", type=int, default=None)
    p_wk_join.add_argument("--shards-per-pull", type=int, default=1)
    p_wk_join.add_argument("--concurrency", type=int, default=16, help="Concurrent requests per micro-shard")
    p_wk_join.add_argument("--system15-mode", default="fast_only", choices=["fast_only", "novelty_stakes", "adaptive_habituation", "always_slow"])
    p_wk_join.add_argument("--s2-endpoint", default=None, help="Optional separate System-2 LLM endpoint")
    p_wk_join.add_argument("--s2-model", default=None, help="Optional separate System-2 model name")
    p_wk_join.add_argument("--kappa", type=float, default=0.22, help="System 1.5 uncertainty-stakes threshold")
    p_wk_join.add_argument("--yield-on-busy", action="store_true", help="Auto-pause when local GPU/NPU is busy")
    p_wk_join.add_argument("--active-hours", default=None, help="Volunteer time window, e.g. 22:00-08:00")
    p_wk_join.add_argument("--reference", action="store_true", help="Mark as trusted reference baseline card")
    p_wk_join.add_argument("--exit-when-done", action="store_true")
    p_wk_join.add_argument("--mock", action="store_true", help="Use local MockHeteroAdapter without a GPU")
    p_wk_join.add_argument("--mock-latency-ms", type=float, default=5.0)
    p_wk_join.add_argument("--mock-drift", type=float, default=0.0)
    p_wk_join.set_defaults(func=_cmd_worker_join)

    # status
    p_st = sub.add_parser("status", help="Inspect live cluster, blocks, watermarks & workers")
    p_st.add_argument("--server", default="http://127.0.0.1:9000")
    p_st.add_argument("--watch", action="store_true")
    p_st.add_argument("--interval", type=float, default=2.0)
    p_st.add_argument("--json", action="store_true")
    p_st.set_defaults(func=_cmd_status)

    # eval
    p_ev = sub.add_parser("eval", help="Run CheckList behavioral & cross-hardware verification")
    ev_sub = p_ev.add_subparsers(dest="subcmd", required=True)
    p_ev_run = ev_sub.add_parser("run", help="Run full CheckList suite (DIR/INV/Transitivity/Cross-HW)")
    p_ev_run.add_argument("--endpoint", default=None, help="Optional live OpenAI-compatible model endpoint")
    p_ev_run.add_argument("--model", default="med-jev-llama3-8b")
    p_ev_run.add_argument("--domain", default="med_jev_care", choices=["med_jev_care", "generic"])
    p_ev_run.add_argument("--peer-endpoint", default=None, help="Optional peer GPU/NPU endpoint for cross-HW matrix")
    p_ev_run.add_argument("--peer-name", default="rtx5090_bf16")
    p_ev_run.add_argument("--peer-model", default=None)
    p_ev_run.add_argument("--api-key", default="EMPTY")
    p_ev_run.add_argument("--chat-api", action="store_true")
    p_ev_run.set_defaults(func=_cmd_eval_run)

    # demo
    p_demo = sub.add_parser("demo", help="Run local end-to-end heterogeneous async + fault recovery demo")
    p_demo.set_defaults(func=_cmd_demo)

    return parser


def main(argv: Optional[list[str]] = None) -> None:
    parser = build_parser()
    args = parser.parse_args(argv)
    args.func(args)


if __name__ == "__main__":
    main()
