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
from pathlib import Path
import sys
import time
from typing import Any, Dict, Optional
from urllib import error as urlerror
from urllib import request as urlrequest

from ssinfra.coordinator.server import start_coordinator_server
from ssinfra.eval.checklist_suite import run_full_checklist_suite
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
    )
    print(f"[ssinfra] Coordinator listening on http://{args.host}:{args.port}", flush=True)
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
        adapter = OpenAICompatAdapter(
            endpoint=endpoint,
            model_name=args.serving_model or model_id,
            api_key=api_key,
            use_chat_api=args.chat_api,
            rpm_limit=rpm_limit,
            max_requests=max_requests,
        )

    worker = CrowdsourcedWorker(
        server_url=server,
        join_key=join_key,
        manifest=manifest,
        adapter=adapter,
        desired_shards=args.shards_per_pull,
        stop_on_sim_finished=args.exit_when_done,
    )
    stats = worker.run_forever(install_signal_handlers=True)
    print(f"[worker:{node_name}] Exiting. Summary: {json.dumps(stats, ensure_ascii=False)}")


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
        res = run_full_checklist_suite(adapter=adapter, peer_adapters={})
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
    p_srv_start.set_defaults(func=_cmd_server_start)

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
    p_wk_join.add_argument("--provider", default="local_cuda", choices=["local_cuda", "local_npu", "local_rocm", "local_cpu", "remote_api", "mock"])
    p_wk_join.add_argument("--device", default=None)
    p_wk_join.add_argument("--engine", default=None)
    p_wk_join.add_argument("--model-id", default=None)
    p_wk_join.add_argument("--serving-model", default=None, help="Model name exposed by local OpenAI endpoint")
    p_wk_join.add_argument("--endpoint", default=None, help="OpenAI-compatible base URL, e.g. http://127.0.0.1:8000/v1")
    p_wk_join.add_argument("--api-key", default=None)
    p_wk_join.add_argument("--chat-api", action="store_true", help="Use /chat/completions instead of /completions")
    p_wk_join.add_argument("--rpm-limit", type=int, default=None)
    p_wk_join.add_argument("--max-requests", type=int, default=None)
    p_wk_join.add_argument("--shards-per-pull", type=int, default=1)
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
    p_ev_run.add_argument("--model", default="jeff-7b-v1")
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
