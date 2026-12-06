"""CLI entry points: serve and bench."""

from __future__ import annotations

import argparse
import json
import platform


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="mini-vllm")
    sub = parser.add_subparsers(dest="cmd", required=True)

    serve = sub.add_parser("serve", help="OpenAI-compatible HTTP server")
    serve.add_argument("--host", default="127.0.0.1")
    serve.add_argument("--port", type=int, default=8000)
    serve.add_argument("--model", default="tiny", help="tiny or gpt2")
    serve.add_argument("--device", default="cpu")
    serve.add_argument(
        "--mode",
        default="continuous",
        choices=["naive", "static", "continuous", "paged", "prefix"],
    )

    bench = sub.add_parser("bench", help="Poisson load generator")
    bench.add_argument(
        "--modes",
        default="naive,static,continuous,paged,prefix",
        help="comma-separated modes",
    )
    bench.add_argument("--model", default="tiny")
    bench.add_argument("--device", default="cpu")
    bench.add_argument("--num-requests", type=int, default=16)
    bench.add_argument("--arrival-rate", type=float, default=8.0)
    bench.add_argument("--max-new-tokens", type=int, default=16)
    bench.add_argument("--prompt-len", type=int, default=32)
    bench.add_argument("--max-num-seqs", type=int, default=4)
    bench.add_argument("--seed", type=int, default=0)
    bench.add_argument(
        "--realtime",
        action="store_true",
        help="sleep for Poisson gaps instead of virtual-time injection",
    )
    bench.add_argument("--out", default="")

    args = parser.parse_args(argv)
    if args.cmd == "serve":
        _serve(args)
    else:
        _bench(args)


def _serve(args: argparse.Namespace) -> None:
    import uvicorn

    from minivllm.server import create_app

    app = create_app(model_name=args.model, device=args.device, mode=args.mode)
    uvicorn.run(app, host=args.host, port=args.port)


def _bench(args: argparse.Namespace) -> None:
    from minivllm.loadgen import LoadGenConfig, run_loadgen
    from minivllm.model import GPT2LMHeadModel

    device = args.device
    if args.model == "tiny":
        model = GPT2LMHeadModel.tiny_random(seed=args.seed, device=device)
    else:
        model = GPT2LMHeadModel.from_pretrained(args.model, device=device)

    rows = []
    for mode in [m.strip() for m in args.modes.split(",") if m.strip()]:
        cfg = LoadGenConfig(
            mode=mode,
            num_requests=args.num_requests,
            arrival_rate=args.arrival_rate,
            max_new_tokens=args.max_new_tokens,
            prompt_len=args.prompt_len,
            seed=args.seed,
            device=device,
            model_name=args.model,
            max_num_seqs=args.max_num_seqs,
            realtime=args.realtime,
        )
        print(f"running mode={mode} ...", flush=True)
        agg = run_loadgen(cfg, model=model)
        row = agg.as_row()
        rows.append(row)
        print(json.dumps(row), flush=True)

    print()
    print(f"machine: {platform.system()} {platform.machine()}, device={device}")
    print(
        f"{'mode':12} {'tok/s':>8} {'ttft_p50':>10} {'ttft_p99':>10} "
        f"{'itl_p50':>10} {'itl_p99':>10}"
    )
    for r in rows:
        print(
            f"{r['mode']:12} {r['throughput_tok_s']:8.2f} "
            f"{r['ttft_p50_ms']:10.2f} {r['ttft_p99_ms']:10.2f} "
            f"{r['itl_p50_ms']:10.2f} {r['itl_p99_ms']:10.2f}"
        )

    if args.out:
        with open(args.out, "w", encoding="utf-8") as f:
            json.dump({"machine": rows[0]["machine"] if rows else "", "rows": rows}, f, indent=2)
            f.write("\n")


if __name__ == "__main__":
    main()
