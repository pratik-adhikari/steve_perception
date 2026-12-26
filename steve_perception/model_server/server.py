#!/usr/bin/env python3
"""
server.py — perception model server: one GPU model, kept loaded between requests and WBC runs.
Started by `ros2 run steve_perception model_server <model>` (launcher.py), each in its own env:

  gsam : GroundingDINO + SAM   text prompt -> instance masks       gsam_env   tcp://127.0.0.1:5556
  cgn  : Contact-GraspNet      depth (+ target segment) -> grasps  cgn_env    tcp://127.0.0.1:5555
  dgn2 : DexGraspNet 2.0       depth (+ area mask) -> LEAP grasps  dgn2_env   tcp://127.0.0.1:5557

ZMQ REP, pickled dicts (cgn: the protocol of DiNBV-Grasp's graspnet_server, extended by "op"):
  {"op": "ping"}                                    -> {"model": "gsam" | "cgn"}
  gsam {"op": "segment", "rgb", "prompt", ["box_threshold", "text_threshold", "max_dets"]}
  gsam {"op": "segment_box", "rgb", "box" [x0 y0 x1 y1], ["point" (x, y)]}  -> {"mask", "score", "embedding"}
  gsam {"op": "embed", "rgb", "masks" [HxW bool]}  -> {"embeddings": [(256,) float32 | None]} (SAM features in a mask)
  gsam segment with "embed": True -> each detection also has its "embedding"
                                                    -> {"detections": [{box, score, phrase, mask}]}
  cgn  {"op": "grasp" (or no op), "depth", "K", ["segmap", "z_range", "forward_passes",
        "local_regions", "filter_grasps"]}          -> {pred_grasps_cam, scores, contact_pts, gripper_openings}
  dgn2 {"op": "dexgrasp", "depth", "K", ["mask", "z_range", "n_seeds", "top_k"]}
                                                    -> {rotation, translation, qpos, score, tips, knuckles, joint_names}
Every reply has "error" (None or a message) and "t" (seconds spent).

Pickle executes code on load: the server binds to 127.0.0.1 by default — expose it on a network
only between trusted machines.
"""

import argparse
import os
import pickle
import signal
import sys
import time
import traceback
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

DEFAULT_BIND = {"gsam": "tcp://127.0.0.1:5556", "cgn": "tcp://127.0.0.1:5555", "dgn2": "tcp://127.0.0.1:5557"}


def expired(req, now=None):
    """The client no longer waits for this request (ModelClient: `expires`, time.monotonic() of this PC)."""
    e = req.get("expires") if isinstance(req, dict) else None
    return e is not None and (time.monotonic() if now is None else now) > e


def main():
    p = argparse.ArgumentParser(description="steve_perception model server (one model per process)")
    p.add_argument("model", choices=sorted(DEFAULT_BIND))
    p.add_argument("--bind", default=None, help="default: gsam tcp://127.0.0.1:5556, cgn tcp://127.0.0.1:5555, "
                                                "dgn2 tcp://127.0.0.1:5557")
    p.add_argument("--device", default="cuda")
    g = p.add_argument_group("gsam")
    g.add_argument("--gdino_repo")
    g.add_argument("--gdino_config", help="default: <gdino_repo>/groundingdino/config/GroundingDINO_SwinT_OGC.py")
    g.add_argument("--gdino_weights")
    g.add_argument("--gdino_image_size", type=int, default=800, help="shorter image side for GroundingDINO")
    g.add_argument("--sam_repo")
    g.add_argument("--sam_weights")
    g.add_argument("--sam_type", default="vit_b")
    g.add_argument("--fp32", action="store_true", help="no fp16 autocast (slower, twice the memory)")
    g.add_argument("--allow_download", action="store_true",
                   help="let transformers contact the Hugging Face hub (default: offline, cached BERT only)")
    g = p.add_argument_group("cgn")
    g.add_argument("--cgn_repo")
    g.add_argument("--cgn_ckpt", help="default: <cgn_repo>/checkpoints/contact_graspnet")
    g = p.add_argument_group("dgn2")
    g.add_argument("--dgn2_repo", help="clone of github.com/PKU-EPIC/DexGraspNet2")
    g.add_argument("--dgn2_ckpt", help="the dexterous checkpoint, e.g. <dgn2_repo>/experiments/dex_ours/ckpt/"
                                       "ckpt_50000.pth (its config.yaml two folders up)")
    a = p.parse_args()
    bind = a.bind or DEFAULT_BIND[a.model]

    import zmq

    # bind first: a second server for the same port (one already running) waits without loading anything and takes over when
    # that one ends. It stopped at once before: the run had no detector any more when the other program (a teaching launch, a
    # terminal) ended its server in the middle of it, "object gone" (robot 2026-12-25 14:30)
    ctx = zmq.Context()
    sock = ctx.socket(zmq.REP)
    waiting = False
    try:
        while True:
            try:
                sock.bind(bind)
                break
            except zmq.ZMQError as e:
                if e.errno != zmq.EADDRINUSE:
                    print(f"[model_server] {a.model}: cannot bind {bind} ({e})", flush=True)
                    return
                if not waiting:
                    waiting = True
                    print(f"[model_server] {a.model}: a server is already running on {bind}: using that one, this one "
                          "takes over if it ends", flush=True)
                time.sleep(0.3)
        if waiting:
            print(f"[model_server] {a.model}: the other server ended -> taking over", flush=True)
    except KeyboardInterrupt:
        sock.close(0)
        ctx.term()
        return

    if a.model == "gsam":
        missing = [n for n in ("gdino_repo", "gdino_weights", "sam_repo", "sam_weights") if not getattr(a, n)]
        if missing:
            sys.exit(f"[model_server] gsam needs --{', --'.join(missing)}")
        if not a.allow_download:  # BERT (GroundingDINO's text encoder) from the local cache
            os.environ.setdefault("HF_HUB_OFFLINE", "1")
            os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
        from gsam import GroundedSAM
        cfg = a.gdino_config or str(Path(a.gdino_repo) / "groundingdino/config/GroundingDINO_SwinT_OGC.py")
        model = GroundedSAM(a.gdino_repo, cfg, a.gdino_weights, a.sam_repo, a.sam_weights, a.sam_type,
                            a.device, a.gdino_image_size, fp16=not a.fp32)
    elif a.model == "dgn2":
        if not a.dgn2_repo or not a.dgn2_ckpt:
            sys.exit("[model_server] dgn2 needs --dgn2_repo and --dgn2_ckpt")
        from dgn2 import DexGraspNet2
        model = DexGraspNet2(a.dgn2_repo, a.dgn2_ckpt, a.device)
    else:
        if not a.cgn_repo:
            sys.exit("[model_server] cgn needs --cgn_repo")
        from cgn import ContactGraspNet
        model = ContactGraspNet(a.cgn_repo, a.cgn_ckpt, a.device)

    def handle(req):
        op = req.get("op", "grasp")
        if op == "ping":
            return {"model": a.model}
        if a.model == "gsam" and op == "segment":
            return {"detections": model.segment(req["rgb"], req["prompt"], req.get("box_threshold", 0.35),
                                                req.get("text_threshold", 0.25), req.get("max_dets", 5),
                                                embed=req.get("embed", False))}
        if a.model == "gsam" and op == "segment_box":
            return model.segment_box(req["rgb"], req["box"], req.get("point"))
        if a.model == "gsam" and op == "embed":
            return {"embeddings": model.embed(req["rgb"], req["masks"])}
        if a.model == "cgn" and op == "grasp":
            return model.grasps(req["depth"], req["K"], req.get("segmap"), req.get("rgb"),
                                req.get("z_range", (0.2, 1.5)), req.get("forward_passes", 1),
                                req.get("local_regions", True), req.get("filter_grasps", True))
        if a.model == "dgn2" and op == "dexgrasp":
            return model.grasps(req["depth"], req["K"], req.get("mask"), req.get("z_range", (0.15, 1.5)),
                                req.get("n_seeds", 128), req.get("graspness_scale", 5.0), req.get("top_k", 32))
        raise ValueError(f"op '{op}' not served by the {a.model} server")

    print(f"[model_server] {a.model} listening on {bind}", flush=True)

    stop = []
    signal.signal(signal.SIGTERM, lambda *_: stop.append(1))
    n, t_sum, t_report = 0, 0.0, time.monotonic()
    try:
        while not stop:
            if not sock.poll(200):
                continue
            raw = sock.recv()
            t0, req = time.monotonic(), {}
            try:
                req = pickle.loads(raw)
                if expired(req):  # its client has given up: computing it only made the next one late too (robot 2026-12-24,
                    sock.send(pickle.dumps({"error": "expired", "t": 0.0}))  # on battery: not one picture in 60 s)
                    continue
                rep = handle(req)
                rep["error"] = None
            except Exception as e:  # report to the client, keep serving
                traceback.print_exc()
                rep = {"error": f"{type(e).__name__}: {e}"}
            rep["t"] = time.monotonic() - t0
            sock.send(pickle.dumps(rep, protocol=pickle.HIGHEST_PROTOCOL))
            op = req.get("op", "grasp") if isinstance(req, dict) else "?"
            if rep["error"]:
                print(f"[model_server] {op}: ERROR {rep['error']}", flush=True)
            elif op == "dexgrasp":
                print(f"[model_server] dexgrasp: {rep['t'] * 1000:.0f} ms, {len(rep['score'])} grasp(s) from "
                      f"{rep['n_points']} points", flush=True)
            elif op == "grasp":
                print(f"[model_server] grasp: {rep['t'] * 1000:.0f} ms, "
                      f"{sum(len(v) for v in rep['scores'].values())} grasp(s)", flush=True)
            elif op == "segment":  # continuous (detector): a summary every 10 s
                n, t_sum = n + 1, t_sum + rep["t"]
                if time.monotonic() - t_report > 10.0:
                    print(f"[model_server] segment: {n} requests, mean {t_sum / n * 1000:.0f} ms", flush=True)
                    n, t_sum, t_report = 0, 0.0, time.monotonic()
    except KeyboardInterrupt:
        pass
    finally:
        sock.close(0)
        ctx.term()
        print(f"[model_server] {a.model} stopped", flush=True)


if __name__ == "__main__":
    main()
