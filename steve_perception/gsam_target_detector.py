#!/usr/bin/env python3
"""
gsam_target_detector.py
=======================
Target detector with Grounded SAM: the object is named by a text prompt ("red ball"), found by
GroundingDINO, segmented by SAM (model server `ros2 run steve_perception model_server gsam`), and
its CENTRE is published as geometry_msgs/PointStamped in `target_frame` on `target_topic` — the
same output as steve_wbc's colour-threshold red_ball_detector, so active_perception_wbc works
with either (launch argument detector:=hsv|gsam).

Per camera: synchronised colour + depth, the newest frame pair is sent to the server (frames
arriving meanwhile are dropped; ~5 Hz on an RTX 3070 laptop). Every returned mask is checked
against the known object:
  * sphere: least-squares sphere fit of the mask's depth (known radius) must succeed, and the
    mask's apparent size must match the object size at its depth (size_tolerance);
  * other shapes: the size check only; centre = visible surface pushed half a size along the ray.
Taught object (`profile`: a target profile YAML recorded with steve_wbc's target_calibrator --gsam):
prompt, size and shape come from the profile, and every mask must also LOOK like the taught object —
its colour signature (steve_perception.utils.appearance) at least `min_similarity` like the
profile's — so with prompt "mug" only the mug that was shown is picked, not any mug.
Several plausible masks (clutter with look-alikes): the one nearest the last published position
(within `gate`, for `gate_hold` s), otherwise the most alike (taught object) or the one GroundingDINO
scores highest.
Object taught with views (steve_wbc object_teacher: <profile>_views.npz): every mask's SAM fingerprint must match
the taught views (score >= the profile's match_threshold) AND beat every OTHER taught object in the same folder by
`margin` (steve_perception.utils.object_library) — a look-alike that was taught too is refused. Before the first
position is published, `confirm_n` accepted frames within `confirm_t` s (longer when the GPU is
slow: frame_windows) must agree (within `gate`); of two accepted
objects apart with nothing tracked yet the nearest is taken (`several` refuse: AMBIGUOUS, nothing is published).
Status (std_msgs/String, JSON) on `status_topic`: {target, state: searching|confirming|confirmed|ambiguous, score,
why, at} — what the web GUI shows. at: where a possible target is that is not published (being confirmed, or as much
like another taught object), else null — the WBC does not leave that side of the table yet.

Records (save_dir, default auto = the launch's log folder, '' = off): <run>/detector/ gets an
annotated frame every save_period s (masks, boxes, scores, why a mask was rejected, the chosen one
green) and detections.csv with every processed frame.

    ros2 run steve_perception gsam_target_detector --ros-args -p prompt:="red ball" \\
        -p cameras:="[gripper_camera]" -p object_size:=0.065
    ros2 run steve_perception gsam_target_detector --ros-args \\
        -p profile:=$HOME/Master_Thesis/steve_ros2_ws/src/steve_wbc/config/targets/mug.yaml
"""

import threading
import time

import numpy as np
import rclpy
import json

from geometry_msgs.msg import PointStamped
from message_filters import ApproximateTimeSynchronizer, Subscriber
from rclpy.duration import Duration
from rclpy.node import Node
from rclpy.time import Time
from sensor_msgs.msg import CameraInfo, Image, PointCloud2
from std_msgs.msg import String
from tf2_ros import Buffer, TransformException, TransformListener

from steve_perception.model_server import GSAM_ENDPOINT, ModelClient, ModelServerError
from steve_perception.utils.appearance import appearance_signature, similarity
from steve_perception.utils.object_library import MARGIN, ObjectLibrary
from steve_perception.utils.object_geometry import (R_OPT_TO_XFWD, image_to_array, mask_points,
                                                    quat_to_mat, resting_centre, sphere_center, touches_border)
from steve_perception.utils.run_record import ImageRecorder, save_folder

# topic names under a camera namespace: (colour, aligned depth, camera_info)
TOPIC_STYLES = {
    "gazebo": ("image_raw", "depth/image_raw", "camera_info"),
    "realsense": ("color/image_raw", "aligned_depth_to_color/image_raw", "color/camera_info"),
}
# Gazebo's head camera publishes in a non-optical (x-forward) frame
DEFAULT_CAMERAS = {"pan_tilt_camera": ("/pan_tilt_camera/pan_tilt_camera", "x_forward")}


PLACE_R, PLACE_T = 0.06, 60.0  # m, s  a taught object was confirmed this near, this lately: there it needs no lead over the
#                              other taught objects (small and far away the milk box is 0.94 against the can's 0.91-0.92)
SLOW_FRAME = 1.0             # s  model server slower than this per frame: warned (a laptop GPU on battery: ~3 s)


def frame_windows(dt, confirm_n, confirm_t, gate_hold):
    """(confirm window, hold time) [s] for a frame every dt s. The set times fit a GPU at full power (~0.25 s per
    frame); on battery (20 W limit, 3 s per frame) `confirm_n` frames never fell within confirm_t = 1.5 s: the red ball
    was found in every frame and never published (robot 2026-12-23). Longer for slow frames, one of them may miss."""
    return (max(confirm_t, min(1.1 * confirm_n * dt, 12.0)), max(gate_hold, min(2.2 * dt, 8.0)))


class GsamTargetDetector(Node):
    def __init__(self):
        super().__init__("gsam_target_detector")
        p = lambda n, v: self.declare_parameter(n, v).value
        prof = load_profile(p("profile", ""))        # taught object: prompt, size, shape, appearance
        self.prompt = p("prompt", "") or prof.get("prompt") or "red ball"
        self.target_frame = p("target_frame", "odom")
        self.size = float(prof.get("size", p("object_size", 0.065)))  # m: sphere diameter / largest side
        self.shape = "sphere" if prof.get("shape", p("shape", "sphere")) == "sphere" else "other"
        self.appearance = prof.get("appearance") or None
        self.min_sim = p("min_similarity", 0.5)      # colour signature at least this alike the taught one
        # taught views (object_teacher): fingerprints of every taught object in the profile's folder
        self.target = prof.get("name", "")
        self.lib = None
        if prof.get("_path"):
            from pathlib import Path
            lib = ObjectLibrary.load(Path(prof["_path"]).parent)
            self.lib = lib if self.target in lib.objects else None
        self.margin = p("margin", MARGIN)
        self.confirm_n, self.confirm_t = p("confirm_n", 3), p("confirm_t", 1.5)
        self.accepted = []                           # (monotonic time, world position) of accepted frames
        self.confirmed = False
        self.dt, self.t_done = 0.0, None             # s  time between processed frames (smoothed)
        self.status_pub = self.create_publisher(String, p("status_topic", "/steve_perception/target_status"), 10)
        self.state, self.state_why, self.state_score = "searching", "", None
        # a taught object is told from everything else by its colours and fingerprint, so the text model only has to propose
        # it: at 0.35 the milk box (0.17-0.36 in the search pose) was not even among the candidates (robot 2026-12-25)
        self.box_threshold = p("box_threshold", 0.35)
        self.box_threshold_taught = p("box_threshold_taught", 0.12)
        self.max_dets_taught = p("max_dets_taught", 12)
        self.several = p("several", "nearest")       # several objects match the taught one: nearest | refuse
        self.place = None                            # (position, time) of the taught object where it was last confirmed
        self.text_threshold = p("text_threshold", 0.25)
        self.size_tol = p("size_tolerance", 0.4)     # apparent size within (1 ± tol) x expected
        self.gate, self.gate_hold = p("gate", 0.10), p("gate_hold", 2.0)
        self.min_range, self.max_range = p("min_range", 0.12), p("max_range", 2.0)
        self.max_rate = p("max_rate", 10.0)
        self.debug = p("debug_image", True)
        cameras = p("cameras", ["gripper_camera"])
        style = p("topic_style", "realsense")
        # the table top's height in target_frame (nan: unknown): a non-sphere's centre from its top face (resting_centre)
        self.table_z = float(p("table_z", float("nan")))
        self.hold_whole = p("hold_whole", 20.0)      # s  object cut off by the image border: its last whole position kept
        self.whole = None                            # (position, monotonic time) of the last frame that saw it whole
        server = p("server", GSAM_ENDPOINT)

        self.client = ModelClient(server, timeout_s=p("server_timeout", 12.0))
        self.tf = Buffer(cache_time=Duration(seconds=10.0))
        self.tf_listener = TransformListener(self.tf, self)
        self.pub = self.create_publisher(PointStamped, p("target_topic", "/steve_perception/target_point"), 10)
        # the object's points for the grasp (narrow side for the jaw, height, footprint), as red_ball_detector sends them.
        # Without them every taught box counted as its largest extent: "wider than the open gripper" (robot 2026-12-02)
        cloud_topic = p("target_cloud_topic", "/steve_perception/target_cloud")
        self.cloud_pub = self.create_publisher(PointCloud2, cloud_topic, 10) if cloud_topic else None
        self.cloud_max = p("target_cloud_max_points", 600)
        self.dbg_pub = self.create_publisher(Image, "~/debug_image", 1) if self.debug else None
        folder = save_folder(p("save_dir", "auto"), "detector")
        self.rec = None
        if folder is not None:
            self.rec = ImageRecorder(folder, p("save_period", 0.5),
                                     ["wall_time", "stamp", "camera", "masks", "chosen", "score", "x", "y", "z",
                                      "rejected", "similarity"])
            self.get_logger().info(f"saving detections to {folder}")

        self.lock = threading.Lock()
        self.cams = {}
        img_t, depth_t, info_t = TOPIC_STYLES[style]
        for name in cameras:
            ns_default, frame_default = DEFAULT_CAMERAS.get(name, (f"/{name}", "optical"))
            ns = p(f"{name}.namespace", ns_default)
            conv = p(f"{name}.frame", frame_default if style == "gazebo" else "optical")
            c = self.cams[name] = dict(name=name, K=None, conv=conv, frame=None, done=None, n=0, n_req=0)
            self.create_subscription(CameraInfo, f"{ns}/{info_t}",
                                     lambda m, c=c: c.__setitem__("K", np.array(m.k).reshape(3, 3)), 10)
            c["sync"] = ApproximateTimeSynchronizer(
                [Subscriber(self, Image, f"{ns}/{img_t}"), Subscriber(self, Image, f"{ns}/{depth_t}")],
                queue_size=5, slop=0.05)
            c["sync"].registerCallback(lambda rgb, depth, c=c: self._frame_cb(c, rgb, depth))
            self.get_logger().info(f"camera '{name}': {ns}/{{{img_t}, {depth_t}}}  frame={conv}")
        self.get_logger().info(f"target: '{self.prompt}' ({self.size * 100:.1f} cm {self.shape}) via "
                               f"Grounded SAM at {server}"
                               + (f", taught object '{prof.get('name', '?')}' (look-alike >= {self.min_sim:.2f})"
                                  if self.appearance else "")
                               + (f", taught views: fingerprint >= {self.lib.objects[self.target]['threshold']:.2f} "
                                  f"and {self.margin:.2f} ahead of the other taught objects "
                                  f"({', '.join(n for n in self.lib.names() if n != self.target) or 'none'})"
                                  if self.lib else ""))
        self.last = None            # (position, monotonic time) of the last published detection
        self.t_sum, self.err = 0.0, None
        self.create_timer(5.0, self._report)
        self._stop = False
        self.worker = threading.Thread(target=self._loop, daemon=True)
        self.worker.start()

    # ── ROS callbacks (executor thread): keep only the newest frame pair per camera ──
    def _frame_cb(self, c, rgb, depth):
        with self.lock:
            c["frame"] = (rgb, depth)

    def _report(self):
        n = sum(c["n_req"] for c in self.cams.values())
        msg = "detections: " + ", ".join(f"{k}={c['n']}" for k, c in self.cams.items())
        if n:
            msg += f"  ({n} frames, {self.t_sum / n * 1000:.0f} ms each)"
        if self.lib is not None:
            msg += f"  {self.state}" + (f": {self.state_why}" if self.state_why else "")
        if n and self.t_sum / n > SLOW_FRAME:
            self.get_logger().warn(f"Grounded SAM needs {self.t_sum / n:.1f} s per frame (GPU power-limited, laptop on "
                                   "battery?): too slow for a moving object and for a grasp; plug the charger in, or "
                                   "use a target with the colour detector (hsv)", throttle_duration_sec=30.0)
        if self.err:
            self.get_logger().warn(f"{msg}  model server: {self.err}")
        else:
            self.get_logger().info(msg)
        for c in self.cams.values():
            c["n_req"] = 0
        self.t_sum, self.err = 0.0, None

    # ── worker thread: server round trips ─────────────────────────────────────
    def _loop(self):
        period = 1.0 / max(self.max_rate, 0.1)
        while rclpy.ok() and not self._stop:
            t0 = time.monotonic()
            job = None
            with self.lock:  # the camera whose newest frame waited longest
                ready = [c for c in self.cams.values() if c["frame"] is not None and c["K"] is not None]
                if ready:
                    c = min(ready, key=lambda c: c["done"] or 0.0)
                    job, c["frame"] = (c, *c["frame"]), None
            if job is None:
                time.sleep(0.01)
                continue
            try:
                self._process(*job)
            except ModelServerError as e:
                self.err = str(e)
                self._set_state("unavailable", self.err)  # the WBC waits instead of searching blindly
                time.sleep(1.0)  # server down / loading: do not spin
            except Exception as e:  # never kill the worker thread
                self.get_logger().error(f"{type(e).__name__}: {e}", throttle_duration_sec=2.0)
            job[0]["done"] = time.monotonic()
            time.sleep(max(0.0, period - (time.monotonic() - t0)))

    def _process(self, c, rgb_msg, depth_msg):
        rgb, depth = image_to_array(rgb_msg), image_to_array(depth_msg)
        if depth.shape != rgb.shape[:2]:
            self.get_logger().warn(f"colour {rgb.shape[:2]} and depth {depth.shape} differ: depth must be "
                                   "aligned to colour", throttle_duration_sec=5.0)
            return
        st = rgb_msg.header.stamp
        self.img_stamp = st.sec + st.nanosec * 1e-9  # the picture the next status is about
        t0 = time.monotonic()
        if self.lib is not None:
            thr = min(self.box_threshold, self.box_threshold_taught)
            dets = self.client.segment(rgb, self.prompt, thr, min(self.text_threshold, thr), self.max_dets_taught, embed=True)
        else:
            dets = self.client.segment(rgb, self.prompt, self.box_threshold, self.text_threshold)
        self.t_sum += time.monotonic() - t0
        c["n_req"] += 1
        now = time.monotonic()
        if self.t_done is not None:
            step = min(now - self.t_done, 10.0)
            self.dt = step if self.dt == 0.0 else 0.6 * self.dt + 0.4 * step
        else:
            self.dt = min(now - t0, 10.0)  # the first picture: its own time (dt 0 looked like a fast detector)
        self.t_done = now
        confirm_t, gate_hold = frame_windows(self.dt, self.confirm_n, self.confirm_t, self.gate_hold)

        K, cands, rivals = c["K"], [], []
        self.maybe_at = None
        for d in dets:
            d["sim"] = None
            if self.appearance is not None:  # cheap colour check first: a different-looking object is not it
                d["sig"] = appearance_signature(rgb, d["mask"])
                d["sim"] = similarity(self.appearance, d["sig"])
                if self.lib is not None:  # the most alike taught side, not only the mean of all sides
                    d["sim"] = max(d["sim"], self.lib.colour(d["sig"], self.target) or 0.0)
                if d["sim"] < self.min_sim:
                    d["why"] = f"look {d['sim']:.2f}"
                    continue
            if self.lib is not None:  # is it THIS taught object, and not another taught one?
                m = self.lib.match(d.get("embedding"), self.target, self.margin, d.get("sig"),
                                   self._apparent_size(d["mask"], depth, K))
                d["match"] = m.score
                d["maybe"] = "" if m.ok else m.why
                if not m.ok and not (m.like and self.place is not None and time.monotonic() - self.place[1] < PLACE_T):
                    d["why"] = m.why
                    if m.like:  # the target or its look-alike: not published, but the WBC is told where it is
                        rivals.append((d, self._locate(d["mask"], depth, K, d)[0]))
                    continue
            p_opt, why = self._locate(d["mask"], depth, K, d)
            d["why"] = why
            if p_opt is not None:
                cands.append((d, p_opt))
        best = None
        if self.lib is not None and self.confirmed and (self.last is None
                                                       or time.monotonic() - self.last[1] > gate_hold):
            self.confirmed, self.accepted = False, []  # lost: confirm it again before publishing
        rivals = [r for r in rivals if r[1] is not None]
        if not cands and rivals:
            tf = self._lookup(rgb_msg)
            if tf is not None:
                p = max(rivals, key=lambda r: r[0].get("match") or 0.0)[1]
                self.maybe_at = tf[0] @ (R_OPT_TO_XFWD @ p if c["conv"] == "x_forward" else p) + tf[1]
        if not cands and self.lib is not None:
            why = next((d["why"] for d in dets if d.get("why")), "" if dets else f"no '{self.prompt}' in view")
            self._set_state("searching", why, max((d.get("match") or 0.0 for d in dets), default=None))
        if cands:
            tf = self._lookup(rgb_msg)
            if tf is None:
                return
            R, tr = tf
            world = [(d, self._world_centre(d, R @ (R_OPT_TO_XFWD @ p if c["conv"] == "x_forward" else p) + tr,
                                            c, R, tr)) for d, p in cands]
            # as like another taught object as the target: it is the target where that was confirmed before, else not
            for d, x in world:
                if d.get("maybe") and np.linalg.norm(x - self.place[0]) > PLACE_R:
                    d["why"] = d["maybe"]
            world = [w for w in world if not w[0].get("why")]
        if cands and not world and self.lib is not None:
            self._set_state("searching", next((d["why"] for d, _ in cands if d.get("why")), ""),
                            max((d.get("match") or 0.0 for d, _ in cands), default=None))
        if cands and world:
            best = max(world, key=lambda dw: (dw[0].get("match") or 0.0, dw[0]["sim"] or 0.0, dw[0]["score"]))
            tracking = self.last is not None and time.monotonic() - self.last[1] < gate_hold
            if tracking:
                near = min(world, key=lambda dw: np.linalg.norm(dw[1] - self.last[0]))
                if np.linalg.norm(near[1] - self.last[0]) < self.gate:
                    best = near  # stay on the tracked object among look-alikes
                else:
                    tracking = False
            if self.lib is not None and not tracking and len(world) > 1 and max(
                    np.linalg.norm(w[1] - best[1]) for w in world) > self.gate:
                if self.several == "refuse":
                    self._set_state("ambiguous", f"{len(world)} objects match {self.target}", best[0].get("match"))
                    best = None
                else:  # two of the same (the two Barilla boxes, user 2026-12-25: either is fine): the nearest, and it stays
                    known = self.place is not None and time.monotonic() - self.place[1] < PLACE_T
                    at = self.place[0] if known else tr
                    best = min(world, key=lambda dw: np.linalg.norm(dw[1] - at))
        if best is not None and self.lib is not None and not self.confirmed:
            # taught object: publish only once confirm_n frames within confirm_t s agree on where it is
            now = time.monotonic()
            self.accepted = [a for a in self.accepted if now - a[0] <= confirm_t
                             and np.linalg.norm(a[1] - best[1]) < self.gate] + [(now, best[1])]
            if len(self.accepted) < self.confirm_n:
                self.maybe_at = best[1]
                self._set_state("confirming", f"{len(self.accepted)}/{self.confirm_n} frames", best[0].get("match"))
                best[0]["why"] = f"confirming {len(self.accepted)}/{self.confirm_n}"  # (records: not "none" without a reason)
                best = None
            else:
                self.confirmed = True
        if best is not None:
            if self.lib is not None:
                self._set_state("confirmed", "", best[0].get("match"))
            out = PointStamped()
            out.header.stamp, out.header.frame_id = rgb_msg.header.stamp, self.target_frame
            out.point.x, out.point.y, out.point.z = (float(v) for v in best[1])
            self.pub.publish(out)
            self._publish_cloud(out.header, best[0])
            self.last = (best[1], time.monotonic())
            if self.lib is not None:
                self.place = self.last
            c["n"] += 1
        chosen = best[0] if best else None
        if self.rec is not None:
            st = rgb_msg.header.stamp
            self.rec.log([f"{time.time():.3f}", f"{st.sec}.{st.nanosec:09d}", c["name"], len(dets),
                          chosen["phrase"] if chosen else "", f"{chosen['score']:.3f}" if chosen else "",
                          *(f"{v:.4f}" for v in (best[1] if best else ())), *([""] * (3 if not best else 0)),
                          "; ".join(f"{d['phrase']} {d['score']:.2f}: {d['why']}" for d in dets if d.get("why")),
                          f"{chosen['sim']:.3f}" if chosen and chosen.get("sim") is not None else ""])
        publish = self.dbg_pub is not None and self.dbg_pub.get_subscription_count() > 0
        save = self.rec is not None and self.rec.due()
        if publish or save:
            vis = self._annotate(rgb, dets, chosen, best[1] if best else None)
            if publish:
                self._publish_image(vis, rgb_msg.header)
            if save:
                self.rec.save(vis, c["name"] if chosen else f"{c['name']}_none")

    def _world_centre(self, d, c_ray, c, R, tr):
        """A non-sphere's centre (target_frame) from its top face and the table; c_ray: the old estimate (surface + half
        the size along the ray), kept without a table height. Cut off by the image border: the last position seen whole,
        if what is visible is still there."""
        if self.shape == "sphere":
            return c_ray
        P = d["P"] @ R_OPT_TO_XFWD.T if c["conv"] == "x_forward" else d["P"]
        d["Pw"], d["cut"] = P @ R.T + tr, touches_border(d["mask"])
        if not np.isfinite(self.table_z):
            return c_ray
        p = resting_centre(d["Pw"], self.table_z)
        now = time.monotonic()
        if d["cut"]:
            if self.whole is not None and now - self.whole[1] < self.hold_whole and np.min(np.linalg.norm(
                    d["Pw"][:, :2] - self.whole[0][:2], axis=1)) < 0.04:
                return self.whole[0]
        elif p is not None:
            d["whole"] = p
        return c_ray if p is None else p

    def _publish_cloud(self, header, d):
        """The chosen object's points, only when seen whole (a cut-off box would read narrower than it is)."""
        if d.get("whole") is not None:
            self.whole = (d["whole"], time.monotonic())
        if self.cloud_pub is None or d.get("Pw") is None or d.get("cut"):
            return
        from sensor_msgs_py import point_cloud2
        P = d["Pw"]
        if np.isfinite(self.table_z):
            P = P[P[:, 2] > self.table_z + 0.005]
        if len(P) >= 30:
            step = max(1, len(P) // self.cloud_max)
            self.cloud_pub.publish(point_cloud2.create_cloud_xyz32(header, P[::step].astype(np.float32)))

    def _set_state(self, state, why="", score=None):
        """The taught object's detection status for the web GUI / the operator (status_topic, JSON). stamp: when the
        judged picture was taken, dt: seconds per picture — the WBC waits for a slow detector with these."""
        self.state, self.state_why, self.state_score = state, why, score
        at = getattr(self, "maybe_at", None) if state in ("searching", "confirming") else None
        msg = String()
        msg.data = json.dumps({"target": self.target, "state": state, "why": why,
                               "score": None if score is None else round(float(score), 3),
                               "at": None if at is None else [round(float(v), 4) for v in at],
                               "stamp": getattr(self, "img_stamp", 0.0), "dt": round(float(self.dt), 3)})
        self.status_pub.publish(msg)

    def _apparent_size(self, mask, depth, K):
        """Diameter [m] of a disc of the mask's area at its depth (as object_teacher's "size"); None without depth."""
        P = mask_points(depth, mask, K, self.min_range, self.max_range)
        return None if len(P) < 30 else float(2.0 * np.sqrt(mask.sum() / np.pi) * np.median(P[:, 2]) / K[0, 0])

    def _locate(self, mask, depth, K, d=None):
        """(centre in the camera optical frame, None) or (None, reason)."""
        P = mask_points(depth, mask, K, self.min_range, self.max_range)
        if len(P) < 30:
            return None, "no depth"
        z = float(np.median(P[:, 2]))
        # apparent size: diameter of a disc of the mask's area vs. the object's at this depth
        d_px = 2.0 * np.sqrt(mask.sum() / np.pi)
        ratio = d_px / (K[0, 0] * self.size / z)
        lo = hi = 1.0  # a box's sides differ: the range of the taught views' sizes
        sizes = self.lib.objects[self.target].get("sizes") if self.lib is not None and self.shape != "sphere" else None
        if sizes is not None and len(sizes):
            lo, hi = min(1.0, float(sizes.min()) / self.size), max(1.0, float(sizes.max()) / self.size)
        if not lo * (1.0 - self.size_tol) <= ratio <= hi * (1.0 + self.size_tol):
            return None, f"size x{ratio:.2f}"
        if self.shape == "sphere":
            c = sphere_center(depth, mask, K, self.size / 2, self.min_range, self.max_range)
            return (c, "") if c is not None else (None, "not a sphere")
        if d is not None:
            d["P"] = mask_points(depth, mask, K, self.min_range, self.max_range, erode_px=2)  # without the rim
        s = np.median(P, axis=0)
        return s + 0.5 * self.size * s / np.linalg.norm(s), ""

    def _lookup(self, msg):
        try:
            t = self.tf.lookup_transform(self.target_frame, msg.header.frame_id, Time.from_msg(msg.header.stamp),
                                         Duration(seconds=0.1))
        except TransformException:
            try:  # stamps racing the TF buffer: the latest transform is close enough for a still camera
                t = self.tf.lookup_transform(self.target_frame, msg.header.frame_id, Time())
            except TransformException as e:
                self.get_logger().warn(f"TF {msg.header.frame_id} -> {self.target_frame}: {e}",
                                       throttle_duration_sec=2.0)
                return None
        tr = t.transform.translation
        return quat_to_mat(t.transform.rotation), np.array([tr.x, tr.y, tr.z])

    def _annotate(self, rgb, dets, chosen, pos):
        import cv2
        vis = rgb.copy()
        for d in dets:
            col = (0, 255, 0) if d is chosen else (255, 160, 0)
            vis[d["mask"]] = (0.55 * vis[d["mask"]] + 0.45 * np.array(col)).astype(np.uint8)
            x0, y0, x1, y1 = (int(v) for v in d["box"])
            cv2.rectangle(vis, (x0, y0), (x1, y1), col, 2)
            label = (f"{d['phrase']} {d['score']:.2f}" + (f" look {d['sim']:.2f}" if d.get("sim") is not None else "")
                     + (f" [{d['why']}]" if d.get("why") else ""))
            cv2.putText(vis, label, (x0, max(14, y0 - 4)), cv2.FONT_HERSHEY_SIMPLEX, 0.45, col, 1)
        head = (f"'{self.prompt}': " + (f"{self.target_frame} ({pos[0]:+.3f}, {pos[1]:+.3f}, {pos[2]:.3f})"
                                        if pos is not None else f"none ({len(dets)} mask(s))"))
        cv2.putText(vis, head, (8, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 3)
        cv2.putText(vis, head, (8, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 0), 1)
        return vis

    def _publish_image(self, vis, header):
        msg = Image()
        msg.header, msg.height, msg.width, msg.encoding = header, vis.shape[0], vis.shape[1], "rgb8"
        msg.step, msg.data = vis.shape[1] * 3, vis.tobytes()
        self.dbg_pub.publish(msg)

    def destroy_node(self):
        self._stop = True
        self.worker.join(timeout=2.0)
        self.client.close()
        if self.rec is not None:
            self.rec.close()
        super().destroy_node()


def load_profile(path):
    """Target profile YAML (steve_wbc config/targets/<name>.yaml) as a dict; {} for ''. Read here directly so
    steve_perception does not depend on steve_wbc."""
    if not path:
        return {}
    import yaml
    with open(path) as f:
        d = yaml.safe_load(f) or {}
    d["_path"] = str(path)  # its folder holds the other taught objects (object library)
    return d


def main(args=None):
    rclpy.init(args=args)
    node = GsamTargetDetector()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()
