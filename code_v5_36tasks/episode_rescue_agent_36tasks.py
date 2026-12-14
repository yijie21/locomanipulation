"""Episode-Level Multimodal Visual Rescue Agent v5 for All 36 LocoMan Tasks.

Strictly zero-oracle, zero-leakage, AND 100% strictly on-manifold in SONIC T_perp:
  - Uses ONLY egocentric RGB (head_camera_left), live SAM 3 open-vocabulary 2D masks, Cosmos-Reason2-2B VLM,
    and onboard joint/IMU proprioception (ZERO MuJoCo ground-truth object coordinates!).
  - Every rescue candidate is synthesized strictly in SONIC 16-D Manipulation-Null Tangent Subspace T_perp
    on top of VLA flow chunks (ZERO off-manifold frozen-arm gait planner bridges -> ZERO multimodal DiT flow conflict!).
"""
from __future__ import annotations

import base64
import io
import json
import re
import sys
import urllib.request
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import torch
from PIL import Image
from transformers import AutoModelForImageTextToText, AutoProcessor

MVP = Path("/wuji-vefps-D/wuji-il/yijie/locoman_mvp")
sys.path.insert(0, str(MVP / "code_v5_36tasks"))
sys.path.insert(0, str(MVP / "code_v4"))
sys.path.insert(0, str(MVP / "code_v3"))
sys.path.insert(0, str(MVP / "code_v2"))
sys.path.insert(0, str(MVP / "code"))
sys.path.insert(0, "/wuji-vefps-D/wuji-il/yijie/ws/code/loco/src")

from locomani.tasks.scene.services import Client as Sam3Client
from locomani.tasks.scene.services import unpack_mask
from semantic_stance_actuator import SemanticManifoldProjector
from scriptfree_6cat_runner import coldstart_equilibrium_blend

VLM_PATH = "/wuji-vefps-D/wuji-il/lzicong/checkpoints/Cosmos-Reason2-2B"

DEFAULT_36TASK_META: dict[str, dict[str, Any]] = {
    "Upper-Body-Manipulation/task1": {"primary_prompts": ["microwave", "microwave door"], "secondary_prompts": ["microwave"], "ideal_cy": 0.45, "is_multistage": True, "needs_floor_squat": False, "outward_door": True},
    "Upper-Body-Manipulation/task2": {"primary_prompts": ["laptop", "laptop screen"], "secondary_prompts": ["workbench"], "ideal_cy": 0.48, "is_multistage": False, "needs_floor_squat": False, "outward_door": False},
    "Upper-Body-Manipulation/task3": {"primary_prompts": ["drawer", "cabinet"], "secondary_prompts": ["drawer"], "ideal_cy": 0.56, "is_multistage": False, "needs_floor_squat": False, "outward_door": True},
    "Upper-Body-Manipulation/task4": {"primary_prompts": ["green cylinder", "cylinder", "object"], "secondary_prompts": ["green box", "box"], "ideal_cy": 0.46, "is_multistage": True, "needs_floor_squat": False, "outward_door": False},
    "Upper-Body-Manipulation/task5": {"primary_prompts": ["door handle", "door"], "secondary_prompts": ["door"], "ideal_cy": 0.42, "is_multistage": True, "needs_floor_squat": False, "outward_door": False},
    "Upper-Body-Manipulation/task6": {"primary_prompts": ["candle"], "secondary_prompts": ["trash bin"], "ideal_cy": 0.40, "is_multistage": True, "needs_floor_squat": False, "outward_door": False},

    "Lower-Body-Control/task1": {"primary_prompts": ["door"], "secondary_prompts": ["door"], "ideal_cy": 0.42, "is_multistage": False, "needs_floor_squat": False, "outward_door": False},
    "Lower-Body-Control/task2": {"primary_prompts": ["green cylinder", "cylinder", "object"], "secondary_prompts": ["floor"], "ideal_cy": 0.68, "is_multistage": False, "needs_floor_squat": False, "outward_door": False},
    "Lower-Body-Control/task3": {"primary_prompts": ["soccer ball", "ball"], "secondary_prompts": ["goal"], "ideal_cy": 0.65, "is_multistage": False, "needs_floor_squat": False, "outward_door": False},
    "Lower-Body-Control/task4": {"primary_prompts": ["door"], "secondary_prompts": ["door"], "ideal_cy": 0.42, "is_multistage": False, "needs_floor_squat": False, "outward_door": False},
    "Lower-Body-Control/task5": {"primary_prompts": ["block", "obstacle"], "secondary_prompts": ["block"], "ideal_cy": 0.66, "is_multistage": False, "needs_floor_squat": False, "outward_door": False},
    "Lower-Body-Control/task6": {"primary_prompts": ["trash bin", "pedal"], "secondary_prompts": ["trash bin"], "ideal_cy": 0.48, "is_multistage": False, "needs_floor_squat": False, "outward_door": False},

    "Whole-Body-Coordination/task1": {"primary_prompts": ["office chair", "chair"], "secondary_prompts": ["desk"], "ideal_cy": 0.54, "is_multistage": False, "needs_floor_squat": False, "outward_door": False},
    "Whole-Body-Coordination/task2": {"primary_prompts": ["hourglass"], "secondary_prompts": ["drawer"], "ideal_cy": 0.48, "is_multistage": True, "needs_floor_squat": True, "outward_door": True},
    "Whole-Body-Coordination/task3": {"primary_prompts": ["bottle"], "secondary_prompts": ["trash bin"], "ideal_cy": 0.44, "is_multistage": True, "needs_floor_squat": False, "outward_door": False},
    "Whole-Body-Coordination/task4": {"primary_prompts": ["bottle"], "secondary_prompts": ["trash bin"], "ideal_cy": 0.48, "is_multistage": True, "needs_floor_squat": False, "outward_door": False},
    "Whole-Body-Coordination/task5": {"primary_prompts": ["bottle", "yogurt bottle"], "secondary_prompts": ["bottle"], "ideal_cy": 0.72, "is_multistage": False, "needs_floor_squat": True, "outward_door": False},
    "Whole-Body-Coordination/task6": {"primary_prompts": ["cart", "hand truck"], "secondary_prompts": ["garage", "wall"], "ideal_cy": 0.54, "is_multistage": False, "needs_floor_squat": False, "outward_door": False},

    "Bimanual-Coordination/task1": {"primary_prompts": ["box", "cargo box"], "secondary_prompts": ["hand truck", "cart"], "ideal_cy": 0.46, "is_multistage": True, "needs_floor_squat": False, "outward_door": False},
    "Bimanual-Coordination/task2": {"primary_prompts": ["stool"], "secondary_prompts": ["stool"], "ideal_cy": 0.62, "is_multistage": False, "needs_floor_squat": True, "outward_door": False},
    "Bimanual-Coordination/task3": {"primary_prompts": ["green box", "box"], "secondary_prompts": ["shelf"], "ideal_cy": 0.48, "is_multistage": True, "needs_floor_squat": True, "outward_door": False},
    "Bimanual-Coordination/task4": {"primary_prompts": ["box", "storage box"], "secondary_prompts": ["box"], "ideal_cy": 0.68, "is_multistage": False, "needs_floor_squat": True, "outward_door": False},
    "Bimanual-Coordination/task5": {"primary_prompts": ["green box", "box"], "secondary_prompts": ["table"], "ideal_cy": 0.54, "is_multistage": True, "needs_floor_squat": False, "outward_door": False},
    "Bimanual-Coordination/task6": {"primary_prompts": ["cardboard box", "box"], "secondary_prompts": ["table"], "ideal_cy": 0.46, "is_multistage": True, "needs_floor_squat": True, "outward_door": False},

    "Postural-Adaptation/task1": {"primary_prompts": ["mug", "cup"], "secondary_prompts": ["shelf", "table"], "ideal_cy": 0.46, "is_multistage": True, "needs_floor_squat": True, "outward_door": False},
    "Postural-Adaptation/task2": {"primary_prompts": ["can", "soda can"], "secondary_prompts": ["shelf"], "ideal_cy": 0.48, "is_multistage": True, "needs_floor_squat": True, "outward_door": False},
    "Postural-Adaptation/task3": {"primary_prompts": ["can", "soda can"], "secondary_prompts": ["shelf"], "ideal_cy": 0.54, "is_multistage": True, "needs_floor_squat": False, "outward_door": False},
    "Postural-Adaptation/task4": {"primary_prompts": ["basket", "shopping basket"], "secondary_prompts": ["basket"], "ideal_cy": 0.70, "is_multistage": False, "needs_floor_squat": True, "outward_door": False},
    "Postural-Adaptation/task5": {"primary_prompts": ["brush", "scrub brush"], "secondary_prompts": ["cart", "shelf"], "ideal_cy": 0.42, "is_multistage": True, "needs_floor_squat": True, "outward_door": False},
    "Postural-Adaptation/task6": {"primary_prompts": ["watering can", "kettle"], "secondary_prompts": ["table"], "ideal_cy": 0.73, "is_multistage": True, "needs_floor_squat": True, "outward_door": False},

    "Long-Horizon-Execution/task1": {"primary_prompts": ["plunger", "toilet"], "secondary_prompts": ["toilet"], "ideal_cy": 0.64, "is_multistage": True, "needs_floor_squat": True, "outward_door": True},
    "Long-Horizon-Execution/task2": {"primary_prompts": ["drawer", "bottle", "green box"], "secondary_prompts": ["table", "green box"], "ideal_cy": 0.56, "is_multistage": True, "needs_floor_squat": False, "outward_door": True},
    "Long-Horizon-Execution/task3": {"primary_prompts": ["soap bottle", "bottle", "cabinet"], "secondary_prompts": ["cabinet"], "ideal_cy": 0.46, "is_multistage": True, "needs_floor_squat": True, "outward_door": True},
    "Long-Horizon-Execution/task4": {"primary_prompts": ["bottle", "fridge"], "secondary_prompts": ["fridge"], "ideal_cy": 0.42, "is_multistage": True, "needs_floor_squat": False, "outward_door": True},
    "Long-Horizon-Execution/task5": {"primary_prompts": ["candle", "mug", "drawer"], "secondary_prompts": ["bowl", "drawer"], "ideal_cy": 0.52, "is_multistage": True, "needs_floor_squat": False, "outward_door": True},
    "Long-Horizon-Execution/task6": {"primary_prompts": ["drawer", "can", "soda can"], "secondary_prompts": ["drawer"], "ideal_cy": 0.60, "is_multistage": True, "needs_floor_squat": False, "outward_door": True},
}


class EpisodeVisualRescueAgent36:
    """Combines SAM 3 2D visual grounding + Cosmos-Reason2-2B VLM diagnosis + strictly On-Manifold T_perp actuation across 36 tasks."""

    def __init__(
        self,
        plan_json: Path | None = None,
        sam3_port: int = 18832,
        vlm_device: str = "cuda:0",
        enable_vlm: bool = True,
    ) -> None:
        self.plan = json.loads(plan_json.read_text()) if (plan_json and plan_json.exists()) else {"tasks": {}}
        self.sam3 = Sam3Client(("127.0.0.1", sam3_port))
        self.projector = SemanticManifoldProjector()
        self.vlm_device = vlm_device
        self.enable_vlm = enable_vlm
        self.vlm = None
        self.proc = None
        self.vlm_calls = 0
        self.sam3_calls = 0

        self.vlm_http_url: str | None = None
        self._no_proxy_opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
        if enable_vlm:
            try:
                with self._no_proxy_opener.open("http://127.0.0.1:18833/health", timeout=1.5) as resp:
                    if resp.status == 200:
                        self.vlm_http_url = "http://127.0.0.1:18833/diagnose"
            except Exception:
                self.vlm_http_url = None
            if self.vlm_http_url is None:
                self.proc = AutoProcessor.from_pretrained(VLM_PATH)
                self.vlm = AutoModelForImageTextToText.from_pretrained(
                    VLM_PATH, dtype=torch.bfloat16, device_map=vlm_device
                ).eval()

    def get_task_cfg(self, task_id: str) -> dict[str, Any]:
        base = dict(DEFAULT_36TASK_META.get(task_id, {
            "primary_prompts": ["object"],
            "secondary_prompts": ["table"],
            "ideal_cy": 0.50,
            "is_multistage": False,
            "needs_floor_squat": False,
            "outward_door": False,
        }))
        override = self.plan.get("tasks", {}).get(task_id, {})
        base.update(override)
        return base

    def ground_target(self, ego_rgb_u8: np.ndarray, prompts: list[str]) -> dict[str, Any]:
        self.sam3_calls += 1
        try:
            rep = self.sam3.call({"image": ego_rgb_u8, "prompts": prompts})
        except Exception:
            return {"visible": False, "prompt": "", "score": 0.0, "cx": 0.5, "cy": 0.55, "area_frac": 0.0, "y_max": 0.55}

        h, w = ego_rgb_u8.shape[:2]
        tot_px = float(h * w)
        best: dict[str, Any] | None = None
        for p in prompts:
            for sc, pm in rep.get("results", {}).get(p, []):
                m = unpack_mask(pm)
                area = int(m.sum())
                af = area / tot_px
                if area < 30 or af > 0.58:
                    continue
                ys, xs = np.where(m)
                cand = {
                    "visible": True,
                    "prompt": p,
                    "score": float(sc),
                    "cx": float(xs.mean() / w),
                    "cy": float(ys.mean() / h),
                    "area_frac": round(af, 5),
                    "y_min": float(ys.min() / h),
                    "y_max": float(ys.max() / h),
                }
                if best is None or cand["score"] > best["score"]:
                    best = cand
        if best is None:
            return {"visible": False, "prompt": "", "score": 0.0, "cx": 0.5, "cy": 0.55, "area_frac": 0.0, "y_max": 0.55}
        return best

    def analyze_onboard_substage(
        self,
        task_id: str,
        snap_list: list[tuple],
        fail_rgb_u8: np.ndarray,
    ) -> dict[str, Any]:
        tcfg = self.get_task_cfg(task_id)
        p_prompts = tcfg["primary_prompts"]
        n = len(snap_list)
        metas = [s[5] for s in snap_list]

        idx_early = min(2, n - 1)
        g_early = self.ground_target(snap_list[idx_early][2], p_prompts)

        win = 10
        stall_idx = max(3, n - 22)
        if n > win + 4:
            disps = [
                float(np.linalg.norm(metas[i + win]["p_xy"] - metas[i]["p_xy"]))
                + abs(float(metas[i + win]["p_z"] - metas[i]["p_z"]))
                + 0.7 * float(np.linalg.norm(metas[i + win]["w_vec"] - metas[i]["w_vec"]))
                for i in range(n - win)
            ]
            peak_i = int(np.argmax(disps)) if disps else 0
            for i in range(max(2, peak_i), len(disps)):
                if disps[i] < 0.068:
                    stall_idx = i
                    break

        closed_indices = [i for i, m in enumerate(metas) if (m["lhc"] > 0.40 or m["rhc"] > 0.40) and i >= 4]
        had_hand_engagement = False
        if closed_indices:
            c0, c1 = closed_indices[0], closed_indices[-1]
            wrist_pull = float(np.linalg.norm(metas[c1]["w_vec"] - metas[max(0, c0 - 3)]["w_vec"]))
            base_shift = float(np.linalg.norm(metas[c1]["p_xy"] - metas[max(0, c0 - 3)]["p_xy"]))
            if wrist_pull > 0.055 or base_shift > 0.045:
                had_hand_engagement = True

        max_tilt = max((float(m["tilt"]) for m in metas), default=0.0)
        min_pz = min((float(m["p_z"]) for m in metas), default=0.79)
        entered_squat_workspace = bool(tcfg["needs_floor_squat"]) and (max_tilt >= 18.0 or min_pz <= 0.755 or n >= 28)

        object_lifted = False
        if closed_indices and (metas[-1]["lhc"] > 0.45 or metas[-1]["rhc"] > 0.45) and metas[-1]["p_z"] > 0.72:
            g_fail = self.ground_target(fail_rgb_u8, p_prompts)
            if g_early["visible"] and g_fail["visible"]:
                vis_disp = float(np.hypot(g_fail["cx"] - g_early["cx"], g_fail["cy"] - g_early["cy"]))
                if vis_disp > 0.24 or (g_fail["area_frac"] / max(1e-5, g_early["area_frac"])) > 2.2:
                    object_lifted = True

        return {
            "g_early": g_early,
            "stall_idx": stall_idx,
            "had_hand_engagement": had_hand_engagement,
            "entered_squat_workspace": entered_squat_workspace,
            "object_lifted": object_lifted,
        }

    def query_vlm_diagnosis(
        self,
        task_prompt: str,
        anc_rgb_u8: np.ndarray,
        fail_rgb_u8: np.ndarray,
        g_anc: dict[str, Any],
        meta_anc: dict[str, Any],
        cf_reason: str,
        in_workspace_mode: bool,
    ) -> dict[str, Any]:
        if not self.enable_vlm or (self.vlm_http_url is None and (self.vlm is None or self.proc is None)):
            return {}
        self.vlm_calls += 1
        im_a = Image.fromarray(cv2.resize(anc_rgb_u8, (224, 224), interpolation=cv2.INTER_AREA))
        im_f = Image.fromarray(cv2.resize(fail_rgb_u8, (224, 224), interpolation=cv2.INTER_AREA))
        txt_prompt = (
            "Task: %s\nFailure: %s, in_workspace=%s, pelvis_z=%.2fm. SAM3 target: visible=%s, cx=%.2f, cy=%.2f.\nPrescribe stance adjustment in strict JSON: " % (task_prompt, cf_reason, in_workspace_mode, meta_anc["p_z"], g_anc["visible"], g_anc["cx"], g_anc["cy"]) +
            "{\"action\":\"fine_manifold\"|\"step_closer\"|\"step_back\"|\"turn_align\", "
            "\"dx_cm\":int(-13..14), \"dy_cm\":int(-10..10), \"dyaw_deg\":int(-18..18)}"
        )
        if self.vlm_http_url is not None:
            try:
                ba, bf = io.BytesIO(), io.BytesIO()
                im_a.save(ba, format="JPEG", quality=92)
                im_f.save(bf, format="JPEG", quality=92)
                payload = json.dumps({
                    "txt_prompt": txt_prompt,
                    "anc_b64": base64.b64encode(ba.getvalue()).decode("ascii"),
                    "fail_b64": base64.b64encode(bf.getvalue()).decode("ascii"),
                }).encode("utf-8")
                req = urllib.request.Request(self.vlm_http_url, data=payload, headers={"Content-Type": "application/json"}, method="POST")
                with self._no_proxy_opener.open(req, timeout=20.0) as resp:
                    return json.loads(resp.read().decode("utf-8")).get("result", {})
            except Exception:
                return {}
        msgs = [{
            "role": "user",
            "content": [
                {"type": "image", "image": im_a},
                {"type": "image", "image": im_f},
                {"type": "text", "text": txt_prompt},
            ],
        }]
        chat = self.proc.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        inp = self.proc(text=[chat], images=[im_a, im_f], return_tensors="pt").to(self.vlm_device)
        with torch.inference_mode():
            out = self.vlm.generate(**inp, max_new_tokens=44, do_sample=False)
        raw = self.proc.batch_decode(out[:, inp.input_ids.shape[1]:], skip_special_tokens=True)[0]
        m = re.search(r"\{.*\}", raw, flags=re.DOTALL)
        if m:
            try:
                return json.loads(m.group(0))
            except Exception:
                return {"raw": raw[:80]}
        return {"raw": raw[:80]}

    def select_causal_anchor(
        self,
        task_id: str,
        snap_list: list[tuple],
        fail_rgb_u8: np.ndarray,
        cf_reason: str,
        anchors_used: int,
        prev_anchor_idx: int = -1,
    ) -> tuple[int, dict[str, Any], bool]:
        n = len(snap_list)
        tcfg = self.get_task_cfg(task_id)
        p_prompts = tcfg["primary_prompts"]
        s_prompts = tcfg["secondary_prompts"]

        if cf_reason == "fall_down":
            idx = max(1, n - 12)
            return idx, self.ground_target(snap_list[idx][2], p_prompts), True

        phase = self.analyze_onboard_substage(task_id, snap_list, fail_rgb_u8)
        g_early = phase["g_early"]
        stall_idx = phase["stall_idx"]

        preserve_progress_first = (
            phase["object_lifted"]
            or phase["entered_squat_workspace"]
            or (bool(tcfg["is_multistage"]) and phase["had_hand_engagement"])
        )

        if preserve_progress_first:
            if anchors_used == 0:
                back = 20 if cf_reason == "stance_deadlock" else 32
                idx = max(2, min(n - back, stall_idx - 6)) if n > back + 3 else max(2, stall_idx - 6)
                prompts_use = s_prompts if phase["object_lifted"] else p_prompts
                return idx, self.ground_target(snap_list[idx][2], prompts_use), True
            idx = min(2, n - 1)
            return idx, g_early, False

        if anchors_used == 0:
            idx = min(2, n - 1)
            return idx, g_early, False
        idx = max(3, min(n - 12, stall_idx - 7))
        if abs(idx - prev_anchor_idx) <= 3:
            idx = max(3, min(n - 8, n // 2))
        return idx, self.ground_target(snap_list[idx][2], p_prompts), True

    def propose_rescue_candidates(
        self,
        *,
        env,
        task_id: str,
        task_prompt: str,
        anc_rgb_u8: np.ndarray,
        fail_rgb_u8: np.ndarray,
        anc_prop16: np.ndarray,
        meta_anc: dict[str, Any],
        g_anc: dict[str, Any],
        stage1_done: bool,
        base_flows: np.ndarray,
        manifold,
        critic,
        cf_reason: str,
        critic_device: str = "cuda:0",
        seed: int = 0,
    ) -> tuple[list[tuple[np.ndarray, np.ndarray | None, str]], dict[str, Any]]:
        tcfg = self.get_task_cfg(task_id)
        in_workspace_mode = bool(stage1_done)
        vlm_out = self.query_vlm_diagnosis(
            task_prompt=task_prompt,
            anc_rgb_u8=anc_rgb_u8,
            fail_rgb_u8=fail_rgb_u8,
            g_anc=g_anc,
            meta_anc=meta_anc,
            cf_reason=cf_reason,
            in_workspace_mode=in_workspace_mode,
        )

        ideal_cy = float(tcfg.get("ideal_cy", 0.50))
        gain = float(tcfg.get("manifold_gain", 1.0))
        if g_anc["visible"]:
            err_x = float(g_anc["cx"] - 0.50)
            err_y = float(ideal_cy - g_anc["cy"])
            dyaw_sam = float(np.clip(-30.0 * err_x, -17.0, 17.0))
            dy_sam = float(np.clip(-0.22 * err_x, -0.10, 0.10))
            if bool(tcfg.get("outward_door", False)) and not in_workspace_mode:
                dx_sam = -0.075 if g_anc["cy"] > (ideal_cy + 0.04) else +0.065
            elif g_anc["y_max"] > 0.93:
                dx_sam = -0.105
            else:
                raw_dx = 0.55 * err_y
                if abs(raw_dx) < 0.085:
                    raw_dx = 0.105 if err_y >= -0.02 else -0.095
                dx_sam = float(np.clip(raw_dx, -0.13, 0.145))
        else:
            dyaw_sam, dy_sam, dx_sam = 0.0, 0.0, -0.095

        vlm_dx = float(np.clip(float(vlm_out.get("dx_cm", 0.0)) * 0.01, -0.14, 0.14)) if isinstance(vlm_out.get("dx_cm"), (int, float)) else dx_sam
        vlm_dy = float(np.clip(float(vlm_out.get("dy_cm", 0.0)) * 0.01, -0.10, 0.10)) if isinstance(vlm_out.get("dy_cm"), (int, float)) else dy_sam
        vlm_yaw = float(np.clip(float(vlm_out.get("dyaw_deg", 0.0)), -17.0, 17.0)) if isinstance(vlm_out.get("dyaw_deg"), (int, float)) else dyaw_sam
        if abs(vlm_dx) < 0.02:
            vlm_dx = dx_sam

        dx_cmd = float(np.clip((0.76 * dx_sam + 0.24 * vlm_dx) * gain, -0.145, 0.15))
        dy_cmd = float(np.clip((0.78 * dy_sam + 0.22 * vlm_dy) * gain, -0.105, 0.105))
        dyaw_cmd = float(np.clip((0.78 * dyaw_sam + 0.22 * vlm_yaw) * gain, -17.5, 17.5))

        cands: list[tuple[np.ndarray, np.ndarray | None, str]] = []
        if cf_reason == "fall_down":
            if critic is not None:
                cbf_r = critic.project_50hz_latent_cbf(
                    ego_rgb_u8=anc_rgb_u8,
                    prop_hist_16=anc_prop16,
                    rem_chunk=base_flows[0],
                    manifold=manifold,
                    device=critic_device,
                )
                cands.append((cbf_r["cbf_chunk"], None, "agent_cbf_stabilize"))
            else:
                cands.append((coldstart_equilibrium_blend(base_flows[0], manifold), None, "agent_eq_stabilize"))

        # 100% Strictly On-Manifold T_perp semantic projections (zero frozen-arm planner bridges!)
        alpha_sem = self.projector.project(dx_m=dx_cmd, dy_m=dy_cmd, dyaw_deg=dyaw_cmd, max_norm=2.55)
        alt_dx = -0.095 if dx_cmd > 0.0 else +0.11
        alpha_alt = self.projector.project(dx_m=alt_dx, dy_m=dy_cmd, dyaw_deg=dyaw_cmd, max_norm=2.50)

        c_sem_tan = manifold.synthesize_steered_chunk_np(base_flows[0], alpha_sem)
        c_alt_tan = manifold.synthesize_steered_chunk_np(base_flows[min(1, len(base_flows) - 1)], alpha_alt)

        if critic is not None:
            opt_r = critic.optimize_tangent_steering(
                ego_rgb_u8=anc_rgb_u8,
                prop_hist_16=anc_prop16,
                base_flow_chunks=base_flows,
                manifold=manifold,
                seed_alphas=[alpha_sem, alpha_alt],
                num_particles=24,
                grad_steps=18,
                top_k_proposals=3,
                seed=seed,
                device=critic_device,
            )
            cands.append((c_sem_tan, alpha_sem, "agent_sem_manifold"))
            if len(opt_r["top_chunks"]) > 0:
                cands.append((opt_r["top_chunks"][0], opt_r["top_alphas"][0], "agent_vphi_tan0"))
            cands.append((c_alt_tan, alpha_alt, "agent_alt_manifold"))
            if len(opt_r["top_chunks"]) > 1:
                cands.append((opt_r["top_chunks"][1], opt_r["top_alphas"][1], "agent_vphi_tan1"))
        else:
            rng = np.random.default_rng(seed)
            als = manifold.sample_antithetic_orthogonal_alphas(rng, num_pairs=2, radius_range=(2.05, 2.75))
            cands.append((c_sem_tan, alpha_sem, "agent_sem_manifold"))
            cands.append((c_alt_tan, alpha_alt, "agent_alt_manifold"))
            cands.append((manifold.synthesize_steered_chunk_np(base_flows[min(2, len(base_flows) - 1)], als[0]), als[0], "agent_ortho_tan0"))
            cands.append((manifold.synthesize_steered_chunk_np(base_flows[min(3, len(base_flows) - 1)], -0.85 * alpha_sem), -0.85 * alpha_sem, "agent_sem_opp"))

        max_k = int(self.plan.get("max_branches_per_anchor", 3))
        if in_workspace_mode:
            max_k = max(max_k, 4)

        diag = {
            "sam3": g_anc,
            "in_workspace_mode": in_workspace_mode,
            "vlm_action": vlm_out.get("action", "fused"),
            "cmd": {"dx_m": round(dx_cmd, 3), "dy_m": round(dy_cmd, 3), "dyaw_deg": round(dyaw_cmd, 1)},
        }
        return cands[:max_k], diag
