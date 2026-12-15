"""Raspberry Pi CSI (ov5647) + Hailo-8 Motion-Lock Gimbal Tracker."""
import os
import sys
import time
import json
import queue
import argparse
import threading
from datetime import datetime
from pathlib import Path
import cv2
import numpy as np

from picamera2 import Picamera2

# ==========================================
# КОНФІГУРАЦІЯ МОДЕЛЕЙ ТА ГЕОМЕТРІЇ ПІДВІСУ
# ==========================================
COCO_CLASSES = [
    (0, "person"),
    (14, "bird"),
    (4, "airplane"),
    (32, "sports ball"),
    (67, "cell phone"),
]

HAILO_MODELS = {
    "coco": {
        "label": "Hailo-8: YOLOv8n COCO",
        "path": "/usr/local/hailo/resources/models/hailo8/yolov8n.hef",
        "target_class": 0,
        "conf": 0.45,
    },
    "custom": {
        "label": "Hailo-8: Custom Model (best.hef)",
        "path": os.path.expanduser("~/best.hef"),
        "target_class": 0,
        "conf": 0.28,
    },
    "ensemble": {
        "label": "Hailo-8: Mavic+TomSmail Ensemble",
        "path": os.path.expanduser("~/mavic_first_tomsmail_hailo8_opt2_calib1024.hef"),
        "target_class": None,
        "conf": 0.25,
        "mode": "ensemble",
        "post_root": os.path.expanduser("~/hardware_test"),
    },
}

NMS_IOU_THRESHOLD = 0.45
DATASET_DIR = os.path.expanduser("~/dataset_raw")

# Кут огляду камери ov5647 (~53.5° по горизонталі, ~41.4° по вертикалі)
BASE_FOV_PAN = 53.5
BASE_FOV_TILT = 41.4

PAN_MIN, PAN_MAX = -75.0, 75.0
TILT_MIN, TILT_MAX = -10.0, 80.0
HOME_PAN = 0.0
HOME_TILT = 15.0

INVERT_PAN = False
INVERT_TILT = False
AIM_OFFSET_Y = 0.0

MIN_DZ_RATIO = 0.012
MAX_DZ_RATIO = 0.040

# Параметри часової узгодженості (Track-Before-Detect / Consistency)
CONSISTENCY_WINDOW = 8       # Довжина вікна історії кадрів (N)
CONSISTENCY_MIN_HITS = 4     # Мінімум влучань для підтвердження цілі (M з N)
CONSISTENCY_MAX_AGE = 0.35   # Макс. вік історії для підрахунку влучань (сек)



def _letterbox_rgb(image_rgb, size):
    h, w = image_rgb.shape[:2]
    r = min(size / h, size / w)
    nh, nw = round(h * r), round(w * r)
    x = np.full((size, size, 3), 114, np.uint8)
    top = (size - nh) // 2
    left = (size - nw) // 2
    x[top:top + nh, left:left + nw] = cv2.resize(image_rgb, (nw, nh), interpolation=cv2.INTER_AREA)
    return x[None], r, left, top


def _decode_ensemble_heads(heads, size):
    boxes, scores = [], []
    for i, stride in enumerate((8, 16, 32)):
        reg = np.asarray(heads[2 * i], np.float32)
        cls = np.asarray(heads[2 * i + 1], np.float32)
        if reg.ndim == 4:
            reg = reg[0]
            cls = cls[0]
        h, w, c = reg.shape
        if (h, w) != (size // stride, size // stride):
            raise ValueError(f"Expected NHWC output at stride {stride}, got {(h, w)}")
        bins = c // 4
        if bins > 1:
            r = reg.reshape(h, w, 4, bins)
            r = np.exp(r - r.max(axis=-1, keepdims=True))
            r = r / r.sum(axis=-1, keepdims=True)
            dist = (r * np.arange(bins)).sum(axis=-1)
        else:
            dist = reg
        yy, xx = np.mgrid[:h, :w]
        center = np.stack((xx + 0.5, yy + 0.5), axis=-1)
        xyxy = np.concatenate((center - dist[..., :2], center + dist[..., 2:]), axis=-1) * stride
        boxes.append(xyxy.reshape(-1, 4))
        scores.append((1.0 / (1.0 + np.exp(-np.clip(cls, -80, 80)))).reshape(-1, cls.shape[-1]))
    return np.concatenate(boxes), np.concatenate(scores)


def _ensemble_nms(detections, iou=0.5, limit=300):
    d = np.asarray(detections, np.float32).reshape(-1, 6)
    if not len(d):
        return d
    order = np.argsort(-d[:, 4])
    keep = []
    while len(order) and len(keep) < limit:
        j = order[0]
        keep.append(j)
        rest = order[1:]
        lt = np.maximum(d[j, :2], d[rest, :2])
        rb = np.minimum(d[j, 2:4], d[rest, 2:4])
        inter = np.maximum(rb - lt, 0).prod(axis=1)
        area = np.maximum(d[:, 2:4] - d[:, :2], 0).prod(axis=1)
        overlap = inter / np.maximum(area[j] + area[rest] - inter, 1e-9)
        order = rest[(overlap <= iou) | (d[rest, 5] != d[j, 5])]
    return d[keep]


class HailoCameraDetector:
    """Апаратний інференс на Hailo-8 із захопленням кадру з CSI-камери (ov5647)."""
    def __init__(self, profile_key="coco", width=1280, height=960):
        for name in ("hailo-apps", "ai_apps"):
            folder = Path.home() / name
            if folder.is_dir() and str(folder) not in sys.path:
                sys.path.insert(0, str(folder))
        from hailo_apps.python.core.common.hailo_inference import HailoInfer

        self.width = width
        self.height = height
        self.profile_key = profile_key if profile_key in HAILO_MODELS else "coco"
        if not os.path.exists(HAILO_MODELS[self.profile_key]["path"]):
            self.profile_key = "coco"

        cfg = HAILO_MODELS[self.profile_key]
        self.model_path = cfg["path"]
        if not os.path.isfile(self.model_path):
            raise FileNotFoundError(f"Hailo HEF not found: {self.model_path}")

        self.label = cfg["label"]
        self.conf_thresh = cfg["conf"]

        self.coco_idx = 0
        self.is_ensemble = (cfg.get("mode") == "ensemble")
        if self.is_ensemble:
            self.target_class, self.target_class_name = None, "drone"
        elif self.profile_key == "custom":
            self.target_class, self.target_class_name = cfg["target_class"], "drone"
        else:
            self.target_class, self.target_class_name = COCO_CLASSES[self.coco_idx]
        self.next_id = 1
        self.prev_tracks = []

        self._lock = threading.Lock()
        self.latest_frame = None
        self.latest_boxes = []
        self.latest_ts = 0.0
        self.det_seq = 0
        self.det_fps = 0.0
        self.lamp_filter = (self.profile_key != "coco")
        self.lamp_filtered_count = 0
        self.running = True

        self.engine = None
        self._ens_vdevice = None
        self._ens_pipe = None
        self._ens_act = None
        self._ens_layers = None

        print(f"[*] Завантаження Hailo HEF: {self.model_path} ...")
        if self.is_ensemble:
            from hailo_platform import (
                HEF, VDevice, ConfigureParams, HailoStreamInterface,
                InputVStreamParams, OutputVStreamParams, InferVStreams,
                FormatType, HailoSchedulingAlgorithm,
            )
            post_root = Path(cfg["post_root"])
            self._ens_layers = []
            for m_name, m_size in (("mavic_first", 416), ("tomsmail", 640)):
                hn = json.loads((post_root / f"{m_name}_hn.json").read_text(encoding="utf-8-sig"))
                self._ens_layers.append((m_name, m_size, hn["net_params"]["output_layers_order"]))

            hef = HEF(self.model_path)
            vp = VDevice.create_params()
            vp.scheduling_algorithm = HailoSchedulingAlgorithm.NONE
            self._ens_vdevice = VDevice(vp)
            cp = ConfigureParams.create_from_hef(hef, interface=HailoStreamInterface.PCIe)
            for group in cp.values():
                for np_ in group.network_params_by_name.values():
                    np_.batch_size = 1
            ng = self._ens_vdevice.configure(hef, cp)[0]
            inp_p = InputVStreamParams.make_from_network_group(ng, quantized=True, format_type=FormatType.UINT8, timeout_ms=10000)
            out_p = OutputVStreamParams.make_from_network_group(ng, quantized=False, format_type=FormatType.FLOAT32, timeout_ms=10000)
            self._ens_pipe = InferVStreams(ng, inp_p, out_p)
            self._ens_pipe.__enter__()
            self._ens_act = ng.activate()
            self._ens_act.__enter__()
            self.in_h, self.in_w = 640, 640
        else:
            self.engine = HailoInfer(self.model_path, batch_size=1, output_type="FLOAT32")
            self.in_h, self.in_w, _ = self.engine.get_input_shape()

        self.picam2 = Picamera2()
        cam_config = self.picam2.create_video_configuration(
            main={"size": (width, height), "format": "RGB888"},
            controls={"FrameRate": 30},
            buffer_count=4,
        )
        self.picam2.configure(cam_config)
        self.picam2.start()
        try:
            self.picam2.set_controls({"AeExposureMode": 1})
        except Exception:
            pass
        print(f"[+] ov5647 + Hailo-8 запущено у {width}x{height} (вхід NPU {self.in_w}x{self.in_h})")

        self._thread = threading.Thread(target=self._capture_loop, daemon=True)
        self._thread.start()

    def cycle_coco_class(self):
        if self.profile_key != "coco":
            return
        self.coco_idx = (self.coco_idx + 1) % len(COCO_CLASSES)
        self.target_class, self.target_class_name = COCO_CLASSES[self.coco_idx]
        self.prev_tracks = []
        print(f"[*] Цільовий клас змінено: {self.target_class} ({self.target_class_name})")

    def _parse_hailo_output(self, output):
        cand_xywh, cand_scores, cand_items = [], [], []

        def collect_rows(rows_arr, cls_i):
            rows = np.asarray(rows_arr)
            if rows.ndim == 4 and rows.shape[0] == 1:
                rows = rows[0]
            if rows.ndim == 3:
                rows = rows[0]
            if rows.ndim != 2:
                return
            if rows.shape[0] == 5 and rows.shape[1] != 5:
                rows = rows.T
            if rows.shape[1] < 5:
                return
            for ymin, xmin, ymax, xmax, score in rows[:, :5]:
                score_f = float(score)
                if score_f < self.conf_thresh or not np.isfinite([ymin, xmin, ymax, xmax, score]).all():
                    continue
                x1 = max(0, min(self.width - 1, int(xmin * self.width)))
                y1 = max(0, min(self.height - 1, int(ymin * self.height)))
                x2 = max(0, min(self.width - 1, int(xmax * self.width)))
                y2 = max(0, min(self.height - 1, int(ymax * self.height)))
                if (x2 - x1) < 4 or (y2 - y1) < 4:
                    continue
                cand_xywh.append([x1, y1, x2 - x1, y2 - y1])
                cand_scores.append(score_f)
                cand_items.append({"xyxy": [x1, y1, x2, y2], "conf": score_f, "cls": cls_i})

        if isinstance(output, (list, tuple)):
            if len(output) == 1 and isinstance(output[0], (list, tuple)):
                output = output[0]
            if self.target_class is not None:
                if 0 <= self.target_class < len(output):
                    collect_rows(output[self.target_class], self.target_class)
            else:
                for cls_i, arr in enumerate(output):
                    collect_rows(arr, cls_i)
        else:
            cls_i = 0 if self.target_class is None else self.target_class
            collect_rows(output, cls_i)

        if not cand_xywh:
            return []
        idxs = cv2.dnn.NMSBoxes(cand_xywh, cand_scores, self.conf_thresh, NMS_IOU_THRESHOLD)
        if len(idxs) == 0:
            return []
        return [cand_items[int(i)] for i in np.array(idxs).flatten()]

    def _assign_ids(self, raw_boxes):
        now = time.time()
        assigned = []
        used_prev = set()
        max_dist = self.width * 0.22
        alpha = 0.45

        for rb in raw_boxes:
            x1, y1, x2, y2 = rb["xyxy"]
            cx, cy = 0.5 * (x1 + x2), 0.5 * (y1 + y2)
            w_cur, h_cur = max(1.0, x2 - x1), max(1.0, y2 - y1)
            area_cur = w_cur * h_cur

            best_id = None
            best_score = 1e9
            best_prev = None
            best_idx = -1

            for idx, prev in enumerate(self.prev_tracks):
                if idx in used_prev:
                    continue
                px1, py1, px2, py2 = prev["xyxy"]
                w_prv, h_prv = max(1.0, px2 - px1), max(1.0, py2 - py1)
                area_prv = w_prv * h_prv

                area_ratio = area_cur / area_prv
                if area_ratio < 0.40 or area_ratio > 2.50:
                    continue

                dt_prev = float(np.clip(now - prev.get("ts", now), 0.0, 0.35))
                vx_prv, vy_prv = prev.get("vel", (0.0, 0.0))
                pred_x = 0.5 * (px1 + px2) + vx_prv * dt_prev
                pred_y = 0.5 * (py1 + py2) + vy_prv * dt_prev

                dist = float(np.hypot(cx - pred_x, cy - pred_y))
                if dist > max_dist:
                    continue

                size_diff = abs(w_cur - w_prv) + abs(h_cur - h_prv)
                cost = dist + 0.5 * size_diff
                if cost < best_score:
                    best_score = cost
                    best_id = prev["id"]
                    best_idx = idx
                    best_prev = prev

            cur_xyxy = np.array([x1, y1, x2, y2], dtype=np.float32)
            if best_id is None:
                best_id = self.next_id
                self.next_id += 1
                history = [(cx, cy, now)]
                vel = (0.0, 0.0)
            else:
                used_prev.add(best_idx)
                cur_xyxy = alpha * cur_xyxy + (1.0 - alpha) * best_prev["xyxy"]
                scx = 0.5 * (cur_xyxy[0] + cur_xyxy[2])
                scy = 0.5 * (cur_xyxy[1] + cur_xyxy[3])

                prev_hist = list(best_prev.get("history", []))
                if len(prev_hist) >= 2:
                    x_m2, y_m2, _ = prev_hist[-2]
                    x_m1, y_m1, _ = prev_hist[-1]
                    v1x, v1y = x_m1 - x_m2, y_m1 - y_m2
                    v2x, v2y = scx - x_m1, scy - y_m1
                    n1, n2 = float(np.hypot(v1x, v1y)), float(np.hypot(v2x, v2y))
                    if n1 > 5.0 and n2 > 5.0:
                        cos_ang = (v1x * v2x + v1y * v2y) / (n1 * n2)
                        if cos_ang < -0.985:
                            prev_hist = []

                history = (prev_hist + [(scx, scy, now)])[-CONSISTENCY_WINDOW:]
                if len(history) >= 2:
                    dt_v = max(1e-3, history[-1][2] - history[-2][2])
                    nvx = (history[-1][0] - history[-2][0]) / dt_v
                    nvy = (history[-1][1] - history[-2][1]) / dt_v
                    pvx, pvy = best_prev.get("vel", (nvx, nvy))
                    vel = (0.6 * nvx + 0.4 * pvx, 0.6 * nvy + 0.4 * pvy)
                else:
                    vel = (0.0, 0.0)

            recent_hits = sum(1 for (_, _, t_pt) in history if (now - t_pt) <= CONSISTENCY_MAX_AGE)
            confirmed = (recent_hits >= CONSISTENCY_MIN_HITS)

            assigned.append({
                "id": best_id,
                "xyxy": cur_xyxy,
                "conf": rb["conf"],
                "cls": rb["cls"],
                "ts": now,
                "history": history,
                "vel": vel,
                "hits": recent_hits,
                "confirmed": confirmed,
            })

        kept_prev = [
            p for idx, p in enumerate(self.prev_tracks)
            if idx not in used_prev and (now - p.get("ts", 0.0)) < 0.40
        ]
        self.prev_tracks = assigned + kept_prev
        return assigned

    def _infer_ensemble(self, image_rgb):
        x416, r416, l416, t416 = _letterbox_rgb(image_rgb, 416)
        x640, r640, l640, t640 = _letterbox_rgb(image_rgb, 640)
        outputs = self._ens_pipe.infer({
            "mavic_first/input_layer1": x416,
            "tomsmail/input_layer1": x640,
        })
        geom = {"mavic_first": (r416, l416, t416), "tomsmail": (r640, l640, t640)}
        rows = []
        for m_name, m_size, layer_names in self._ens_layers:
            boxes, scores = _decode_ensemble_heads([outputs[n] for n in layer_names], m_size)
            if m_name == "mavic_first":
                indices = np.argsort(-scores[:, 0])[:300]
                boxes = boxes[indices]
                scores = scores[indices]
            labels = scores.argmax(axis=1)
            best = scores.max(axis=1)
            valid = best >= self.conf_thresh
            if not np.any(valid):
                continue
            boxes = boxes[valid].copy()
            labels = labels[valid]
            best = best[valid]
            ratio, left, top = geom[m_name]
            boxes[:, [0, 2]] = np.clip((boxes[:, [0, 2]] - left) / ratio, 0, self.width)
            boxes[:, [1, 3]] = np.clip((boxes[:, [1, 3]] - top) / ratio, 0, self.height)
            rows.append(np.column_stack((boxes, best, labels)))
        if not rows:
            return []
        dets = _ensemble_nms(np.concatenate(rows), iou=NMS_IOU_THRESHOLD)
        items = []
        for x1, y1, x2, y2, score, cls_id in dets:
            ix1, iy1, ix2, iy2 = int(x1), int(y1), int(x2), int(y2)
            if (ix2 - ix1) < 4 or (iy2 - iy1) < 4:
                continue
            items.append({"xyxy": [ix1, iy1, ix2, iy2], "conf": float(score), "cls": int(cls_id)})
        return items

    def toggle_lamp_filter(self):
        self.lamp_filter = not self.lamp_filter
        print(f"[*] Анти-лампа фільтр: {'УВІМКНЕНО' if self.lamp_filter else 'ВИМКНЕНО'}")

    @staticmethod
    def _is_lamp_false_positive(frame_bgr, xyxy):
        h, w = frame_bgr.shape[:2]
        x1, y1, x2, y2 = map(int, xyxy)
        bw, bh = x2 - x1, y2 - y1
        if bw < 6 or bh < 6:
            return False

        # Внутрішнє ядро боксу (центральні 50% по ширині і висоті)
        cx1 = max(0, x1 + bw // 4)
        cy1 = max(0, y1 + bh // 4)
        cx2 = min(w, x2 - bw // 4)
        cy2 = min(h, y2 - bh // 4)
        if cx2 <= cx1 or cy2 <= cy1:
            return False

        core = frame_bgr[cy1:cy2, cx1:cx2]
        core_max = core.max(axis=2)
        core_min = core.min(axis=2)
        core_sat = core_max.astype(np.int16) - core_min.astype(np.int16)
        core_luma = (
            0.114 * core[:, :, 0] + 0.587 * core[:, :, 1] + 0.299 * core[:, :, 2]
        )

        white_ratio = float(np.mean((core_luma >= 236.0) & (core_sat <= 48)))
        light_white_ratio = float(np.mean((core_luma >= 145.0) & (core_sat <= 48)))
        core_mean = float(np.mean(core_luma))
        core_std = float(np.std(core_luma))

        is_lamp_cand = (white_ratio >= 0.28 and core_mean >= 210.0)
        is_ceiling_fixture_cand = (
            light_white_ratio >= 0.65 and core_mean >= 150.0 and core_std <= 26.0
        )
        if not (is_lamp_cand or is_ceiling_fixture_cand):
            return False

        # Навколишній фон (рамка навколо боксу) для перевірки контрасту з фоном
        pad_x = max(8, int(bw * 0.40))
        pad_y = max(8, int(bh * 0.40))
        ox1 = max(0, x1 - pad_x)
        oy1 = max(0, y1 - pad_y)
        ox2 = min(w, x2 + pad_x)
        oy2 = min(h, y2 + pad_y)

        outer = frame_bgr[oy1:oy2, ox1:ox2]
        outer_luma = (
            0.114 * outer[:, :, 0] + 0.587 * outer[:, :, 1] + 0.299 * outer[:, :, 2]
        )
        # Віднімаємо площу самого боксу через суму, щоб не виділяти окрему маску
        inner = frame_bgr[y1:y2, x1:x2]
        inner_luma = (
            0.114 * inner[:, :, 0] + 0.587 * inner[:, :, 1] + 0.299 * inner[:, :, 2]
        )
        outer_area = outer_luma.size
        inner_area = inner_luma.size
        border_area = outer_area - inner_area
        if border_area <= 0:
            return (
                (is_lamp_cand and white_ratio >= 0.55 and core_mean >= 232.0)
                or (is_ceiling_fixture_cand and light_white_ratio >= 0.75 and core_std <= 24.0)
            )

        border_mean = float((outer_luma.sum() - inner_luma.sum()) / border_area)
        if is_lamp_cand and (
            (core_mean - border_mean) >= 35.0
            or (white_ratio >= 0.60 and core_mean >= 232.0)
        ):
            return True

        # Біла стельова сигналізація / датчик диму: однорідний світлий корпус на світлій стелі
        if is_ceiling_fixture_cand and border_mean >= 130.0 and core_mean >= (border_mean - 25.0):
            return True

        return False

    def _capture_loop(self):
        ema_fps = 30.0
        last_t = time.time()

        while self.running:
            try:
                frame_bgr = self.picam2.capture_array("main")
                image_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
                if self.is_ensemble:
                    raw_boxes = self._infer_ensemble(image_rgb)
                else:
                    resized = cv2.resize(image_rgb, (self.in_w, self.in_h), interpolation=cv2.INTER_AREA)

                    result = []

                    def completed(completion_info, bindings_list):
                        if not completion_info.exception:
                            result.append(bindings_list[0].output().get_buffer())

                    self.engine.run([resized], completed).wait(1000)
                    raw_boxes = self._parse_hailo_output(result[0]) if result else []
                if self.lamp_filter and raw_boxes:
                    filtered_boxes = []
                    dropped = 0
                    for rb in raw_boxes:
                        if self._is_lamp_false_positive(frame_bgr, rb["xyxy"]):
                            dropped += 1
                        else:
                            filtered_boxes.append(rb)
                    raw_boxes = filtered_boxes
                    self.lamp_filtered_count += dropped
                tracked = self._assign_ids(raw_boxes)

                now = time.time()
                dt = max(1e-4, now - last_t)
                last_t = now
                ema_fps = 0.85 * ema_fps + 0.15 * (1.0 / dt)

                with self._lock:
                    self.latest_frame = frame_bgr
                    self.latest_boxes = tracked
                    self.latest_ts = now
                    self.det_seq += 1
                    self.det_fps = ema_fps

            except Exception:
                time.sleep(0.005)

    def read(self, timeout=1.0):
        t0 = time.time()
        while self.running:
            with self._lock:
                if self.latest_frame is not None:
                    # Display overlays must never modify the published camera buffer:
                    # repeated reads can otherwise capture HUD as dataset pixels.
                    return self.latest_frame.copy(), self.latest_boxes, self.latest_ts, self.det_fps, self.det_seq
            if time.time() - t0 > timeout:
                return None, [], 0.0, 0.0, 0
            time.sleep(0.003)
        return None, [], 0.0, 0.0, 0

    def close(self):
        self.running = False
        self._thread.join(timeout=0.5)
        try:
            self.picam2.close()
        except Exception:
            pass
        for obj, cleanup in (
            (self._ens_act, lambda o: o.__exit__(None, None, None)),
            (self._ens_pipe, lambda o: o.__exit__(None, None, None)),
            (self._ens_vdevice, lambda o: o.release()),
            (self.engine, lambda o: o.close()),
        ):
            if obj is not None:
                try:
                    cleanup(obj)
                except Exception:
                    pass


class SmoothUGVGimbal:
    """Плавний контролер шарнірів у фоновому потоці (T:133, 20 Гц)."""
    def __init__(self, port="/dev/ttyUSB0", baud=115200):
        self.pan = float(HOME_PAN)
        self.tilt = float(HOME_TILT)
        self.target_pan = self.pan
        self.target_tilt = self.tilt
        self.target_speed = 200
        self.target_acc = 25
        self.dirty = True
        self.running = True
        self.ser = None
        self._lock = threading.Lock()

        try:
            import serial
            self.ser = serial.Serial(port, baud, timeout=0.02, write_timeout=0.02)
            print(f"[+] Gimbal: підключено до {port}")
        except Exception as e:
            print(f"[-] Gimbal UART ({port}) недоступний (візуальний режим): {e}")

        self._thread = threading.Thread(target=self._worker, daemon=True)
        self._thread.start()
        self.center(instant=True)

    def _worker(self):
        while self.running:
            cmd_str = None
            with self._lock:
                if self.dirty:
                    self.pan = self.target_pan
                    self.tilt = self.target_tilt
                    spd = self.target_speed
                    acc = self.target_acc
                    self.dirty = False
                    if self.ser and self.ser.is_open:
                        cmd_str = json.dumps({
                            "T": 133,
                            "X": round(self.pan, 1),
                            "Y": round(self.tilt, 1),
                            "SPD": spd,
                            "ACC": acc,
                        }) + "\n"

            if cmd_str:
                try:
                    self.ser.write(cmd_str.encode("utf-8"))
                except Exception:
                    pass
                time.sleep(0.05)
            else:
                time.sleep(0.01)

    def set_angles(self, pan, tilt, speed=450, acc=25):
        p = float(max(PAN_MIN, min(PAN_MAX, pan)))
        t = float(max(TILT_MIN, min(TILT_MAX, tilt)))
        with self._lock:
            previous_command = (round(self.target_pan, 1), round(self.target_tilt, 1))
            # Retain sub-command corrections so repeated small steps accumulate.
            # UART angles use 0.1-degree resolution; unchanged commands stay quiet.
            self.target_pan = p
            self.target_tilt = t
            self.target_speed = int(speed)
            self.target_acc = int(acc)
            if (round(p, 1), round(t, 1)) == previous_command:
                return
            self.dirty = True

    def move_rel(self, d_pan, d_tilt, speed=450, acc=25):
        with self._lock:
            base_p = self.target_pan
            base_t = self.target_tilt
        self.set_angles(base_p + d_pan, base_t + d_tilt, speed=speed, acc=acc)

    def center(self, instant=False):
        with self._lock:
            self.target_pan = float(HOME_PAN)
            self.target_tilt = float(HOME_TILT)
            self.target_speed = 180 if instant else 150
            self.target_acc = 20
            self.dirty = True

    def close(self):
        self.running = False
        self._thread.join(timeout=0.3)
        if self.ser and self.ser.is_open:
            try:
                self.ser.write(b'{"T":135}\n')
                self.ser.close()
            except Exception:
                pass


class TargetKalmanPredictor:
    def __init__(self):
        self.enabled = True
        self.kf = cv2.KalmanFilter(4, 2)
        self.kf.measurementMatrix = np.array([[1, 0, 0, 0], [0, 1, 0, 0]], np.float32)
        self.kf.transitionMatrix = np.array([
            [1, 0, 1, 0],
            [0, 1, 0, 1],
            [0, 0, 1, 0],
            [0, 0, 0, 1],
        ], np.float32)
        self.kf.processNoiseCov = np.eye(4, dtype=np.float32) * 0.03
        self.kf.measurementNoiseCov = np.eye(2, dtype=np.float32) * 4.0
        self.initialized = False
        self.last_t = time.time()

    def reset(self):
        self.initialized = False

    def update(self, cx, cy, detected=True, lead_sec=0.06):
        now = time.time()
        dt = float(np.clip(now - self.last_t, 0.005, 0.25))
        self.last_t = now

        if not self.enabled:
            return cx, cy, 0.0, 0.0

        self.kf.transitionMatrix[0, 2] = dt
        self.kf.transitionMatrix[1, 3] = dt

        if detected:
            if not self.initialized:
                self.kf.statePost = np.array([[cx], [cy], [0.0], [0.0]], np.float32)
                self.initialized = True
                return cx, cy, 0.0, 0.0
            self.kf.predict()
            est = self.kf.correct(np.array([[np.float32(cx)], [np.float32(cy)]]))
        else:
            if not self.initialized:
                return cx, cy, 0.0, 0.0
            est = self.kf.predict()

        px = float(est[0, 0] + est[2, 0] * lead_sec)
        py = float(est[1, 0] + est[3, 0] * lead_sec)
        return px, py, float(est[2, 0]), float(est[3, 0])


class OpticalFlowFallback:
    """Легкий трекер за текстурою (Lucas-Kanade) для підстраховки у режимі HOLDING."""
    def __init__(self):
        self.prev_gray = None
        self.points = None
        self.active = False
        self.lk_params = dict(
            winSize=(15, 15),
            maxLevel=2,
            criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 10, 0.03),
        )

    def reset(self):
        self.points = None
        self.active = False

    def observe_locked(self, gray_frame):
        self.prev_gray = gray_frame
        self.points = None
        self.active = False

    def _init_points(self, gray_frame, xyxy):
        h, w = gray_frame.shape[:2]
        x1, y1, x2, y2 = map(int, xyxy)
        pad_x = int((x2 - x1) * 0.1)
        pad_y = int((y2 - y1) * 0.1)
        rx1 = max(0, min(w - 1, x1 + pad_x))
        ry1 = max(0, min(h - 1, y1 + pad_y))
        rx2 = max(0, min(w, x2 - pad_x))
        ry2 = max(0, min(h, y2 - pad_y))

        if (rx2 - rx1) < 6 or (ry2 - ry1) < 6:
            return None

        roi = gray_frame[ry1:ry2, rx1:rx2]
        pts = cv2.goodFeaturesToTrack(roi, maxCorners=16, qualityLevel=0.05, minDistance=3)
        if pts is not None and len(pts) >= 4:
            pts[:, 0, 0] += rx1
            pts[:, 0, 1] += ry1
            return pts.astype(np.float32)

        xs = np.linspace(rx1 + 1, rx2 - 1, 3)
        ys = np.linspace(ry1 + 1, ry2 - 1, 3)
        return np.array([[[x, y]] for y in ys for x in xs], dtype=np.float32)

    def track_step(self, gray_frame, xyxy):
        if self.prev_gray is None:
            self.prev_gray = gray_frame
            return None, 0

        if not self.active or self.points is None or len(self.points) < 4:
            self.points = self._init_points(self.prev_gray, xyxy)
            if self.points is None or len(self.points) < 4:
                self.prev_gray = gray_frame
                return None, 0
            self.active = True

        next_pts, status, _ = cv2.calcOpticalFlowPyrLK(
            self.prev_gray, gray_frame, self.points, None, **self.lk_params
        )
        self.prev_gray = gray_frame

        if next_pts is None or status is None:
            self.reset()
            return None, 0

        mask = (status.flatten() == 1)
        good_old = self.points[mask]
        good_new = next_pts[mask]

        if len(good_new) < 4:
            self.reset()
            return None, 0

        deltas = good_new.reshape(-1, 2) - good_old.reshape(-1, 2)
        dx = float(np.median(deltas[:, 0]))
        dy = float(np.median(deltas[:, 1]))

        h, w = gray_frame.shape[:2]
        x1, y1, x2, y2 = xyxy
        bw, bh = (x2 - x1), (y2 - y1)
        nx1 = float(np.clip(x1 + dx, 0, max(0, w - bw)))
        ny1 = float(np.clip(y1 + dy, 0, max(0, h - bh)))
        new_xyxy = np.array([nx1, ny1, nx1 + bw, ny1 + bh], dtype=np.float32)

        self.points = good_new.reshape(-1, 1, 2)
        return new_xyxy, len(good_new)


class CaptureFPSMonitor:
    """Compare sustained recording FPS against the recent recording-off baseline."""
    def __init__(self):
        self.warning = None
        self.baseline = None
        self._off_samples = []
        self._record_samples = []
        self._recording = False
        self._started_at = 0.0
        self._last_sample = -float("inf")
        self._last_report = -float("inf")
        self._low_since = None

    def observe(self, detection_fps, display_fps, recording, now=None):
        now = time.monotonic() if now is None else now
        if now - self._last_sample < 0.5:
            return self.warning
        self._last_sample = now
        values = (max(0.0, float(detection_fps)), max(0.0, float(display_fps)))
        if not recording:
            if values[0] > 0 and values[1] > 0:
                self._off_samples.append(values)
                self._off_samples = self._off_samples[-12:]
                self.baseline = tuple(sum(v[i] for v in self._off_samples) / len(self._off_samples) for i in (0, 1))
            if self.warning:
                print("[FPS] Recording stopped; FPS warning cleared", flush=True)
            self.warning = None
            self._recording = False
            self._low_since = None
            self._record_samples = []
        else:
            if not self._recording:
                self._recording = True
                self._started_at = now
                self._low_since = None
                self._record_samples = []
            if self.baseline is None and values[0] > 0 and values[1] > 0:
                self.baseline = values
            self._record_samples.append(values)
            self._record_samples = self._record_samples[-4:]
            average = tuple(sum(v[i] for v in self._record_samples) / len(self._record_samples) for i in (0, 1))
            if self.baseline and now - self._started_at >= 3.0:
                ratio = min(average[i] / self.baseline[i] for i in (0, 1))
                if ratio < 0.80:
                    if self._low_since is None:
                        self._low_since = now
                    if now - self._low_since >= 3.0:
                        message = f"FPS DROP: NPU {average[0]:.1f}/{self.baseline[0]:.1f} UI {average[1]:.1f}/{self.baseline[1]:.1f}"
                        if not self.warning:
                            print("[FPS WARNING] " + message, flush=True)
                        self.warning = message
                elif not self.warning or ratio >= 0.85:
                    self._low_since = None
                    if self.warning:
                        print("[FPS] Recording FPS recovered", flush=True)
                    self.warning = None
        if now - self._last_report >= 5.0:
            self._last_report = now
            print(f"[FPS] Recording={'ON' if recording else 'OFF'} NPU={values[0]:.1f} UI={values[1]:.1f}", flush=True)
        return self.warning


class DatasetCollector:
    def __init__(self, out_dir=DATASET_DIR, enabled=False):
        self.out_dir = out_dir
        self.enabled = enabled
        self.saved_count = 0
        self.dropped_count = 0
        self.last_error = None
        self.last_save_time = 0.0
        self._last_frame_seq = None
        self._last_queue_warning = -float("inf")
        self.fps_monitor = CaptureFPSMonitor()
        self._queue = queue.Queue(maxsize=6)
        self._running = True
        self._thread = threading.Thread(target=self._worker, daemon=True)
        self._thread.start()

    def toggle(self):
        self.enabled = not self.enabled
        if self.enabled:
            os.makedirs(self.out_dir, exist_ok=True)
        print(f"[DATASET] Збір пар CLEAN + HUD: {'УВІМКНЕНО' if self.enabled else 'ВИМКНЕНО'}", flush=True)

    def _worker(self):
        while self._running or not self._queue.empty():
            try:
                clean, hud, subdir, stem = self._queue.get(timeout=0.1)
            except queue.Empty:
                continue
            try:
                for kind, image in (("clean", clean), ("hud", hud)):
                    target_dir = os.path.join(self.out_dir, kind, subdir)
                    os.makedirs(target_dir, exist_ok=True)
                    fname = os.path.join(target_dir, stem + ".jpg")
                    if not cv2.imwrite(fname, image, [int(cv2.IMWRITE_JPEG_QUALITY), 95]):
                        raise OSError(f"JPEG write failed: {fname}")
                self.saved_count += 1
                self.last_error = None
            except Exception as exc:
                self.last_error = str(exc)
                print(f"[DATASET ERROR] {exc}", flush=True)
            finally:
                self._queue.task_done()

    def consider_frame(self, clean_frame, hud_frame, boxes, state, frame_seq=None):
        now = time.monotonic()
        if not self.enabled or not self._running or (now - self.last_save_time) < 0.40:
            return
        if frame_seq is not None and frame_seq == self._last_frame_seq:
            return
        subdir = "negatives" if state == "MANUAL" else "positives"
        try:
            if self._queue.full():
                raise queue.Full
            stem = f"hailo_{datetime.now().strftime('%Y%m%d_%H%M%S_%f')}_{state.lower()}"
            self._queue.put_nowait((clean_frame.copy(), hud_frame.copy(), subdir, stem))
            self.last_save_time = now
            self._last_frame_seq = frame_seq
        except queue.Full:
            self.dropped_count += 1
            if now - self._last_queue_warning >= 2.0:
                self._last_queue_warning = now
                print("[DATASET WARNING] Storage queue full; skipping pair to keep live video responsive", flush=True)

    def close(self):
        self._running = False
        self._thread.join(timeout=3.0)
        if self._thread.is_alive():
            print("[DATASET WARNING] Pending JPEG writes still draining", flush=True)


def pixel_error_to_angles(err_x, err_y, zoom=1.0):
    d_pan = err_x * (BASE_FOV_PAN / zoom)
    d_tilt = -err_y * (BASE_FOV_TILT / zoom)
    if INVERT_PAN:
        d_pan = -d_pan
    if INVERT_TILT:
        d_tilt = -d_tilt
    return d_pan, d_tilt


def main():
    parser = argparse.ArgumentParser(description="CSI ov5647 + Hailo-8 Motion-Lock Gimbal Tracker")
    parser.add_argument("--model", default="coco", choices=["coco", "custom", "ensemble"])
    parser.add_argument("--port", default="/dev/ttyUSB0")
    parser.add_argument("--width", type=int, default=1280)
    parser.add_argument("--height", type=int, default=960)
    parser.add_argument("--auto-lock", action="store_true", help="Автоматично захоплювати найбільшу ціль")
    args = parser.parse_args()

    cam = HailoCameraDetector(profile_key=args.model, width=args.width, height=args.height)
    gimbal = SmoothUGVGimbal(port=args.port)
    kalman = TargetKalmanPredictor()
    opt_flow = OpticalFlowFallback()
    ds_collector = DatasetCollector()

    locked_id = None
    last_target_box = None
    last_seen_time = 0.0
    tracking_enabled = args.auto_lock
    state = "SEARCHING" if tracking_enabled else "MANUAL"
    zoom_factor = 1.0
    manual_step = 5.0
    switch_requested = None

    kp_pan, kp_tilt = 0.10, 0.24
    hold_timeout = 1.5
    last_unlock_time = 0.0
    last_gimbal_cmd = 0.0
    last_det_seq = -1
    kd_pan = 0.035
    obj_dz_scale = 0.35

    win = "Hailo-8 Motion Lock Tracker"
    cv2.namedWindow(win, cv2.WINDOW_NORMAL)

    click_pt = [None]

    def on_mouse(event, x, y, flags, param):
        if event == cv2.EVENT_LBUTTONDOWN:
            click_pt[0] = (x, y)

    cv2.setMouseCallback(win, on_mouse)

    print("\n=== КЕРУВАННЯ ===")
    print("  [ЛКМ по рамці] - Захопити ціль (Motion Lock)")
    print("  [T]           - Увімк/Вимк автостеження")
    print("  [M]           - Змінити модель (coco -> custom -> ensemble)")
    print("  [N]           - Змінити цільовий клас (person/bird/airplane/ball/phone)")
    print("  [K]           - Увімк/Вимк фільтр Калмана")
    print("  [W/A/S/D]     - Ручне керування підвісом")
    print("  [C]           - Центрувати підвіс")
    print("  [R]           - Скинути захват цілі")
    print("  [B]           - Автозбір кадрів для датасету")
    print("  [L]           - Увімк/Вимк анти-лампа фільтр")
    print("  [Q]           - Вихід\n")

    loop_fps = 30.0
    t_prev = time.time()

    try:
        while True:
            frame, boxes, ts, det_fps, det_seq = cam.read()
            if frame is None:
                continue

            now = time.time()
            loop_fps = 0.9 * loop_fps + 0.1 * (1.0 / max(1e-4, now - t_prev))
            t_prev = now

            h, w = frame.shape[:2]
            clean_frame = frame.copy()

            if click_pt[0] is not None:
                cx_click, cy_click = click_pt[0]
                click_pt[0] = None
                hit = False
                for b in boxes:
                    x1, y1, x2, y2 = b["xyxy"]
                    if x1 <= cx_click <= x2 and y1 <= cy_click <= y2:
                        locked_id = b["id"]
                        last_target_box = b
                        last_seen_time = now
                        tracking_enabled = True
                        state = "LOCKED"
                        kalman.reset()
                        hit = True
                        print(f"[+] Захоплено ціль ID:{locked_id}")
                        break
                if not hit:
                    err_x = (cx_click - w / 2.0) / w
                    err_y = (cy_click - h / 2.0) / h
                    dp, dt_ang = pixel_error_to_angles(err_x, err_y, zoom_factor)
                    gimbal.move_rel(dp, dt_ang, speed=450, acc=25)

            target = None
            if tracking_enabled:
                if locked_id is not None:
                    for b in boxes:
                        if b["id"] == locked_id:
                            target = b
                            break
                    if target is None and last_target_box is not None and boxes:
                        lx1, ly1, lx2, ly2 = last_target_box["xyxy"]
                        lcx, lcy = 0.5 * (lx1 + lx2), 0.5 * (ly1 + ly2)
                        best_b = min(
                            boxes,
                            key=lambda b: np.hypot(0.5 * (b["xyxy"][0] + b["xyxy"][2]) - lcx,
                                                   0.5 * (b["xyxy"][1] + b["xyxy"][3]) - lcy),
                        )
                        bx1, by1, bx2, by2 = best_b["xyxy"]
                        if np.hypot(0.5 * (bx1 + bx2) - lcx, 0.5 * (by1 + by2) - lcy) < w * 0.20:
                            target = best_b
                            locked_id = target["id"]

                elif boxes and (now - last_unlock_time) > 1.5:
                    strong_boxes = [
                        b for b in boxes
                        if b.get("confirmed", False) and b["conf"] >= 0.32
                    ]
                    if strong_boxes:
                        target = max(
                            strong_boxes,
                            key=lambda b: (b["xyxy"][2] - b["xyxy"][0]) * (b["xyxy"][3] - b["xyxy"][1]),
                        )
                        locked_id = target["id"]

            dz_x, dz_y = 0.05, 0.05
            of_pts_count = 0
            if tracking_enabled and target is not None:
                state = "LOCKED"
                last_target_box = dict(target)
                last_seen_time = now
                if det_seq != last_det_seq:
                    opt_flow.observe_locked(cv2.cvtColor(clean_frame, cv2.COLOR_BGR2GRAY))

                x1, y1, x2, y2 = target["xyxy"]
                raw_cx = 0.5 * (x1 + x2)
                raw_cy = 0.5 * (y1 + y2) + AIM_OFFSET_Y * (y2 - y1)

                pred_cx, pred_cy, vx, vy = kalman.update(raw_cx, raw_cy, detected=True)
                err_x = (pred_cx - w / 2.0) / w
                err_y = (pred_cy - h / 2.0) / h

                dz_x = float(np.clip(((x2 - x1) / w) * obj_dz_scale * 0.5, MIN_DZ_RATIO, MAX_DZ_RATIO))
                dz_y = float(np.clip(((y2 - y1) / h) * obj_dz_scale * 0.5, MIN_DZ_RATIO, MAX_DZ_RATIO))

                speed_norm = float(np.hypot(vx / float(w), vy / float(h)))
                dyn_factor = float(np.clip(0.50 + speed_norm * 3.8, 0.50, 1.40))
                dz_x = float(np.clip(dz_x * dyn_factor, MIN_DZ_RATIO * 0.5, MAX_DZ_RATIO * 1.25))
                dz_y = float(np.clip(dz_y * dyn_factor, MIN_DZ_RATIO * 0.5, MAX_DZ_RATIO * 1.25))
                move_x = (err_x - (dz_x if err_x > 0 else -dz_x)) if abs(err_x) > dz_x else 0.0
                move_y = (err_y - (dz_y if err_y > 0 else -dz_y)) if abs(err_y) > dz_y else 0.0

                is_fresh = (det_seq != last_det_seq)
                if is_fresh and (move_x != 0.0 or move_y != 0.0) and (now - last_gimbal_cmd) >= 0.065:
                    last_det_seq = det_seq
                    last_gimbal_cmd = now
                    vel_norm_x = vx / float(w)
                    pd_x = move_x * kp_pan + vel_norm_x * kd_pan
                    pd_y = move_y * kp_tilt
                    d_pan, d_tilt = pixel_error_to_angles(pd_x, pd_y, zoom_factor)
                    d_pan = float(np.clip(d_pan, -7.0, 7.0))
                    d_tilt = float(np.clip(d_tilt, -7.0, 7.0))
                    speed = int(np.clip(55 + np.hypot(d_pan, d_tilt) * 35, 55, 350))
                    gimbal.move_rel(d_pan, d_tilt, speed=speed, acc=20)

                cv2.circle(frame, (int(pred_cx), int(pred_cy)), 5, (0, 255, 255), -1)
                cv2.line(frame, (w // 2, h // 2), (int(pred_cx), int(pred_cy)), (0, 255, 255), 1)

            elif tracking_enabled and locked_id is not None:
                if (now - last_seen_time) <= hold_timeout and last_target_box is not None:
                    state = "HOLDING"
                    is_fresh = (det_seq != last_det_seq)
                    if is_fresh:
                        gray = cv2.cvtColor(clean_frame, cv2.COLOR_BGR2GRAY)
                        of_box, of_pts_count = opt_flow.track_step(gray, last_target_box["xyxy"])
                        if of_box is not None:
                            last_target_box["xyxy"] = of_box
                            ox1, oy1, ox2, oy2 = of_box
                            ocx = 0.5 * (ox1 + ox2)
                            ocy = 0.5 * (oy1 + oy2) + AIM_OFFSET_Y * (oy2 - oy1)
                            pred_cx, pred_cy, vx, vy = kalman.update(ocx, ocy, detected=True)
                        else:
                            ox1, oy1, ox2, oy2 = last_target_box["xyxy"]
                            pred_cx, pred_cy, vx, vy = kalman.update(
                                0.5 * (ox1 + ox2), 0.5 * (oy1 + oy2), detected=False
                            )
                            bw, bh = (ox2 - ox1), (oy2 - oy1)
                            last_target_box["xyxy"] = np.array([
                                pred_cx - 0.5 * bw, pred_cy - 0.5 * bh,
                                pred_cx + 0.5 * bw, pred_cy + 0.5 * bh,
                            ], dtype=np.float32)

                        err_x = (pred_cx - w / 2.0) / w
                        err_y = (pred_cy - h / 2.0) / h
                        ox1, oy1, ox2, oy2 = last_target_box["xyxy"]
                        dz_x = float(np.clip(((ox2 - ox1) / w) * obj_dz_scale * 0.5, MIN_DZ_RATIO, MAX_DZ_RATIO))
                        dz_y = float(np.clip(((oy2 - oy1) / h) * obj_dz_scale * 0.5, MIN_DZ_RATIO, MAX_DZ_RATIO))
                        speed_norm = float(np.hypot(vx / float(w), vy / float(h)))
                        dyn_factor = float(np.clip(0.50 + speed_norm * 3.8, 0.50, 1.40))
                        dz_x = float(np.clip(dz_x * dyn_factor, MIN_DZ_RATIO * 0.5, MAX_DZ_RATIO * 1.25))
                        dz_y = float(np.clip(dz_y * dyn_factor, MIN_DZ_RATIO * 0.5, MAX_DZ_RATIO * 1.25))
                        move_x = (err_x - (dz_x if err_x > 0 else -dz_x)) if abs(err_x) > dz_x else 0.0
                        move_y = (err_y - (dz_y if err_y > 0 else -dz_y)) if abs(err_y) > dz_y else 0.0

                        if (move_x != 0.0 or move_y != 0.0) and (now - last_gimbal_cmd) >= 0.065:
                            last_det_seq = det_seq
                            last_gimbal_cmd = now
                            vel_norm_x = vx / float(w)
                            pd_x = move_x * kp_pan + vel_norm_x * kd_pan
                            pd_y = move_y * kp_tilt
                            d_pan, d_tilt = pixel_error_to_angles(pd_x, pd_y, zoom_factor)
                            d_pan = float(np.clip(d_pan, -7.0, 7.0))
                            d_tilt = float(np.clip(d_tilt, -7.0, 7.0))
                            speed = int(np.clip(55 + np.hypot(d_pan, d_tilt) * 35, 55, 350))
                            gimbal.move_rel(d_pan, d_tilt, speed=speed, acc=20)

                    hx1, hy1, hx2, hy2 = map(int, last_target_box["xyxy"])
                    cv2.rectangle(frame, (hx1, hy1), (hx2, hy2), (0, 165, 255), 2)
                    cv2.putText(frame, f"ID:{locked_id} HOLD (OF:{of_pts_count})", (hx1, max(20, hy1 - 8)),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 165, 255), 2)
                    if opt_flow.active and opt_flow.points is not None:
                        for pt in opt_flow.points:
                            px_i, py_i = int(pt[0, 0]), int(pt[0, 1])
                            cv2.circle(frame, (px_i, py_i), 2, (0, 220, 255), -1)
                else:
                    locked_id = None
                    last_target_box = None
                    last_unlock_time = now
                    kalman.reset()
                    opt_flow.reset()
                    state = "SEARCHING"

            for b in boxes:
                x1, y1, x2, y2 = map(int, b["xyxy"])
                is_locked = (b["id"] == locked_id)
                is_confirmed = b.get("confirmed", False)
                cls_name = ("quad" if b["cls"] == 0 else "wing") if cam.is_ensemble else cam.target_class_name
                if is_locked:
                    color = (0, 0, 255)
                    thick = 3
                    tag = f"ID:{b['id']} {cls_name} {b['conf']:.2f}"
                elif is_confirmed:
                    color = (0, 255, 0)
                    thick = 2
                    tag = f"ID:{b['id']} {cls_name} {b['conf']:.2f}"
                else:
                    color = (140, 140, 140)
                    thick = 1
                    tag = f"ID:{b['id']} ? {b.get('hits', 1)}/{CONSISTENCY_MIN_HITS}"
                cv2.rectangle(frame, (x1, y1), (x2, y2), color, thick)
                cv2.putText(frame, tag, (x1, max(20, y1 - 8)),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.55 if not is_confirmed else 0.6, color, thick)

            cx0, cy0 = w // 2, h // 2
            dz_px_x, dz_px_y = int(w * dz_x), int(h * dz_y)
            cv2.rectangle(frame, (cx0 - dz_px_x, cy0 - dz_px_y), (cx0 + dz_px_x, cy0 + dz_px_y), (180, 180, 180), 1)
            cv2.line(frame, (cx0 - 15, cy0), (cx0 + 15, cy0), (255, 255, 255), 1)
            cv2.line(frame, (cx0, cy0 - 15), (cx0, cy0 + 15), (255, 255, 255), 1)

            hud1 = f"{cam.label} | FPS:{det_fps:.1f} | State:{state} | Class:{cam.target_class_name}"
            hud2 = f"Pan:{gimbal.pan:.1f} Tilt:{gimbal.tilt:.1f} | Kalman:{'ON' if kalman.enabled else 'OFF'} | LampFlt:{'ON' if cam.lamp_filter else 'OFF'} | DZ:{obj_dz_scale:.2f} | DS pairs:{ds_collector.saved_count} Q:{ds_collector._queue.qsize()} Drop:{ds_collector.dropped_count}"
            cv2.putText(frame, hud1, (15, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
            cv2.putText(frame, hud2, (15, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 220, 0), 2)

            current_det_fps = det_fps if now - ts <= 2.0 else 0.0
            fps_warning = ds_collector.fps_monitor.observe(current_det_fps, loop_fps, ds_collector.enabled)
            if fps_warning:
                cv2.putText(frame, fps_warning, (15, 90), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 0, 255), 2)
            elif ds_collector.last_error:
                cv2.putText(frame, "DATASET WRITE ERROR - see log", (15, 90), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 0, 255), 2)
            ds_collector.consider_frame(clean_frame, frame, boxes, state, frame_seq=det_seq)

            cv2.imshow(win, frame)
            key = cv2.waitKey(1) & 0xFF

            if key in (ord("q"), 27):
                break
            elif key == ord("n"):
                cam.cycle_coco_class()
                locked_id = None
                last_target_box = None
                kalman.reset()
            elif key == ord("k"):
                kalman.enabled = not kalman.enabled
                kalman.reset()
            elif key == ord("t"):
                tracking_enabled = not tracking_enabled
                state = "SEARCHING" if tracking_enabled else "MANUAL"
                kalman.reset()
            elif key == ord("w"):
                tracking_enabled = False
                gimbal.move_rel(0, manual_step if not INVERT_TILT else -manual_step)
            elif key == ord("s"):
                tracking_enabled = False
                gimbal.move_rel(0, -manual_step if not INVERT_TILT else manual_step)
            elif key == ord("a"):
                tracking_enabled = False
                gimbal.move_rel(-manual_step if not INVERT_PAN else manual_step, 0)
            elif key == ord("d"):
                tracking_enabled = False
                gimbal.move_rel(manual_step if not INVERT_PAN else -manual_step, 0)
            elif key == ord("r"):
                locked_id = None
                last_target_box = None
                kalman.reset()
                opt_flow.reset()
                state = "SEARCHING" if tracking_enabled else "MANUAL"
            elif key == ord("c"):
                tracking_enabled = False
                locked_id = None
                last_target_box = None
                state = "MANUAL"
                gimbal.center(instant=True)
            elif key == ord("b"):
                ds_collector.toggle()
            elif key == ord("l"):
                cam.toggle_lamp_filter()
            elif key == ord("-"):
                obj_dz_scale = max(0.05, round(obj_dz_scale - 0.05, 2))
                print(f"[*] DZ scale: {obj_dz_scale:.2f}")
            elif key == ord("="):
                obj_dz_scale = min(1.50, round(obj_dz_scale + 0.05, 2))
                print(f"[*] DZ scale: {obj_dz_scale:.2f}")
            elif key == ord("m"):
                avail = [k for k, v in HAILO_MODELS.items() if os.path.isfile(v["path"])] or ["coco"]
                cur_idx = avail.index(cam.profile_key) if cam.profile_key in avail else 0
                new_m = avail[(cur_idx + 1) % len(avail)]
                with open(os.path.expanduser("~/.active_imx_model"), "w") as mf:
                    mf.write(new_m + "\n")
                print(f"[*] Перемикання моделі на {new_m}...")
                switch_requested = new_m
                break

    finally:
        ds_collector.close()
        gimbal.close()
        cam.close()
        cv2.destroyAllWindows()
        time.sleep(1.5)

    if switch_requested:
        new_argv = [sys.executable, os.path.abspath(__file__)]
        skip_next = False
        for a in sys.argv[1:]:
            if skip_next:
                skip_next = False
                continue
            if a == "--model":
                skip_next = True
                continue
            new_argv.append(a)
        new_argv.extend(["--model", switch_requested])
        os.execv(sys.executable, new_argv)


if __name__ == "__main__":
    main()
