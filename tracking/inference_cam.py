#!/usr/bin/env python3
# ---------------------------------------------------------------------
# Real-time ByteTrack + Face Recognition webcam demo
# - Green box  = identified person (matched in vector DB)
# - Yellow box = waiting / face detection in progress
# - Red box    = face detection failed / no face found
# - Cropped faces saved to debug/ folder
# Press 'q' or ESC to quit
# ---------------------------------------------------------------------

import argparse
import cv2
import numpy as np
import onnxruntime
from loguru import logger

from yolox.data.data_augment import preproc as preprocess
from yolox.utils import multiclass_nms, demo_postprocess
from yolox.tracker.byte_tracker import BYTETracker
from yolox.tracking_utils.timer import Timer
from face_manager import FaceManager


def get_args():
    parser = argparse.ArgumentParser("ByteTrack + FaceID webcam demo")
    parser.add_argument("-m", "--model", type=str,
                        default="model/bytetrack_s.onnx",
                        help="Path to the ONNX model.")
    parser.add_argument("-c", "--cam_id", type=int, default=0,
                        help="Camera device index (default: 0).")
    parser.add_argument("--score_thr", type=float, default=0.1,
                        help="Score threshold to filter detections.")
    parser.add_argument("--nms_thr", type=float, default=0.7,
                        help="NMS threshold.")
    parser.add_argument("--input_shape", type=str, default="608,1088",
                        help="Model input shape (height,width).")
    parser.add_argument("--with_p6", action="store_true",
                        help="Whether your model uses p6 in FPN/PAN.")
    # tracking args
    parser.add_argument("--track_thresh", type=float, default=0.5)
    parser.add_argument("--track_buffer", type=int, default=30)
    parser.add_argument("--match_thresh", type=float, default=0.8)
    parser.add_argument("--min-box-area", type=float, default=10)
    parser.add_argument("--mot20", dest="mot20", default=False, action="store_true")
    # face args
    parser.add_argument("--face_thresh", type=float, default=0.55,
                        help="Face similarity threshold for identification.")
    return parser.parse_args()


class CamPredictor:
    """Lightweight ONNX predictor for CPU."""

    def __init__(self, args):
        self.rgb_means = (0.485, 0.456, 0.406)
        self.std = (0.229, 0.224, 0.225)
        self.args = args
        self.input_shape = tuple(map(int, args.input_shape.split(',')))
        self.session = onnxruntime.InferenceSession(args.model)

    def inference(self, ori_img, timer):
        img_info = {"id": 0}
        height, width = ori_img.shape[:2]
        img_info["height"] = height
        img_info["width"] = width
        img_info["raw_img"] = ori_img

        img, ratio = preprocess(ori_img, self.input_shape,
                                self.rgb_means, self.std)
        img_info["ratio"] = ratio

        ort_inputs = {'images': img[None, :, :, :]}
        timer.tic()
        output = self.session.run(None, ort_inputs)
        predictions = demo_postprocess(
            output[0], self.input_shape, p6=self.args.with_p6
        )[0]

        boxes = predictions[:, :4]
        scores = predictions[:, 4:5] * predictions[:, 5:]

        boxes_xyxy = np.ones_like(boxes)
        boxes_xyxy[:, 0] = boxes[:, 0] - boxes[:, 2] / 2.0
        boxes_xyxy[:, 1] = boxes[:, 1] - boxes[:, 3] / 2.0
        boxes_xyxy[:, 2] = boxes[:, 0] + boxes[:, 2] / 2.0
        boxes_xyxy[:, 3] = boxes[:, 1] + boxes[:, 3] / 2.0
        boxes_xyxy /= ratio
        dets = multiclass_nms(boxes_xyxy, scores,
                              nms_thr=self.args.nms_thr,
                              score_thr=self.args.score_thr)
        if dets is None:
            return np.empty((0, 5)), img_info
        return dets[:, :-1], img_info


# ── Colors ────────────────────────────────────────────────────────────
COLOR_GREEN  = (0, 255, 0)      # identified (matched in DB)
COLOR_YELLOW = (0, 255, 255)    # waiting / pending face detection
COLOR_RED    = (0, 0, 255)      # failed / no face found
COLOR_TEXT   = (255, 255, 255)


def draw_tracks(im, tlwhs, track_ids, person_ids, face_states,
                age_labels, frame_id, fps):
    """Draw bounding boxes with color-coded identification status.
    face_states: list of 'identified' | 'waiting' | 'failed'
    age_labels:  list of str or None
    """
    line_thickness = 2

    # FPS / frame info
    cv2.putText(im,
                f"frame: {frame_id}  fps: {fps:.1f}  tracks: {len(tlwhs)}",
                (10, 30), cv2.FONT_HERSHEY_PLAIN, 1.8, (0, 200, 255),
                thickness=2)

    for i, tlwh in enumerate(tlwhs):
        x1, y1, w, h = [int(v) for v in tlwh]
        x2, y2 = x1 + w, y1 + h
        tid = track_ids[i]
        pid = person_ids[i]
        state = face_states[i]
        age = age_labels[i] if i < len(age_labels) else None

        # Choose color based on state
        if state == 'identified':
            color = COLOR_GREEN
            label = f"ID:{pid}"
            if age:
                label += f" {age}"
            label += f" (T{tid})"
        elif state == 'waiting':
            color = COLOR_YELLOW
            label = f"T{tid} ..."
        else:  # 'failed'
            color = COLOR_RED
            label = f"T{tid} ?"

        # Draw box (always visible)
        cv2.rectangle(im, (x1, y1), (x2, y2), color, line_thickness)

        # Label background + text
        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX,
                                       0.6, 1)
        cv2.rectangle(im, (x1, y1 - th - 8), (x1 + tw + 4, y1), color, -1)
        cv2.putText(im, label, (x1 + 2, y1 - 4),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, COLOR_TEXT,
                    thickness=1, lineType=cv2.LINE_AA)
    return im


def main():
    args = get_args()
    predictor = CamPredictor(args)
    tracker = BYTETracker(args, frame_rate=30)
    timer = Timer()
    face_mgr = FaceManager(similarity_threshold=args.face_thresh)

    cap = cv2.VideoCapture(args.cam_id)
    if not cap.isOpened():
        logger.error(f"Cannot open camera {args.cam_id}")
        return

    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    logger.info(f"Camera opened: {width}x{height}")

    frame_id = 0
    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                logger.warning("Failed to grab frame, exiting.")
                break

            # ── Detection + Tracking ──────────────────────────────
            outputs, img_info = predictor.inference(frame, timer)
            online_targets = tracker.update(
                outputs,
                [img_info['height'], img_info['width']],
                [img_info['height'], img_info['width']],
            )

            online_tlwhs = []
            online_track_ids = []
            online_scores = []
            for t in online_targets:
                tlwh = t.tlwh
                tid = t.track_id
                vertical = tlwh[2] / tlwh[3] > 1.6
                if tlwh[2] * tlwh[3] > args.min_box_area and not vertical:
                    online_tlwhs.append(tlwh)
                    online_track_ids.append(tid)
                    online_scores.append(t.score)
            timer.toc()

            # ── Face Recognition ──────────────────────────────────
            person_ids = []
            face_states = []  # 'identified' | 'waiting' | 'failed'
            age_labels = []
            for i, tlwh in enumerate(online_tlwhs):
                tid = online_track_ids[i]
                pid, is_id, age = face_mgr.detect_and_identify(
                    frame, tlwh, tid, frame_id
                )
                person_ids.append(pid)
                age_labels.append(age)
                if is_id and pid is not None:
                    face_states.append('identified')
                elif tid in face_mgr.track_to_person:
                    face_states.append('identified')
                elif face_mgr.track_check_counter.get(tid, 0) > 0:
                    face_states.append('failed')  # tried but no face
                else:
                    face_states.append('waiting')  # first time, haven't tried yet

            # Cleanup stale tracks
            active_tids = set(online_track_ids)
            face_mgr.cleanup_tracks(active_tids)

            # ── Draw ──────────────────────────────────────────────
            fps = 1.0 / max(1e-5, timer.average_time)
            vis_img = draw_tracks(
                img_info['raw_img'].copy(),
                online_tlwhs, online_track_ids,
                person_ids, face_states, age_labels,
                frame_id + 1, fps,
            )

            cv2.imshow("ByteTrack + FaceID", vis_img)

            if frame_id % 20 == 0:
                n_id = sum(1 for s in face_states if s == 'identified')
                n_wait = sum(1 for s in face_states if s == 'waiting')
                logger.info(
                    f"Frame {frame_id} | {fps:.1f} fps | "
                    f"{len(online_tlwhs)} tracks | {n_id} identified | {n_wait} waiting"
                )

            key = cv2.waitKey(1) & 0xFF
            if key == 27 or key == ord('q'):
                break

            frame_id += 1

    except KeyboardInterrupt:
        logger.info("Interrupted by user.")
    finally:
        face_mgr.save_db()
        cap.release()
        cv2.destroyAllWindows()
        logger.info("Done.")


if __name__ == '__main__':
    main()
