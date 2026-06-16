# ---------------------------------------------------------------------
# Copyright 2025 Cix Technology Group Co., Ltd.  All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# ---------------------------------------------------------------------
"""
This is the script of cix noe umd api for inference over npu.
"""
import cv2
from tracker import Tracker
import os
import numpy as np
import torch
import argparse
import sys
_abs_path = os.path.join(os.path.dirname(__file__), "../../../../")
sys.path.append(_abs_path)
from NOE_Engine import EngineInfer


def get_args():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--video_path",
        default="test_data/video2.mp4",
        help="path to the image file",
    )
    parser.add_argument(
        "--nanotrack_exampler_model_path", default="nanotrack_exampler.cix", help="path to the cix model file"
    )
    parser.add_argument(
        "--nanotrack_head_model_path", default="nanotrack_head.cix", help="path to the cix model file"
    )
    parser.add_argument(
        "--nanotrack_template_model_path", default="nanotrack_template.cix", help="path to the cix model file"
    )
    parser.add_argument(
        "--output_dir", default="./output", help="path to the result output"
    )
    args = parser.parse_args()
    return args


def main():
    args = get_args()
    nanotrack_exam_model = EngineInfer(args.nanotrack_exampler_model_path)
    nanotrack_temp_model = EngineInfer(args.nanotrack_template_model_path)
    nanotrack_head_model = EngineInfer(args.nanotrack_head_model_path)
    os.makedirs(args.output_dir, exist_ok=True)
    output_path = os.path.join(args.output_dir, "npu_" + os.path.basename(args.video_path))
    tracker = Tracker()
    video_path = args.video_path
    cap = cv2.VideoCapture(video_path)
    first = True
    save_video = True

    if save_video:
        print('Save Video Path : ', output_path)
        outVideo = cv2.VideoWriter(output_path,
                                   cv2.VideoWriter_fourcc(*'mp4v'),
                                   int(cap.get(cv2.CAP_PROP_FPS)),
                                   (int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))))
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        if first:
            init_bbox = [710, 308, 135, 197]
            z = tracker.init(frame, init_bbox)
            zf = nanotrack_temp_model.forward([z])[0]
            zf = np.reshape(zf, (1, 48, 8, 8))
            print("init bbox : ", init_bbox)
            first = False
        else:
            x = tracker.track_preprocessing(frame)
            xf = nanotrack_exam_model.forward([x])[0]
            xf = np.reshape(xf, (1, 48, 16, 16))

            outputs = nanotrack_head_model.forward([zf, xf])
            cls = np.reshape(outputs[0], (1, 2, 16, 16))
            loc = np.reshape(outputs[1], (1, 4,16, 16))

            cls = torch.from_numpy(cls)
            loc = torch.from_numpy(loc)
            outputs = tracker.track(frame,cls, loc)
            bbox = list(map(int, outputs['bbox']))
            cv2.rectangle(frame, (bbox[0], bbox[1]),
                                 (bbox[0] + bbox[2], bbox[1] + bbox[3]),
                                 (0, 255, 0), 3)
        if save_video:
            outVideo.write(frame)

    if save_video:
        outVideo.release()
    nanotrack_exam_model.clean()
    nanotrack_temp_model.clean()
    nanotrack_head_model.clean()


if __name__ == '__main__':
    main()
