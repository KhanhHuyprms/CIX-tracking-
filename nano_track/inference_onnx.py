# ---------------------------------------------------------------------
# Copyright 2025 Cix Technology Group Co., Ltd.  All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# ---------------------------------------------------------------------
"""
This is the script of nanotrack model for inference over onnxruntime.
"""
import cv2
from tracker import Tracker
import os
import onnxruntime as ort
import numpy as np
import torch
import argparse
def get_args():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--video_path",
        default="test_data/video2.mp4",
        help="path to the image file",
    )
    parser.add_argument(
        "--nanotrack_exampler_onnx_path", default="model/nanotrack_exampler.onnx", help="path to the onnx model file"
    )
    parser.add_argument(
        "--nanotrack_head_onnx_path", default="model/nanotrack_head.onnx", help="path to the onnx model file"
    )
    parser.add_argument(
        "--nanotrack_template_onnx_path", default="model/nanotrack_template.onnx", help="path to the onnx model file"
    )
    parser.add_argument(
        "--output_dir", default="./output", help="path to the result output"
    )
    args = parser.parse_args()
    return args


def main():
    args = get_args()
    nanotrack_exam_model = ort.InferenceSession(args.nanotrack_exampler_onnx_path)
    nanotrack_temp_model = ort.InferenceSession(args.nanotrack_template_onnx_path)
    nanotrack_head_model = ort.InferenceSession(args.nanotrack_head_onnx_path)
    os.makedirs(args.output_dir, exist_ok=True)
    output_path = os.path.join(args.output_dir, "onnx_" + os.path.basename(args.video_path))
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
            input_name = nanotrack_temp_model.get_inputs()[0].name
            zf = nanotrack_temp_model.run(None, {input_name: z})[0]
            print("init bbox : ", init_bbox)
            first = False
        else:
            x = tracker.track_preprocessing(frame)
            input_name = nanotrack_exam_model.get_inputs()[0].name
            xf = nanotrack_exam_model.run(None, {input_name: x})[0]
            input_names = [nanotrack_head_model.get_inputs()[0].name, nanotrack_head_model.get_inputs()[1].name]
            outputs = nanotrack_head_model.run(None, {input_names[0]: zf, input_names[1]: xf})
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


if __name__ == '__main__':
    main()
