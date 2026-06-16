# ---------------------------------------------------------------------
# Copyright 2025 Cix Technology Group Co., Ltd.  All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# ---------------------------------------------------------------------
import numpy as np
import cv2
from collections import namedtuple

class BaseTracker(object):
    def init(self, img, bbox):
        """
        img(np.ndarray): BGR image
        bbox: Bounding Box => [x, y, w, h]
        """
        raise NotImplementedError

    def track(self, img):
        """
        img(np.ndarray): BGR image
        bbox: Bounding Box => [x, y, w, h]
        """
        raise NotImplementedError

class SiameseTracker(BaseTracker):
    def get_subwindow(self, im, pos, model_sz, original_sz, avg_chans):
        """
        im: BGR image
        pos: center position
        model_sz: exemplar size
        original_sz: original size
        avg_chans: channel average

        return: np.ndarray, not tensor
        """
        if isinstance(pos, float):
            pos = [pos, pos]
        sz = original_sz
        im_sz = im.shape
        c = (original_sz + 1) / 2
        context_xmin = np.floor(pos[0] - c + 0.5)
        context_xmax = context_xmin + sz - 1
        context_ymin = np.floor(pos[1] - c + 0.5)
        context_ymax = context_ymin + sz - 1
        left_pad = int(max(0., -context_xmin))
        top_pad = int(max(0., -context_ymin))
        right_pad = int(max(0., context_xmax - im_sz[1] + 1))
        bottom_pad = int(max(0., context_ymax - im_sz[0] + 1))

        context_xmin = context_xmin + left_pad
        context_xmax = context_xmax + left_pad
        context_ymin = context_ymin + top_pad
        context_ymax = context_ymax + top_pad

        r, c, k = im.shape
        if any([top_pad, bottom_pad, left_pad, right_pad]):
            size = (r + top_pad + bottom_pad, c + left_pad + right_pad, k)
            te_im = np.zeros(size, np.uint8)
            te_im[top_pad:top_pad + r, left_pad:left_pad + c, :] = im
            if top_pad:
                te_im[0:top_pad, left_pad:left_pad + c, :] = avg_chans
            if bottom_pad:
                te_im[r + top_pad:, left_pad:left_pad + c, :] = avg_chans
            if left_pad:
                te_im[:, 0:left_pad, :] = avg_chans
            if right_pad:
                te_im[:, c + left_pad:, :] = avg_chans
            im_patch = te_im[int(context_ymin):int(context_ymax + 1),
                             int(context_xmin):int(context_xmax + 1), :]
        else:
            im_patch = im[int(context_ymin):int(context_ymax + 1),
                          int(context_xmin):int(context_xmax + 1), :]

        if not np.array_equal(model_sz, original_sz):
            im_patch = cv2.resize(im_patch, (model_sz, model_sz))
        im_patch = im_patch.transpose(2, 0, 1)
        im_patch = im_patch[np.newaxis, :, :, :]
        im_patch = im_patch.astype(np.float32)
        return im_patch


def corner2center(corner):
    """ convert (x1, y1, x2, y2) to (cx, cy, w, h)
    Args:
        conrner: Corner or np.array (4*N)
    Return:
        Center or np.array (4 * N)
    """
    if isinstance(corner, Corner):
        x1, y1, x2, y2 = corner
        return Center((x1 + x2) * 0.5, (y1 + y2) * 0.5, (x2 - x1), (y2 - y1))
    else:
        x1, y1, x2, y2 = corner[0], corner[1], corner[2], corner[3]
        x = (x1 + x2) * 0.5
        y = (y1 + y2) * 0.5
        w = x2 - x1
        h = y2 - y1
        return x, y, w, h


class Config:
    TRACK_CONTEXT_AMOUNT     = 0.5
    TRACK_EXEMPLAR_SIZE      = 127
    TRACK_INSTANCE_SIZE      = 255
    TRACK_OUTPUT_SIZE        = 16

    TRACK_PENALTY_K          = 0.16
    TRACK_WINDOW_INFLUENCE   = 0.46
    TRACK_LR                 = 0.34
    POINT_STRIDE             = 8

config = Config
Corner = namedtuple('Corner', 'x1 y1 x2 y2')
BBox = Corner
Center = namedtuple('Center', 'x y w h')

class Tracker(SiameseTracker):
    def __init__(self):
        self.score_size = config.TRACK_OUTPUT_SIZE
        hanning = np.hanning(self.score_size)
        window  = np.outer(hanning, hanning)
        self.cls_out_channels = 2
        self.window = window.flatten()
        self.points = self.generate_points(config.POINT_STRIDE, self.score_size)

    def generate_points(self, stride, size):
        ori = - (size // 2) * stride
        x, y = np.meshgrid([ori + stride * dx for dx in np.arange(0, size)],
                           [ori + stride * dy for dy in np.arange(0, size)])
        points = np.zeros((size * size, 2), dtype=np.float32)
        points[:, 0], points[:, 1] = x.astype(np.float32).flatten(), y.astype(np.float32).flatten()
        return points

    def _convert_bbox(self, delta, point):
        delta = delta.permute(1, 2, 3, 0).contiguous().view(4, -1)
        delta = delta.detach().cpu().numpy()
        delta[0, :] = point[:, 0] - delta[0, :] #x1
        delta[1, :] = point[:, 1] - delta[1, :] #y1
        delta[2, :] = point[:, 0] + delta[2, :] #x2
        delta[3, :] = point[:, 1] + delta[3, :] #y2
        delta[0, :], delta[1, :], delta[2, :], delta[3, :] = corner2center(delta)
        return delta

    def _convert_score(self, score):
        if self.cls_out_channels == 1:
            score = score.permute(1, 2, 3, 0).contiguous().view(-1)
            score = score.sigmoid().detach().cpu().numpy()
        else:
            score = score.permute(1, 2, 3, 0).contiguous().view(self.cls_out_channels, -1).permute(1, 0)
            score = score.softmax(1).detach()[:, 1].cpu().numpy()
        return score

    def _bbox_clip(self, cx, cy, width, height, boundary):
        cx = max(0, min(cx, boundary[1]))
        cy = max(0, min(cy, boundary[0]))
        width = max(10, min(width, boundary[1]))
        height = max(10, min(height, boundary[0]))
        return cx, cy, width, height

    def init(self, img, bbox):
        """
        args:
            img(np.ndarray): BGR image
            bbox: Bounding Box => [x, y, w, h]
        return:
            void
        """
        self.center_pos = np.array([bbox[0] + (bbox[2]-1) / 2,
                                    bbox[1] + (bbox[3]-1) / 2])
        self.size = np.array([bbox[2], bbox[3]])
        w_z = self.size[0] + config.TRACK_CONTEXT_AMOUNT * np.sum(self.size)
        h_z = self.size[1] + config.TRACK_CONTEXT_AMOUNT * np.sum(self.size)
        s_z = round(np.sqrt(w_z * h_z))
        self.channel_average = np.mean(img, axis=(0, 1))
        z_crop = self.get_subwindow(img, self.center_pos,
                                    config.TRACK_EXEMPLAR_SIZE,
                                    s_z, self.channel_average)
        return z_crop

    def track_preprocessing(self, img):
        """
        args:
            img(np.ndarray): BGR image
        return:
            bbox(list): [x, y, width, height]
        """
        w_z = self.size[0] + config.TRACK_CONTEXT_AMOUNT * np.sum(self.size)
        h_z = self.size[1] + config.TRACK_CONTEXT_AMOUNT * np.sum(self.size)
        s_z = round(np.sqrt(w_z * h_z))
        self.scale_z = config.TRACK_EXEMPLAR_SIZE / s_z
        s_x = s_z * (config.TRACK_INSTANCE_SIZE / config.TRACK_EXEMPLAR_SIZE) 
        x_crop = self.get_subwindow(img, self.center_pos,
                                    config.TRACK_INSTANCE_SIZE,
                                    round(s_x), self.channel_average)
        return x_crop

    def track(self, img, cls, loc):
        score = self._convert_score(cls)
        bbox  = self._convert_bbox(loc, self.points)
        def change(r):
            return np.maximum(r, 1. / r)

        def sz(w, h):
            pad = (w + h) * 0.5
            return np.sqrt((w + pad) * (h + pad))

        s_c = change(sz(bbox[2, :], bbox[3, :]) /
                    (sz(self.size[0]*self.scale_z, self.size[1]*self.scale_z)))

        r_c = change((self.size[0] / self.size[1]) /
                     (bbox[2, :] / bbox[3, :]))

        penalty = np.exp(-(r_c * s_c - 1) * config.TRACK_PENALTY_K)
        pscore = penalty * score
        pscore = pscore * (1 - config.TRACK_WINDOW_INFLUENCE) + \
            self.window * config.TRACK_WINDOW_INFLUENCE
        best_idx = np.argmax(pscore)
        bbox = bbox[:, best_idx] / self.scale_z
        lr = penalty[best_idx] * score[best_idx] * config.TRACK_LR
        cx = bbox[0] + self.center_pos[0]
        cy = bbox[1] + self.center_pos[1]
        width  = self.size[0] * (1 - lr) + bbox[2] * lr
        height = self.size[1] * (1 - lr) + bbox[3] * lr
        cx, cy, width, height = self._bbox_clip(cx, cy, width, height, img.shape[:2])
        self.center_pos = np.array([cx, cy])
        self.size       = np.array([width, height])
        bbox = [cx - width / 2,
                cy - height / 2,
                width,
                height]
        best_score = score[best_idx]
        return {
                'bbox': bbox,
                'best_score': best_score
               }