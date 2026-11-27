"""Pixel geometry used by the prepared video datasets."""

import random

import cv2
import numpy as np
from skimage.transform import resize, rotate

JOINT_FLIP = (5, 4, 3, 2, 1, 0, 11, 10, 9, 8, 7, 6, 12, 13, 14, 15, 16, 17, 18, 19, 21, 20, 23, 22)
SMPL_JOINT_FLIP = (0, 2, 1, 3, 5, 4, 6, 8, 7, 9, 11, 10, 12, 14, 13, 15, 17, 16, 19, 18, 21, 20, 23, 22)
SMPL_ROTATION_FLIP = [3 * joint + axis for joint in SMPL_JOINT_FLIP for axis in range(3)]


def get_transform(center, scale, res, rot=0):
    """Generate transformation matrix."""
    h = 200 * scale + 1e-6
    t = np.zeros((3, 3))
    t[0, 0] = float(res[1]) / h
    t[1, 1] = float(res[0]) / h
    t[0, 2] = res[1] * (-float(center[0]) / h + .5)
    t[1, 2] = res[0] * (-float(center[1]) / h + .5)
    t[2, 2] = 1
    if not rot == 0:
        rot = -rot # To match direction of rotation from cropping
        rot_mat = np.zeros((3,3))
        rot_rad = rot * np.pi / 180
        sn,cs = np.sin(rot_rad), np.cos(rot_rad)
        rot_mat[0,:2] = [cs, -sn]
        rot_mat[1,:2] = [sn, cs]
        rot_mat[2,2] = 1
        # Need to rotate around center
        t_mat = np.eye(3)
        t_mat[0,2] = -res[1]/2
        t_mat[1,2] = -res[0]/2
        t_inv = t_mat.copy()
        t_inv[:2,2] *= -1
        t = np.dot(t_inv,np.dot(rot_mat,np.dot(t_mat,t)))
    return t


def transform(pt, center, scale, res, invert=0, rot=0, asint=True):
    """Transform pixel location to different reference."""
    t = get_transform(center, scale, res, rot=rot)
    if invert:
        t = np.linalg.inv(t)
    new_pt = np.array([pt[0]-1, pt[1]-1, 1.]).T
    new_pt = np.dot(t, new_pt)

    if asint:
        return new_pt[:2].astype(int)+1
    else:
        return new_pt[:2]+1


def crop_crop(img, center, scale, res, rot=0):
    """Crop image according to the supplied bounding box."""
    # Upper left point
    ul = np.array(transform([1, 1], center, scale, res, invert=1))-1
    # Bottom right point
    br = np.array(transform([res[0]+1,
                             res[1]+1], center, scale, res, invert=1))-1

    # Padding so that when rotated proper amount of context is included
    pad = int(np.linalg.norm(br - ul) / 2 - float(br[1] - ul[1]) / 2)
    if not rot == 0:
        ul -= pad
        br += pad

    new_shape = [br[1] - ul[1], br[0] - ul[0]]
    if len(img.shape) > 2:
        new_shape.append(img.shape[2])
    new_img = np.zeros(new_shape)


    if new_img.shape[0] > img.shape[0]:
        p = (new_img.shape[0] - img.shape[0]) / 2
        p = int(p)
        new_img = cv2.copyMakeBorder(img, p, p, p, p, cv2.BORDER_REPLICATE)

    # Range to fill new array
    new_x = max(0, -ul[0]), min(br[0], len(img[0])) - ul[0]
    new_y = max(0, -ul[1]), min(br[1], len(img)) - ul[1]
    # Range to sample from original image
    old_x = max(0, ul[0]), min(len(img[0]), br[0])
    old_y = max(0, ul[1]), min(len(img), br[1])
    new_img[new_y[0]:new_y[1], new_x[0]:new_x[1]] = img[old_y[0]:old_y[1],
                                                        old_x[0]:old_x[1]]

    if not rot == 0:
        # Remove padding
        new_img = rotate(new_img, rot)
        new_img = new_img[pad:-pad, pad:-pad]

    new_img = resize(new_img, res)
    return new_img


def rot_aa(aa, rot):
    """Rotate axis angle parameters."""
    # pose parameters
    R = np.array([[np.cos(np.deg2rad(-rot)), -np.sin(np.deg2rad(-rot)), 0],
                  [np.sin(np.deg2rad(-rot)), np.cos(np.deg2rad(-rot)), 0],
                  [0, 0, 1]])
    # find the rotation of the body in camera frame
    per_rdg, _ = cv2.Rodrigues(aa)
    # apply the global rotation to the global orientation
    resrot, _ = cv2.Rodrigues(np.dot(R,per_rdg))
    aa = (resrot.T)[0]
    return aa



def add_occluders(rgb, occluders):
    """Overlay random Pascal VOC cutouts as in Sárándi et al., 2018."""
    output = rgb.copy()
    image_size = np.array(output.shape[:2][::-1])
    image_scale = min(image_size) / 256
    for _ in range(np.random.randint(1, 8)):
        cutout = random.choice(occluders)
        center = np.random.uniform([0, 0], image_size)
        scale = np.random.uniform(0.2, 1.0) * image_scale
        width, height = np.round(np.array(cutout.shape[:2][::-1]) * scale).astype(int)
        cutout = cv2.resize(cutout, (width, height), interpolation=cv2.INTER_AREA)
        left, top = np.rint(center).astype(int) - np.array([width, height]) // 2
        x0, y0 = max(0, left), max(0, top)
        x1, y1 = min(image_size[0], left + width), min(image_size[1], top + height)
        patch = cutout[y0 - top:y1 - top, x0 - left:x1 - left]
        target = output[y0:y1, x0:x1]
        opacity = patch[..., 3:].astype(np.float32) / 255
        target[:] = opacity * patch[..., :3] + (1 - opacity) * target
    return output
