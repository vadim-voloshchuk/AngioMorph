"""Nearest-neighbour translation of a binary silhouette."""
import cv2 as cv
import numpy as np


def warp(x,d):
    M=np.array([[1.,0.,d[0]],[0.,1.,d[1]]])
    return cv.warpAffine(x.astype('u1'),M,x.shape[::-1],flags=cv.INTER_NEAREST)>0
