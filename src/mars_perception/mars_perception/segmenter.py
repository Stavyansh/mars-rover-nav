"""Runs the trained network with OpenCV. No PyTorch and no ROS needed here."""
import cv2
import numpy as np

from . import camera as C


class Segmenter:
    def __init__(self, model):
        self.net = cv2.dnn.readNetFromONNX(str(model))

    def __call__(self, rgb):
        """RGB image of any size -> label image of C.SIZE."""
        small = rgb if rgb.shape[1::-1] == C.SIZE else cv2.resize(rgb, C.SIZE, interpolation=cv2.INTER_AREA)
        self.net.setInput(cv2.dnn.blobFromImage(small, 1 / 255))
        return self.net.forward()[0].argmax(0).astype(np.uint8), small


def overlay(small, labels):
    return (0.5 * small + 0.5 * C.COLOURS[labels]).astype(np.uint8)
