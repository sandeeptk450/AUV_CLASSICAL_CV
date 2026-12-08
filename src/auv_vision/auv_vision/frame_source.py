"""Read frames from a camera, a video file, an image or a folder of images.

Shared by hsv_tuner and classical_vision_offline (no ROS needed).
"""

import os

import cv2

IMAGE_EXTENSIONS = ('.png', '.jpg', '.jpeg', '.bmp', '.tif', '.tiff')


class FrameSource:
    """Iterate over (name, frame) pairs from ``source``.

    ``source`` may be a camera index ("0"), a video file, one image or a
    folder of images. A single image is returned once.
    """

    def __init__(self, source):
        """Open the source; raise FileNotFoundError / RuntimeError if it fails."""
        self.source = str(source)
        self.images = []
        self.capture = None
        if self.source.isdigit():
            self.capture = cv2.VideoCapture(int(self.source))
        elif os.path.isdir(self.source):
            self.images = sorted(
                os.path.join(self.source, f) for f in os.listdir(self.source)
                if f.lower().endswith(IMAGE_EXTENSIONS))
            if not self.images:
                raise FileNotFoundError(f'no images in folder {self.source}')
        elif self.source.lower().endswith(IMAGE_EXTENSIONS):
            if not os.path.isfile(self.source):
                raise FileNotFoundError(self.source)
            self.images = [self.source]
        else:
            if not os.path.isfile(self.source):
                raise FileNotFoundError(self.source)
            self.capture = cv2.VideoCapture(self.source)
        if self.capture is not None and not self.capture.isOpened():
            raise RuntimeError(f'cannot open camera/video {self.source}')

    @property
    def is_video(self):
        """True for cameras and video files."""
        return self.capture is not None

    def fps(self, default=15.0):
        """Frame rate of a video, or ``default``."""
        if self.capture is None:
            return default
        fps = self.capture.get(cv2.CAP_PROP_FPS)
        return fps if fps and fps > 0 else default

    def __iter__(self):
        """Yield (name, BGR frame)."""
        if self.capture is not None:
            index = 0
            while True:
                ok, frame = self.capture.read()
                if not ok:
                    break
                yield f'frame_{index:06d}', frame
                index += 1
            return
        for path in self.images:
            frame = cv2.imread(path)
            if frame is not None:
                yield os.path.splitext(os.path.basename(path))[0], frame

    def release(self):
        """Close the camera/video."""
        if self.capture is not None:
            self.capture.release()
