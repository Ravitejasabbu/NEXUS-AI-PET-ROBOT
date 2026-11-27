import cv2

class PersonDetector:
    """OpenCV HOG person detector. Accuracy varies with camera and scene."""
    def __init__(self):
        self.hog = cv2.HOGDescriptor()
        self.hog.setSVMDetector(cv2.HOGDescriptor_getDefaultPeopleDetector())

    def detect(self, frame):
        rects, weights = self.hog.detectMultiScale(frame, winStride=(8, 8), padding=(8, 8), scale=1.05)
        return [(tuple(map(int, r)), float(w)) for r, w in zip(rects, weights)]
