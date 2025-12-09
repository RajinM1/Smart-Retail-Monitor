# src/tracker.py
import numpy as np
import math
import time

class CentroidTracker:
    """
    Lightweight centroid-based tracker for short-term identity persistence.
    Assigns an integer ID to each detection based on nearest-centroid matching.
    """
    def __init__(self, max_lost=30, dist_thresh=80):
        # max_lost: max frames to keep "lost" object before deregistering
        self.next_object_id = 0
        self.objects = dict()  # object_id -> centroid
        self.lost = dict()     # object_id -> number of consecutive lost frames
        self.max_lost = max_lost
        self.dist_thresh = dist_thresh

    def _distance(self, a, b):
        return math.hypot(a[0]-b[0], a[1]-b[1])

    def update(self, detections):
        """
        detections: list of bbox tuples (x1,y1,x2,y2)
        returns: dict object_id -> bbox
        """
        if len(detections) == 0:
            # increase lost count
            remove_ids = []
            for oid in list(self.lost.keys()):
                self.lost[oid] += 1
                if self.lost[oid] > self.max_lost:
                    remove_ids.append(oid)
            for oid in remove_ids:
                self.objects.pop(oid, None)
                self.lost.pop(oid, None)
            return {oid: None for oid in self.objects.keys()}

        centroids = []
        for (x1,y1,x2,y2) in detections:
            cx = int((x1 + x2)/2)
            cy = int((y1 + y2)/2)
            centroids.append((cx,cy))

        if len(self.objects) == 0:
            for c in centroids:
                oid = self.next_object_id
                self.objects[oid] = c
                self.lost[oid] = 0
                self.next_object_id += 1
            return {oid: detections[i] for i, oid in enumerate(range(self.next_object_id - len(centroids), self.next_object_id))}

        # match existing objects to new centroids
        object_ids = list(self.objects.keys())
        object_centroids = list(self.objects.values())

        # distance matrix
        D = np.zeros((len(object_centroids), len(centroids)))
        for i,oc in enumerate(object_centroids):
            for j,cc in enumerate(centroids):
                D[i,j] = self._distance(oc, cc)

        rows = D.min(axis=1).argsort()
        cols = D.argmin(axis=1)[rows]

        assigned_rows = set()
        assigned_cols = set()
        new_mapping = {}

        for r,c in zip(rows, cols):
            if r in assigned_rows or c in assigned_cols:
                continue
            if D[r,c] > self.dist_thresh:
                continue
            oid = object_ids[r]
            self.objects[oid] = centroids[c]
            self.lost[oid] = 0
            new_mapping[oid] = detections[c]
            assigned_rows.add(r)
            assigned_cols.add(c)

        # unassigned detections -> register
        for j,c in enumerate(centroids):
            if j not in assigned_cols:
                oid = self.next_object_id
                self.objects[oid] = c
                self.lost[oid] = 0
                new_mapping[oid] = detections[j]
                self.next_object_id += 1

        # unassigned existing -> increase lost count
        for i, oid in enumerate(object_ids):
            if i not in assigned_rows:
                self.lost[oid] += 1
                if self.lost[oid] > self.max_lost:
                    self.objects.pop(oid, None)
                    self.lost.pop(oid, None)

        return new_mapping
