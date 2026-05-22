from __future__ import annotations

from collections import Counter, deque
from dataclasses import dataclass
from typing import Deque, Dict, List, Optional, Tuple

import cv2
import mediapipe as mp
import numpy as np


Point = Tuple[int, int]


@dataclass
class HandState:
    handedness: str
    bbox: Tuple[int, int, int, int]
    palm_center: Point
    index_tip: Point
    finger_states: Dict[str, bool]
    finger_count: int
    gesture: str
    mode: str
    pinch_distance: float
    pinch_point: Point
    is_pinch: bool
    landmarks_px: Dict[int, Point]
    landmarks_obj: object


class HandTracker:
    """Real-time MediaPipe hand tracking with simple gesture recognition."""

    GESTURE_TO_MODE = {
        "one_finger": "fireball",
        "two_fingers": "lightning",
        "three_fingers": "neon",
        "closed_fist": "explosion",
        "open_palm": "aura",
        "magic_spell": "spell",
    }

    def __init__(
        self,
        max_num_hands: int = 1,
        min_detection_confidence: float = 0.65,
        min_tracking_confidence: float = 0.6,
        history_size: int = 6,
    ) -> None:
        self.mp_hands = mp.solutions.hands
        self.mp_draw = mp.solutions.drawing_utils
        self.mp_styles = mp.solutions.drawing_styles
        self.hands = self.mp_hands.Hands(
            static_image_mode=False,
            max_num_hands=max_num_hands,
            min_detection_confidence=min_detection_confidence,
            min_tracking_confidence=min_tracking_confidence,
        )
        self.gesture_history: Deque[str] = deque(maxlen=history_size)
        self.mode_history: Deque[str] = deque(maxlen=history_size)
        self.prev_stable_gesture = "idle"
        self.prev_stable_mode = "aura"
        self.prev_primary_pinch = False

    def process(self, frame: np.ndarray) -> Dict[str, object]:
        frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = self.hands.process(frame_rgb)
        frame_h, frame_w = frame.shape[:2]

        hands_found: List[HandState] = []
        if results.multi_hand_landmarks and results.multi_handedness:
            for landmarks_obj, handedness_obj in zip(
                results.multi_hand_landmarks, results.multi_handedness
            ):
                handedness = handedness_obj.classification[0].label
                hand_state = self._build_hand_state(
                    landmarks_obj=landmarks_obj,
                    handedness=handedness,
                    frame_w=frame_w,
                    frame_h=frame_h,
                )
                hands_found.append(hand_state)

        primary = max(
            hands_found,
            key=lambda hand: (hand.bbox[2] - hand.bbox[0]) * (hand.bbox[3] - hand.bbox[1]),
            default=None,
        )

        stable_gesture = self.prev_stable_gesture
        stable_mode = self.prev_stable_mode
        pinch_started = False
        gesture_changed = False
        mode_changed = False

        if primary is not None:
            self.gesture_history.append(primary.gesture)
            self.mode_history.append(primary.mode)
            stable_gesture = self._majority_vote(self.gesture_history, fallback=primary.gesture)
            stable_mode = self._majority_vote(self.mode_history, fallback=primary.mode)
            pinch_started = primary.is_pinch and not self.prev_primary_pinch
            gesture_changed = stable_gesture != self.prev_stable_gesture
            mode_changed = stable_mode != self.prev_stable_mode
            self.prev_primary_pinch = primary.is_pinch
        else:
            self.gesture_history.clear()
            self.mode_history.clear()
            self.prev_primary_pinch = False
            stable_gesture = "idle"
            stable_mode = self.prev_stable_mode

        self.prev_stable_gesture = stable_gesture
        self.prev_stable_mode = stable_mode

        return {
            "hands": hands_found,
            "primary": primary,
            "stable_gesture": stable_gesture,
            "stable_mode": stable_mode,
            "pinch_started": pinch_started,
            "gesture_changed": gesture_changed,
            "mode_changed": mode_changed,
        }

    def draw_tracking(self, frame: np.ndarray, tracking_data: Dict[str, object]) -> np.ndarray:
        """Minimal tracking overlay for a cleaner AR look."""
        for hand in tracking_data["hands"]:
            cv2.circle(frame, hand.palm_center, 8, (120, 255, 200), 2, cv2.LINE_AA)
            for idx in (4, 8, 12, 16, 20):
                tip = hand.landmarks_px[idx]
                cv2.circle(frame, tip, 6, (255, 255, 255), -1, cv2.LINE_AA)
                cv2.circle(frame, tip, 12, (120, 255, 220), 1, cv2.LINE_AA)
        return frame

    def close(self) -> None:
        self.hands.close()

    def _build_hand_state(
        self,
        landmarks_obj: object,
        handedness: str,
        frame_w: int,
        frame_h: int,
    ) -> HandState:
        landmarks_px: Dict[int, Point] = {}
        xs: List[int] = []
        ys: List[int] = []

        for idx, landmark in enumerate(landmarks_obj.landmark):
            x = int(np.clip(landmark.x * frame_w, 0, frame_w - 1))
            y = int(np.clip(landmark.y * frame_h, 0, frame_h - 1))
            landmarks_px[idx] = (x, y)
            xs.append(x)
            ys.append(y)

        bbox = (min(xs), min(ys), max(xs), max(ys))
        palm_center = self._compute_palm_center(landmarks_px)
        finger_states = self._get_finger_states(landmarks_px)
        finger_count = sum(finger_states.values())
        pinch_distance = self._normalized_distance(
            landmarks_px[4], landmarks_px[8], landmarks_px[0], landmarks_px[9]
        )
        pinch_point = self._midpoint(landmarks_px[4], landmarks_px[8])
        is_pinch = pinch_distance < 0.38
        gesture = self._classify_gesture(finger_states, finger_count, is_pinch)
        mode = self.GESTURE_TO_MODE.get(gesture, self.prev_stable_mode)

        return HandState(
            handedness=handedness,
            bbox=bbox,
            palm_center=palm_center,
            index_tip=landmarks_px[8],
            finger_states=finger_states,
            finger_count=finger_count,
            gesture=gesture,
            mode=mode,
            pinch_distance=pinch_distance,
            pinch_point=pinch_point,
            is_pinch=is_pinch,
            landmarks_px=landmarks_px,
            landmarks_obj=landmarks_obj,
        )

    def _get_finger_states(self, landmarks_px: Dict[int, Point]) -> Dict[str, bool]:
        wrist = landmarks_px[0]
        index_mcp = landmarks_px[5]
        thumb_tip = landmarks_px[4]
        thumb_ip = landmarks_px[3]
        thumb_base_ref = landmarks_px[2]

        thumb_span = np.linalg.norm(np.subtract(thumb_tip, index_mcp))
        thumb_fold = np.linalg.norm(np.subtract(thumb_ip, index_mcp))
        thumb_base = np.linalg.norm(np.subtract(thumb_base_ref, wrist))
        thumb_open = thumb_span > max(thumb_fold * 1.1, thumb_base * 0.55)

        finger_map = {
            "thumb": thumb_open,
            "index": self._is_finger_open(landmarks_px[8], landmarks_px[6], landmarks_px[5]),
            "middle": self._is_finger_open(landmarks_px[12], landmarks_px[10], landmarks_px[9]),
            "ring": self._is_finger_open(landmarks_px[16], landmarks_px[14], landmarks_px[13]),
            "pinky": self._is_finger_open(landmarks_px[20], landmarks_px[18], landmarks_px[17]),
        }
        return finger_map

    @staticmethod
    def _is_finger_open(tip: Point, pip: Point, mcp: Point) -> bool:
        return tip[1] < pip[1] - 10 and tip[1] < mcp[1] - 5

    @staticmethod
    def _compute_palm_center(landmarks_px: Dict[int, Point]) -> Point:
        palm_indices = [0, 1, 5, 9, 13, 17]
        palm_points = np.array([landmarks_px[idx] for idx in palm_indices], dtype=np.float32)
        center = palm_points.mean(axis=0)
        return int(center[0]), int(center[1])

    @staticmethod
    def _midpoint(a: Point, b: Point) -> Point:
        return (a[0] + b[0]) // 2, (a[1] + b[1]) // 2

    @staticmethod
    def _normalized_distance(point_a: Point, point_b: Point, ref_a: Point, ref_b: Point) -> float:
        dist = np.linalg.norm(np.subtract(point_a, point_b))
        scale = max(np.linalg.norm(np.subtract(ref_a, ref_b)), 1.0)
        return float(dist / scale)

    def _classify_gesture(
        self, finger_states: Dict[str, bool], finger_count: int, is_pinch: bool
    ) -> str:
        index_up = finger_states["index"]
        middle_up = finger_states["middle"]
        ring_up = finger_states["ring"]
        pinky_up = finger_states["pinky"]
        thumb_up = finger_states["thumb"]

        if finger_count == 0:
            return "closed_fist"
        if finger_count == 5:
            return "open_palm"
        if index_up and not middle_up and not ring_up and not pinky_up:
            return "one_finger"
        if index_up and middle_up and not ring_up and not pinky_up:
            return "two_fingers"
        if index_up and middle_up and ring_up and not pinky_up:
            return "three_fingers"
        if finger_count == 4 and not thumb_up:
            return "magic_spell"
        if is_pinch:
            return "pinch"
        return "unknown"

    @staticmethod
    def _majority_vote(values: Deque[str], fallback: str) -> str:
        if not values:
            return fallback
        count = Counter(values)
        return count.most_common(1)[0][0]
