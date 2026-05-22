from __future__ import annotations

import argparse
import time

import cv2

from hand_tracker import HandTracker
from music_visualizer import MusicVisualizer
from vfx_engine import VFXEngine


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="AI Gesture-Controlled Audio Reactive VFX System"
    )
    parser.add_argument("--camera", type=int, default=0, help="Webcam index")
    parser.add_argument("--width", type=int, default=1280, help="Capture width")
    parser.add_argument("--height", type=int, default=720, help="Capture height")
    parser.add_argument(
        "--music",
        type=str,
        default=None,
        help="Optional music file path for beat-synced playback analysis",
    )
    parser.add_argument(
        "--mic",
        action="store_true",
        help="Force live microphone input",
    )
    parser.add_argument(
        "--demo",
        action="store_true",
        help="Force demo pulse mode with no microphone input",
    )
    parser.add_argument(
        "--no-mirror",
        action="store_true",
        help="Disable mirrored selfie view",
    )
    return parser.parse_args()


def draw_hud(
    frame,
    fps: float,
    active_mode: str,
    gesture: str,
    finger_count: int,
    audio_state,
    manual_override: bool,
) -> None:
    overlay = frame.copy()
    cv2.rectangle(overlay, (18, 18), (480, 182), (8, 10, 22), -1)
    cv2.addWeighted(overlay, 0.34, frame, 0.66, 0, frame)

    lines = [
        "AI Gesture-Controlled Audio Reactive VFX System",
        f"Mode: {active_mode.upper()} {'(LOCKED)' if manual_override else '(GESTURE)'}",
        f"Gesture: {gesture} | Fingers: {finger_count}",
        f"Audio: {audio_state['source']} | Beat: {audio_state['beat_strength']:.2f}",
        f"FPS: {fps:.1f}",
    ]

    for idx, text in enumerate(lines):
        scale = 0.72 if idx == 0 else 0.58
        color = (255, 255, 255) if idx == 0 else (175, 235, 255)
        cv2.putText(
            frame,
            text,
            (32, 48 + idx * 28),
            cv2.FONT_HERSHEY_SIMPLEX,
            scale,
            color,
            2,
            cv2.LINE_AA,
        )

    controls = "Q/Esc quit | Space unlock gestures | 1-6 manual modes"
    cv2.putText(
        frame,
        controls,
        (32, frame.shape[0] - 28),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.55,
        (220, 220, 220),
        1,
        cv2.LINE_AA,
    )


def mode_from_key(key: int) -> str | None:
    mapping = {
        ord("1"): "fireball",
        ord("2"): "lightning",
        ord("3"): "neon",
        ord("4"): "explosion",
        ord("5"): "aura",
        ord("6"): "spell",
    }
    return mapping.get(key)


def main() -> None:
    args = parse_args()

    tracker = HandTracker()
    vfx = VFXEngine()
    use_microphone = args.mic or (not args.music and not args.demo)
    audio = MusicVisualizer(
        music_path=args.music,
        use_microphone=use_microphone,
    )
    audio.start()

    cap = cv2.VideoCapture(args.camera)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, args.width)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, args.height)

    if not cap.isOpened():
        raise RuntimeError("Could not open webcam. Check camera permissions or index.")

    active_mode = "aura"
    manual_override = False
    prev_time = time.perf_counter()

    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break

            if not args.no_mirror:
                frame = cv2.flip(frame, 1)

            tracking = tracker.process(frame)
            hand = tracking["primary"]
            audio_state = audio.update()
            mic_sound_active = bool(audio_state.get("sound_detected", True))
            effects_enabled = audio_state["source"] != "microphone" or mic_sound_active

            if hand is not None and not manual_override:
                active_mode = tracking["stable_mode"]

            if effects_enabled and tracking["pinch_started"] and hand is not None:
                vfx.trigger_explosion(
                    hand.pinch_point,
                    power=0.8 + float(audio_state["beat_strength"]),
                    color=(60, 200, 255),
                )

            if (
                effects_enabled
                and tracking["mode_changed"]
                and hand is not None
                and tracking["stable_mode"] == "explosion"
            ):
                vfx.trigger_explosion(hand.palm_center, power=1.05, color=(40, 180, 255))

            if effects_enabled:
                vfx.update(
                    hand=hand,
                    audio_state=audio_state,
                    active_mode=active_mode,
                    frame_shape=frame.shape,
                )
                frame = vfx.render(
                    frame=frame,
                    hand=hand,
                    audio_state=audio_state,
                    active_mode=active_mode,
                )
            else:
                silent_audio_state = dict(audio_state)
                silent_audio_state["intensity"] = 0.0
                silent_audio_state["bass"] = 0.0
                silent_audio_state["beat_pulse"] = False
                silent_audio_state["beat_strength"] = 0.0
                vfx.update(
                    hand=None,
                    audio_state=silent_audio_state,
                    active_mode=active_mode,
                    frame_shape=frame.shape,
                )
            tracker.draw_tracking(frame, tracking)

            current_time = time.perf_counter()
            fps = 1.0 / max(current_time - prev_time, 1e-5)
            prev_time = current_time

            gesture = tracking["stable_gesture"]
            finger_count = hand.finger_count if hand is not None else 0
            draw_hud(
                frame=frame,
                fps=fps,
                active_mode=active_mode,
                gesture=gesture,
                finger_count=finger_count,
                audio_state=audio_state,
                manual_override=manual_override,
            )

            status_text = str(audio_state["status"])
            cv2.putText(
                frame,
                status_text,
                (32, 158),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55,
                (120, 255, 180),
                1,
                cv2.LINE_AA,
            )

            cv2.imshow("AI Gesture-Controlled Audio Reactive VFX System", frame)
            key = cv2.waitKey(1) & 0xFF

            if key in (27, ord("q")):
                break
            if key == ord(" "):
                manual_override = False
            selected_mode = mode_from_key(key)
            if selected_mode is not None:
                active_mode = selected_mode
                manual_override = True

    finally:
        tracker.close()
        audio.stop()
        cap.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
