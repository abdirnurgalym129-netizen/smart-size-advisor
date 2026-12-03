"""Computer-vision body measurement estimator using MediaPipe Pose + OpenCV."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import cv2
import mediapipe as mp
import numpy as np


@dataclass(frozen=True)
class BodyMeasurements:
    """Estimated body measurements in centimeters derived from a full-body photo."""

    height_cm: float
    shoulder_width_cm: float
    chest_circumference_cm: float
    torso_length_cm: float
    hip_width_cm: float
    confidence: float
    warnings: tuple[str, ...] = ()


class PoseDetectionError(ValueError):
    """Raised when a full-body pose cannot be reliably detected in the image."""


def _landmark_xy(landmark, width: int, height: int) -> np.ndarray:
    return np.array([landmark.x * width, landmark.y * height], dtype=np.float64)


def analyze_body_photo(
    image_bgr: np.ndarray,
    height_cm: float,
    min_visibility: float = 0.5,
) -> tuple[BodyMeasurements, np.ndarray]:
    """Estimate body dimensions in cm from a full-body front-facing photo.

    Uses the user's known height as the metric scale reference. Because a 2D
    front photo cannot directly observe front-to-back depth, chest circumference
    is approximated from biacromial shoulder width using an elliptical model.

    Returns:
        (BodyMeasurements, annotated_bgr_image)
    """
    if image_bgr is None or image_bgr.size == 0:
        raise PoseDetectionError("Empty image provided.")
    if not (100.0 <= height_cm <= 230.0):
        raise PoseDetectionError("Height must be between 100 and 230 cm.")

    img_h, img_w = image_bgr.shape[:2]
    image_rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)

    mp_pose = mp.solutions.pose
    with mp_pose.Pose(
        static_image_mode=True,
        model_complexity=1,
        enable_segmentation=False,
        min_detection_confidence=0.5,
    ) as pose:
        results = pose.process(image_rgb)

    if not results.pose_landmarks:
        raise PoseDetectionError(
            "Не удалось распознать человека на фото. Убедитесь, что вы стоите в полный рост при хорошем освещении."
        )

    lm = results.pose_landmarks.landmark
    pl = mp_pose.PoseLandmark

    required_ids = [
        pl.LEFT_EYE,
        pl.RIGHT_EYE,
        pl.LEFT_SHOULDER,
        pl.RIGHT_SHOULDER,
        pl.LEFT_HIP,
        pl.RIGHT_HIP,
        pl.LEFT_HEEL,
        pl.RIGHT_HEEL,
    ]
    visibilities = [lm[idx].visibility for idx in required_ids]
    avg_conf = float(np.mean(visibilities))

    if min(lm[pl.LEFT_SHOULDER].visibility, lm[pl.RIGHT_SHOULDER].visibility) < min_visibility:
        raise PoseDetectionError(
            "Плечи плохо видны на фото. Встаньте прямо лицом к камере."
        )
    if min(lm[pl.LEFT_HEEL].visibility, lm[pl.RIGHT_HEEL].visibility) < 0.35:
        raise PoseDetectionError(
            "Не видны стопы/пятки — загрузите фото строго в полный рост."
        )

    l_eye = _landmark_xy(lm[pl.LEFT_EYE], img_w, img_h)
    r_eye = _landmark_xy(lm[pl.RIGHT_EYE], img_w, img_h)
    l_shoulder = _landmark_xy(lm[pl.LEFT_SHOULDER], img_w, img_h)
    r_shoulder = _landmark_xy(lm[pl.RIGHT_SHOULDER], img_w, img_h)
    l_hip = _landmark_xy(lm[pl.LEFT_HIP], img_w, img_h)
    r_hip = _landmark_xy(lm[pl.RIGHT_HIP], img_w, img_h)
    l_heel = _landmark_xy(lm[pl.LEFT_HEEL], img_w, img_h)
    r_heel = _landmark_xy(lm[pl.RIGHT_HEEL], img_w, img_h)

    # Anthropometric rule: eye level is ~93.5% of total stature from the floor.
    eye_y = float(min(l_eye[1], r_eye[1]))
    heel_y = float(max(l_heel[1], r_heel[1]))
    eye_to_heel_px = heel_y - eye_y
    if eye_to_heel_px <= 50:
        raise PoseDetectionError("Человек слишком мал в кадре. Подойдите ближе к камере.")

    estimated_body_px = eye_to_heel_px / 0.935
    cm_per_px = height_cm / estimated_body_px

    shoulder_px = float(np.linalg.norm(l_shoulder - r_shoulder))
    hip_px = float(np.linalg.norm(l_hip - r_hip))
    shoulder_mid = (l_shoulder + r_shoulder) / 2.0
    hip_mid = (l_hip + r_hip) / 2.0
    torso_px = float(np.linalg.norm(shoulder_mid - hip_mid))

    # MediaPipe SHOULDER landmarks sit at joint centers; multiply by 1.15 for outer acromial width.
    shoulder_width_cm = round(shoulder_px * cm_per_px * 1.15, 1)
    hip_width_cm = round(hip_px * cm_per_px * 1.15, 1)
    # Add ~8 cm total: ~4 cm up to C7 collar + ~4 cm down from hip joint to garment hem.
    torso_length_cm = round(torso_px * cm_per_px + 8.0, 1)
    # 2D->3D elliptical torso approximation from acromial shoulder width.
    chest_circumference_cm = round(shoulder_width_cm * 2.12, 1)

    warnings: list[str] = []
    if shoulder_px < torso_px * 0.45:
        warnings.append("Похоже, вы стоите вполоборота — точность ширины плеч может быть ниже.")
    if avg_conf < 0.7:
        warnings.append("Низкая уверенность детектора позы — попробуйте фото на контрастном фоне.")

    annotated = _draw_overlay(
        image_bgr=image_bgr,
        results=results,
        l_shoulder=l_shoulder,
        r_shoulder=r_shoulder,
        shoulder_mid=shoulder_mid,
        hip_mid=hip_mid,
        shoulder_width_cm=shoulder_width_cm,
        torso_length_cm=torso_length_cm,
    )

    measurements = BodyMeasurements(
        height_cm=round(height_cm, 1),
        shoulder_width_cm=shoulder_width_cm,
        chest_circumference_cm=chest_circumference_cm,
        torso_length_cm=torso_length_cm,
        hip_width_cm=hip_width_cm,
        confidence=round(avg_conf, 2),
        warnings=tuple(warnings),
    )
    return measurements, annotated


def _draw_overlay(
    image_bgr: np.ndarray,
    results,
    l_shoulder: np.ndarray,
    r_shoulder: np.ndarray,
    shoulder_mid: np.ndarray,
    hip_mid: np.ndarray,
    shoulder_width_cm: float,
    torso_length_cm: float,
) -> np.ndarray:
    """Draw pose skeleton and key measurement lines onto a copy of the image."""
    annotated = image_bgr.copy()
    mp.solutions.drawing_utils.draw_landmarks(
        annotated,
        results.pose_landmarks,
        mp.solutions.pose.POSE_CONNECTIONS,
        landmark_drawing_spec=mp.solutions.drawing_styles.get_default_pose_landmarks_style(),
    )

    p1 = tuple(np.round(l_shoulder).astype(int))
    p2 = tuple(np.round(r_shoulder).astype(int))
    cv2.line(annotated, p1, p2, (0, 255, 180), 3)

    s_mid = tuple(np.round(shoulder_mid).astype(int))
    h_mid = tuple(np.round(hip_mid).astype(int))
    cv2.line(annotated, s_mid, h_mid, (255, 200, 0), 3)

    cv2.putText(
        annotated,
        f"Shoulders: {shoulder_width_cm} cm",
        (min(p1[0], p2[0]), max(30, min(p1[1], p2[1]) - 12)),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7,
        (0, 255, 180),
        2,
        cv2.LINE_AA,
    )
    cv2.putText(
        annotated,
        f"Torso: {torso_length_cm} cm",
        (s_mid[0] + 10, (s_mid[1] + h_mid[1]) // 2),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7,
        (255, 200, 0),
        2,
        cv2.LINE_AA,
    )
    return annotated


def decode_uploaded_image(file_bytes: bytes) -> Optional[np.ndarray]:
    """Decode raw uploaded image bytes into an OpenCV BGR array."""
    arr = np.frombuffer(file_bytes, dtype=np.uint8)
    return cv2.imdecode(arr, cv2.IMREAD_COLOR)
