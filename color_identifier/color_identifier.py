"""
Color Identifier using OpenCV
-------------------------------
Detects and labels colors in real-time via webcam or from a static image.

Usage:
  Webcam mode:  python color_identifier.py
  Image mode:   python color_identifier.py --image path/to/image.jpg

Controls (webcam mode):
  Q  — Quit
  S  — Save a screenshot
"""

import cv2
import numpy as np
import argparse
import sys

# ──────────────────────────────────────────────
# Color definitions: name → (lower_hsv, upper_hsv)
# OpenCV HSV ranges: H 0-179, S 0-255, V 0-255
# ──────────────────────────────────────────────
COLOR_RANGES = {
    "Red":    [(np.array([0,   120,  70]), np.array([10,  255, 255])),
               (np.array([160, 120,  70]), np.array([179, 255, 255]))],  # red wraps around
    "Orange": [(np.array([10,  150,  70]), np.array([25,  255, 255]))],
    "Yellow": [(np.array([25,  150,  70]), np.array([35,  255, 255]))],
    "Green":  [(np.array([35,   80,  40]), np.array([85,  255, 255]))],
    "Cyan":   [(np.array([85,   80,  40]), np.array([100, 255, 255]))],
    "Blue":   [(np.array([100, 150,  50]), np.array([130, 255, 255]))],
    "Purple": [(np.array([130,  80,  50]), np.array([160, 255, 255]))],
    "White":  [(np.array([0,    0,  200]), np.array([179,  30, 255]))],
    "Black":  [(np.array([0,    0,    0]), np.array([179, 255,  50]))],
}

# Display color for each label (BGR)
LABEL_COLORS = {
    "Red":    (0,   0,   220),
    "Orange": (0,   140, 255),
    "Yellow": (0,   220, 220),
    "Green":  (0,   180,  0),
    "Cyan":   (200, 180,  0),
    "Blue":   (220,  80,  0),
    "Purple": (180,  0,  180),
    "White":  (200, 200, 200),
    "Black":  (80,   80,  80),
}

MIN_CONTOUR_AREA = 1500   # px² — ignore noise / tiny blobs
FONT = cv2.FONT_HERSHEY_SIMPLEX


def build_mask(hsv: np.ndarray, ranges: list) -> np.ndarray:
    """Combine multiple HSV ranges into one binary mask."""
    mask = np.zeros(hsv.shape[:2], dtype=np.uint8)
    for lower, upper in ranges:
        mask |= cv2.inRange(hsv, lower, upper)
    # Clean up noise
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN,  kernel)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
    return mask


def detect_colors(frame: np.ndarray) -> np.ndarray:
    """Detect colors in a BGR frame and return annotated copy."""
    output = frame.copy()
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    # Apply a slight blur to reduce noise before detection
    hsv = cv2.GaussianBlur(hsv, (9, 9), 0)

    for color_name, ranges in COLOR_RANGES.items():
        mask = build_mask(hsv, ranges)
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

        for cnt in contours:
            area = cv2.contourArea(cnt)
            if area < MIN_CONTOUR_AREA:
                continue

            # Bounding box
            x, y, w, h = cv2.boundingRect(cnt)
            bgr = LABEL_COLORS[color_name]

            # Draw filled contour (semi-transparent)
            overlay = output.copy()
            cv2.drawContours(overlay, [cnt], -1, bgr, -1)
            cv2.addWeighted(overlay, 0.25, output, 0.75, 0, output)

            # Draw border
            cv2.drawContours(output, [cnt], -1, bgr, 2)

            # Label background + text
            label = f"{color_name}  {area:.0f}px"
            (tw, th), baseline = cv2.getTextSize(label, FONT, 0.55, 1)
            tx, ty = x, max(y - 6, th + 4)
            cv2.rectangle(output, (tx, ty - th - baseline - 2),
                          (tx + tw + 4, ty + baseline), bgr, -1)
            # Text in black or white depending on brightness
            brightness = 0.299*bgr[2] + 0.587*bgr[1] + 0.114*bgr[0]
            text_color = (0, 0, 0) if brightness > 160 else (255, 255, 255)
            cv2.putText(output, label, (tx + 2, ty), FONT, 0.55, text_color, 1, cv2.LINE_AA)

    # Legend (top-right corner)
    lx = output.shape[1] - 140
    for i, (name, bgr) in enumerate(LABEL_COLORS.items()):
        ly = 20 + i * 22
        cv2.rectangle(output, (lx, ly), (lx + 18, ly + 14), bgr, -1)
        cv2.rectangle(output, (lx, ly), (lx + 18, ly + 14), (50, 50, 50), 1)
        cv2.putText(output, name, (lx + 22, ly + 12), FONT, 0.45, (230, 230, 230), 1, cv2.LINE_AA)

    return output


def run_webcam():
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("ERROR: Could not open webcam. Try --image mode instead.")
        sys.exit(1)

    print("Webcam running — press Q to quit, S to save screenshot.")
    screenshot_count = 0

    while True:
        ret, frame = cap.read()
        if not ret:
            print("Failed to grab frame.")
            break

        annotated = detect_colors(frame)
        cv2.imshow("Color Identifier  (Q=quit  S=save)", annotated)

        key = cv2.waitKey(1) & 0xFF
        if key == ord('q'):
            break
        elif key == ord('s'):
            fname = f"screenshot_{screenshot_count:03d}.png"
            cv2.imwrite(fname, annotated)
            print(f"Saved {fname}")
            screenshot_count += 1

    cap.release()
    cv2.destroyAllWindows()


def run_image(path: str):
    frame = cv2.imread(path)
    if frame is None:
        print(f"ERROR: Could not read image: {path}")
        sys.exit(1)

    # Resize if very large
    h, w = frame.shape[:2]
    if max(h, w) > 1200:
        scale = 1200 / max(h, w)
        frame = cv2.resize(frame, (int(w*scale), int(h*scale)))

    annotated = detect_colors(frame)
    cv2.imshow(f"Color Identifier — {path}  (any key to close)", annotated)
    cv2.waitKey(0)
    cv2.destroyAllWindows()

    out_path = "color_detected_" + path.split("/")[-1]
    cv2.imwrite(out_path, annotated)
    print(f"Result saved to: {out_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="OpenCV Color Identifier")
    parser.add_argument("--image", type=str, default=None,
                        help="Path to an image file (omit to use webcam)")
    args = parser.parse_args()

    if args.image:
        run_image(args.image)
    else:
        run_webcam()