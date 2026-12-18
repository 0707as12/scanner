import cv2
import os
import sys
import time
from datetime import datetime

sys.path.append(".")
from phonecam import PhoneCam

cap = PhoneCam()

x, y, w, h = 20, 150, 280, 70
THRESH_VAL = 30          # 밝기 차이 기준 (25~35 사이 추천)
MIN_RATIO = 0.008        # 구역 면적의 0.8%
CONFIRM_FRAMES = 1       # 1이면 즉시 반응
SAVE_DIR = "recordings"

prev = None
total = 0
motion_streak = 0

dragging = False
start_pt = None
temp_box = None

# 수동 녹화 상태 변수
writer = None
record_path = None
manual_rec = False


def on_mouse(event, mx, my, flags, param):
    global dragging, start_pt, temp_box, x, y, w, h, prev, motion_streak

    if event == cv2.EVENT_LBUTTONDOWN:
        dragging = True
        start_pt = (mx, my)
        temp_box = (mx, my, 0, 0)

    elif event == cv2.EVENT_MOUSEMOVE and dragging:
        x0, y0 = start_pt
        x1, y1 = mx, my
        temp_box = (min(x0, x1), min(y0, y1), abs(x1 - x0), abs(y1 - y0))

    elif event == cv2.EVENT_LBUTTONUP and dragging:
        dragging = False
        x0, y0 = start_pt
        x1, y1 = mx, my
        nx, ny = min(x0, x1), min(y0, y1)
        nw, nh = abs(x1 - x0), abs(y1 - y0)

        if nw >= 10 and nh >= 10:
            x, y, w, h = nx, ny, nw, nh
            prev = None
            motion_streak = 0
        temp_box = None


def create_writer(fw, fh, fps=20.0):
    os.makedirs(SAVE_DIR, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")

    candidates = [
        (os.path.join(SAVE_DIR, f"record_{stamp}.mp4"), "mp4v"),
        (os.path.join(SAVE_DIR, f"record_{stamp}.avi"), "XVID"),
    ]
    for path, codec in candidates:
        fourcc = cv2.VideoWriter_fourcc(*codec)
        vw = cv2.VideoWriter(path, fourcc, fps, (fw, fh))
        if vw.isOpened():
            return vw, path
        vw.release()
    return None, None


def draw_top_right_clock(img, pad=10):
    fh, fw = img.shape[:2]
    now_str = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    font = cv2.FONT_HERSHEY_SIMPLEX
    scale = 0.65
    thickness = 2

    (tw, th), baseline = cv2.getTextSize(now_str, font, scale, thickness)
    box_x1 = max(0, fw - tw - pad * 2)
    box_y1 = pad
    box_x2 = fw - pad
    box_y2 = min(fh, pad + th + baseline + 8)

    overlay = img.copy()
    cv2.rectangle(overlay, (box_x1, box_y1), (box_x2, box_y2), (0, 0, 0), -1)
    cv2.addWeighted(overlay, 0.55, img, 0.45, 0, img)

    text_x = box_x1 + pad
    text_y = box_y1 + th + 2
    cv2.putText(img, now_str, (text_x, text_y), font, scale, (255, 255, 255), thickness, cv2.LINE_AA)


def draw_rec_badge(img, recording, pad=10):
    if recording:
        blink = int(time.time() * 2) % 2 == 0
        cv2.rectangle(img, (pad, pad), (pad + 175, pad + 34), (0, 0, 0), -1)
        if blink:
            cv2.circle(img, (pad + 16, pad + 17), 6, (0, 0, 255), -1)
        cv2.putText(
            img,
            "REC [R:STOP]",
            (pad + 30, pad + 23),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.58,
            (255, 255, 255),
            2,
            cv2.LINE_AA,
        )
    else:
        cv2.rectangle(img, (pad, pad), (pad + 175, pad + 34), (0, 0, 0), -1)
        cv2.putText(
            img,
            "STANDBY [R:REC]",
            (pad + 12, pad + 23),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (200, 200, 200),
            1,
            cv2.LINE_AA,
        )


cv2.namedWindow("zone")
cv2.setMouseCallback("zone", on_mouse)

kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))

try:
    while True:
        ok, frame = cap.read()
        if not ok:
            break

        fh, fw = frame.shape[:2]
        zx = max(0, min(x, fw - 1))
        zy = max(0, min(y, fh - 1))
        zw = max(1, min(w, fw - zx))
        zh = max(1, min(h, fh - zy))

        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        gray = cv2.GaussianBlur(gray, (7, 7), 0)
        zone = gray[zy:zy + zh, zx:zx + zw]

        count = 0
        limit = max(150, int(zw * zh * MIN_RATIO))
        moving = False

        if not dragging and prev is not None and prev.shape == zone.shape:
            diff = cv2.absdiff(zone, prev)
            _, mask = cv2.threshold(diff, THRESH_VAL, 255, cv2.THRESH_BINARY)
            mask = cv2.dilate(mask, kernel, iterations=1)

            count = int((mask > 0).sum())
            if count > limit:
                motion_streak += 1
            else:
                motion_streak = 0

            moving = motion_streak >= CONFIRM_FRAMES
        else:
            motion_streak = 0

        prev = zone

        if moving:
            total += 1
            cv2.rectangle(frame, (zx, zy), (zx + zw, zy + zh), (0, 0, 255), 3)
            cv2.putText(
                frame,
                f"MOTION {count}/{limit}",
                (zx, max(20, zy - 10)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (0, 0, 255),
                2,
            )
        else:
            cv2.rectangle(frame, (zx, zy), (zx + zw, zy + zh), (0, 200, 0), 2)
            cv2.putText(
                frame,
                f"{count}/{limit}",
                (zx, max(20, zy - 10)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55,
                (0, 200, 0),
                1,
            )

        if dragging and temp_box is not None:
            tx, ty, tw, th = temp_box
            cv2.rectangle(frame, (tx, ty), (tx + tw, ty + th), (0, 255, 255), 2)

        if manual_rec and writer is None:
            writer, record_path = create_writer(fw, fh, fps=20.0)
            if writer is not None:
                print(f"[녹화 시작] {record_path}")

        draw_rec_badge(frame, manual_rec)
        draw_top_right_clock(frame)

        if manual_rec and writer is not None:
            writer.write(frame)
        elif not manual_rec and writer is not None:
            writer.release()
            print(f"[녹화 저장] {record_path}")
            writer = None
            record_path = None

        cv2.imshow("zone", frame)
        key = cv2.waitKey(30) & 0xFF
        if key == ord("q"):
            break
        elif key == ord("r"):
            manual_rec = not manual_rec
finally:
    if writer is not None:
        writer.release()
        print(f"[녹화 저장] {record_path}")
    print("움직임이 잡힌 장면 수:", total)
    cap.release()
    cv2.destroyAllWindows()