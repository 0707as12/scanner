#https://github.com/UB-Mannheim/tesseract/wiki 다운
#pip install paddlepaddle paddleocr
#pip install easyocr
#pip install pytesseract 설치

#오류시 재설치pip uninstall -y opencv-python opencv-python-headless opencv-contrib-python opencv-contrib-python-headless
            #pip install opencv-python

import os
import sys
import cv2
import numpy as np

try:
    import pytesseract
    HAS_PYTESSERACT = True
except ImportError:
    HAS_PYTESSERACT = False

sys.path.append(".")
sys.path.append("..")

try:
    from phonecam import PhoneCam
    USE_PHONECAM = True
except ImportError:
    USE_PHONECAM = False


PHONE_STREAM_URL = None

# Windows 사용 시 tesseract.exe 경로 지정 (macOS/Linux는 기본 PATH 사용 시 None 가능)
TESSERACT_CMD = r"C:\Program Files\Tesseract-OCR\tesseract.exe"
OCR_LANG = "kor+eng"  # 한국어 + 영어 인식

if HAS_PYTESSERACT and TESSERACT_CMD:
    pytesseract.pytesseract.tesseract_cmd = TESSERACT_CMD

W, H = 600, 848
pts = []
frozen_frame = None
flat = None
last_ocr_text = ""


def preprocess_for_ocr(img):
    """글자 인식률 향상을 위한 전처리(그레이스케일 + 적응형 이진화)"""
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    # 미세 노이즈 제거
    denoised = cv2.bilateralFilter(gray, 7, 50, 50)
    # 조명 불균형을 보정하는 적응형 이진화
    thresh = cv2.adaptiveThreshold(
        denoised,
        255,
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY,
        31,
        15,
    )
    return thresh


def extract_text_from_scan(scan_img):
    """스캔된 이미지에서 텍스트 추출"""
    if not HAS_PYTESSERACT:
        return "[안내] pytesseract가 설치되지 않았습니다. `pip install pytesseract`로 설치하세요."
    if scan_img is None or scan_img.size == 0:
        return ""

    processed = preprocess_for_ocr(scan_img)
    config = "--psm 6"  # 단일 텍스트 블록 가정
    try:
        text = pytesseract.image_to_string(processed, lang=OCR_LANG, config=config)
        return text.strip()
    except pytesseract.TesseractNotFoundError:
        return "[오류] Tesseract 엔진을 찾을 수 없습니다. 시스템 설치 및 TESSERACT_CMD 경로를 확인하세요."
    except Exception as e:
        return f"[OCR 오류] {e}"


def on_mouse(event, x, y, flags, param):
    # 고정된 화면(frozen_frame) 위에서만 4점을 찍도록 제한
    if event == cv2.EVENT_LBUTTONDOWN and frozen_frame is not None and len(pts) < 4:
        pts.append([x, y])


def open_phone_source():
    if PHONE_STREAM_URL:
        cap = cv2.VideoCapture(PHONE_STREAM_URL)
        return ("stream", cap)
    if USE_PHONECAM:
        return ("phonecam", PhoneCam())
    raise RuntimeError(
        "phonecam 모듈을 찾지 못했습니다. phonecam.py를 같은/상위 폴더에 두거나 "
        "PHONE_STREAM_URL에 폰 카메라 스트림 주소를 입력하세요."
    )


def read_frame(mode, source):
    if mode == "phonecam":
        if hasattr(source, "read"):
            return source.read()
        if hasattr(source, "get_frame"):
            frame = source.get_frame()
            return (frame is not None), frame
    return source.read()


def release_source(mode, source):
    if mode == "phonecam":
        if hasattr(source, "release"):
            source.release()
        elif hasattr(source, "close"):
            source.close()
    else:
        source.release()


mode, source = open_phone_source()
cv2.namedWindow("scanner")
cv2.setMouseCallback("scanner", on_mouse)
os.makedirs("out", exist_ok=True)

print("[조작법] c: 현재 폰 화면 캡처(고정) | 좌클릭 4번: 모서리 지정(좌상→우상→우하→좌하)")
print("         r: 점 다시 찍기 / 라이브 화면 복귀 | o: 글자 인식(OCR) 실행")
print("         s: 스캔 이미지 + 텍스트 저장 | q: 종료")

while True:
    if frozen_frame is None:
        ok, live_frame = read_frame(mode, source)
        if not ok or live_frame is None:
            continue
        base_img = live_frame.copy()
    else:
        base_img = frozen_frame.copy()

    view = base_img.copy()

    for i, p in enumerate(pts):
        cv2.circle(view, p, 8, (0, 255, 255), -1)
        cv2.putText(
            view,
            str(i),
            (p[0] + 10, p[1] - 10),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (0, 255, 255),
            2,
        )

    if len(pts) == 4:
        cv2.polylines(view, [np.int32(pts)], True, (0, 255, 255), 2)
        dst = np.float32([[0, 0], [W, 0], [W, H], [0, H]])
        M = cv2.getPerspectiveTransform(np.float32(pts), dst)
        flat = cv2.warpPerspective(base_img, M, (W, H))
        cv2.imshow("scan", flat)

    status = (
        "LIVE (Press 'c' to capture)"
        if frozen_frame is None
        else f"CAPTURED (Points: {len(pts)}/4)"
    )
    cv2.putText(view, status, (15, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
    cv2.imshow("scanner", view)

    key = cv2.waitKey(20) & 0xFF
    if key == ord("q"):
        break
    elif key == ord("c"):
        frozen_frame = base_img.copy()
        pts.clear()
        flat = None
        last_ocr_text = ""
        print("화면 캡처 완료: 문서의 4개 모서리를 순서대로 클릭하세요.")
    elif key == ord("r"):
        if len(pts) > 0:
            pts.clear()
            flat = None
            last_ocr_text = ""
        else:
            frozen_frame = None
            pts.clear()
            flat = None
            last_ocr_text = ""
    elif key == ord("o") and len(pts) == 4 and flat is not None:
        print("\n[OCR] 글자 인식 중...")
        last_ocr_text = extract_text_from_scan(flat)
        print("=== 인식된 글자 ===")
        print(last_ocr_text if last_ocr_text else "(인식된 글자가 없습니다)")
        print("==================\n")
    elif key == ord("s") and len(pts) == 4 and flat is not None:
        out_img_path = "out/d5_scan.png"
        out_txt_path = "out/d5_scan.txt"
        cv2.imwrite(out_img_path, flat)

        ocr_text = last_ocr_text if last_ocr_text else extract_text_from_scan(flat)
        with open(out_txt_path, "w", encoding="utf-8") as f:
            f.write(ocr_text)

        print(f"저장 완료: {out_img_path}, {out_txt_path}")
        print("=== 저장된 글자 ===")
        print(ocr_text if ocr_text else "(인식된 글자가 없습니다)")
        print("==================\n")

release_source(mode, source)
cv2.destroyAllWindows()