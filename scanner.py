import cv2
import numpy as np
from pyzbar import pyzbar


def find_barcode_roi(frame):
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

    gradX = cv2.Sobel(gray, cv2.CV_32F, 1, 0)
    gradY = cv2.Sobel(gray, cv2.CV_32F, 0, 1)

    gradient = cv2.subtract(gradX, gradY)
    gradient = cv2.convertScaleAbs(gradient)

    blurred = cv2.blur(gradient, (9, 9))
    _, thresh = cv2.threshold(blurred, 225, 255, cv2.THRESH_BINARY)

    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (21, 7))
    closed = cv2.morphologyEx(thresh, cv2.MORPH_CLOSE, kernel)

    closed = cv2.erode(closed, None, iterations=2)
    closed = cv2.dilate(closed, None, iterations=2)

    contours, _ = cv2.findContours(closed, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    if not contours:
        return None

    c = max(contours, key=cv2.contourArea)
    x, y, w, h = cv2.boundingRect(c)

    if w * h < 1500:  # 放宽条件
        return None

    return (x, y, w, h)


def decode_frame(frame):
    # 👉 1️⃣ 优先 ROI（快）
    roi = find_barcode_roi(frame)

    if roi:
        x, y, w, h = roi
        crop = frame[y:y+h, x:x+w]

        gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)

        results = pyzbar.decode(gray)
        if results:
            return results, roi

    # 👉 2️⃣ fallback 全图（稳）
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    results = pyzbar.decode(gray)

    if results:
        return results, None

    return None, None


def run_scanner():
    cap = cv2.VideoCapture(1)

    print("🚀 扫码枪 + 保底模式启动")

    last_data = None
    stable_count = 0

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        results, roi = decode_frame(frame)

        if results:
            for r in results:
                data = r.data.decode("utf-8")

                if data == last_data:
                    stable_count += 1
                else:
                    stable_count = 0

                last_data = data

                if stable_count == 1:
                    print("🔥 扫码成功:", data)

                if roi:
                    x, y, w, h = roi
                else:
                    x, y, w, h = r.rect

                cv2.rectangle(frame, (x,y), (x+w,y+h), (0,255,0), 2)
                cv2.putText(frame, data, (x,y-10),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6,
                            (0,255,0), 2)

        cv2.imshow("Scanner Ultimate", frame)

        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    run_scanner()