import cv2 as cv
import easyocr

video_path = "videobiensoxe.mp4"  # đổi tên nếu khác

# ====== OCR (chỉ tạo 1 lần) ======
reader = easyocr.Reader(['en'], gpu=False)

# ====== Hàm crop ======
def crop_plate(img, x, y, w, h, pad=10):
    x1 = max(x - pad, 0)
    y1 = max(y - pad, 0)
    x2 = min(x + w + pad, img.shape[1])
    y2 = min(y + h + pad, img.shape[0])
    return img[y1:y2, x1:x2]

# ====== Tiền xử lý ======
def preprocess_plate(plate_img):
    gray = cv.cvtColor(plate_img, cv.COLOR_BGR2GRAY)
    _, binary = cv.threshold(gray, 0, 255, cv.THRESH_BINARY + cv.THRESH_OTSU)
    return binary

# ====== Mở video ======
cap = cv.VideoCapture(video_path)

if not cap.isOpened():
    print("❌ Không mở được video")
    exit()

while True:
    ret, frame = cap.read()
    if not ret:
        break

    img = frame.copy()

    # ====== Xử lý ảnh ======
    gray = cv.cvtColor(img, cv.COLOR_BGR2GRAY)
    _, binary = cv.threshold(gray, 90, 255, cv.THRESH_BINARY)
    blur = cv.GaussianBlur(binary, (5, 5), 0)
    edges = cv.Canny(blur, 20, 200)

    kernel = cv.getStructuringElement(cv.MORPH_RECT, (3, 3))
    closed = cv.morphologyEx(edges, cv.MORPH_CLOSE, kernel)

    contours, _ = cv.findContours(closed, cv.RETR_EXTERNAL, cv.CHAIN_APPROX_SIMPLE)

    img_size = img.shape[0] * img.shape[1]

    for cnt in contours:
        x, y, w, h = cv.boundingRect(cnt)
        aspect_ratio = w / h
        area_ratio = (w * h) / img_size

        if (2.0 < aspect_ratio < 6.0) and (0.005 < area_ratio < 0.15):
            
            # Vẽ khung
            cv.rectangle(img, (x, y), (x + w, y + h), (0, 255, 0), 2)

            plate = crop_plate(img, x, y, w, h)
            plate_ready = preprocess_plate(plate)

            # OCR
            results = reader.readtext(
                plate_ready,
                allowlist='ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789'
            )

            for (bbox, text, conf) in results:
                if conf > 0.5:
                    print(f"Detected: {text} ({conf:.2f})")

                    # Vẽ text
                    cv.putText(img, text, (x, y - 10),
                               cv.FONT_HERSHEY_SIMPLEX,
                               0.9, (0, 255, 0), 2)

    # ====== Hiển thị ======
    cv.imshow("License Plate Detection", img)

    # Nhấn Q để thoát
    if cv.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv.destroyAllWindows()