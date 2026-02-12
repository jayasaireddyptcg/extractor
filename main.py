import cv2
import numpy as np

def preprocess(path):
    image = cv2.imread(path)
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

    # Use simple threshold instead of adaptive
    _, thresh = cv2.threshold(gray, 150, 255, cv2.THRESH_BINARY_INV)

    return image, thresh


def detect_ink(binary_image):
    contours, _ = cv2.findContours(
        binary_image,
        cv2.RETR_EXTERNAL,
        cv2.CHAIN_APPROX_SIMPLE
    )

    ink_regions = []

    for contour in contours:
        area = cv2.contourArea(contour)

        # Remove tiny noise
        if area < 100:
            continue

        x, y, w, h = cv2.boundingRect(contour)

        # Remove long printed lines
        if w > 400 and h < 50:
            continue

        # Remove large blocks (big background)
        if area > 15000:
            continue

        ink_regions.append((x, y, w, h))

    return ink_regions


def main():
    image_path = "image.png"

    original, processed = preprocess(image_path)

    ink_regions = detect_ink(processed)

    print("Ink regions detected:", len(ink_regions))

    for (x, y, w, h) in ink_regions:
        cv2.rectangle(original, (x,y), (x+w,y+h), (0,0,255), 2)

    cv2.imwrite("output_detected.png", original)
    print("Saved output_detected.png")

    cv2.namedWindow("Ink Detection", cv2.WINDOW_NORMAL)
    cv2.imshow("Ink Detection", original)
    cv2.waitKey(0)
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
