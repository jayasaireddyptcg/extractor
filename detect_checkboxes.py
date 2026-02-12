import cv2

def detect_checkboxes(binary_image):
    contours, _ = cv2.findContours(
        binary_image,
        cv2.RETR_TREE,
        cv2.CHAIN_APPROX_SIMPLE
    )

    boxes = []

    for contour in contours:
        area = cv2.contourArea(contour)

        # Filter area range (tune if needed)
        if 150 < area < 1200:

            perimeter = cv2.arcLength(contour, True)
            approx = cv2.approxPolyDP(contour, 0.02 * perimeter, True)

            # Must have 4 corners
            if len(approx) == 4:
                x, y, w, h = cv2.boundingRect(approx)

                aspect_ratio = w / float(h)

                # Near square
                if 0.8 <= aspect_ratio <= 1.2:

                    # Reasonable checkbox size
                    if 12 < w < 40:
                        boxes.append((x, y, w, h))

    return boxes
