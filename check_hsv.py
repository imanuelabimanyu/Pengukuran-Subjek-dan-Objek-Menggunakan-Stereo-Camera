import cv2
import numpy as np

params = np.load("stereo_params.npz")
cap = cv2.VideoCapture("test_sbs.mp4")

# Lompat ke frame ke-120 (saat Anda sudah berdiri memegang objek)
cap.set(cv2.CAP_PROP_POS_FRAMES, 120)
ret, frame = cap.read()
cap.release()

mid = frame.shape[1] // 2
rect_l = cv2.remap(
    frame[:, :mid], params["map1_x"], params["map1_y"], cv2.INTER_LINEAR
)
hsv = cv2.cvtColor(rect_l, cv2.COLOR_BGR2HSV)


def nothing(x):
  pass


cv2.namedWindow("Tuner HSV")
cv2.createTrackbar("H Min", "Tuner HSV", 0, 179, nothing)
cv2.createTrackbar("H Max", "Tuner HSV", 179, 179, nothing)
cv2.createTrackbar("S Min", "Tuner HSV", 50, 255, nothing)
cv2.createTrackbar("S Max", "Tuner HSV", 255, 255, nothing)
cv2.createTrackbar("V Min", "Tuner HSV", 50, 255, nothing)
cv2.createTrackbar("V Max", "Tuner HSV", 255, 255, nothing)

print(
    "Geser slider hingga HANYA objek yang dipegang berwarna putih. Tekan 'q'"
    " untuk keluar & cetak nilai."
)

while True:
  h_min = cv2.getTrackbarPos("H Min", "Tuner HSV")
  h_max = cv2.getTrackbarPos("H Max", "Tuner HSV")
  s_min = cv2.getTrackbarPos("S Min", "Tuner HSV")
  s_max = cv2.getTrackbarPos("S Max", "Tuner HSV")
  v_min = cv2.getTrackbarPos("V Min", "Tuner HSV")
  v_max = cv2.getTrackbarPos("V Max", "Tuner HSV")

  lower = np.array([h_min, s_min, v_min])
  upper = np.array([h_max, s_max, v_max])
  mask = cv2.inRange(hsv, lower, upper)

  preview = np.hstack((rect_l, cv2.cvtColor(mask, cv2.COLOR_GRAY2BGR)))
  cv2.imshow("Tuner HSV", preview)
  if cv2.waitKey(30) & 0xFF == ord("q"):
    print(f"\nSalin nilai ini ke measure_video.py:")
    print(f"LOWER_HSV = np.array([{h_min}, {s_min}, {v_min}])")
    print(f"UPPER_HSV = np.array([{h_max}, {s_max}, {v_max}])")
    break

cv2.destroyAllWindows()