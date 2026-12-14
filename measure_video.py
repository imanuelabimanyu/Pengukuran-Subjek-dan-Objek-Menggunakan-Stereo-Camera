import cv2
import numpy as np

# ==========================================
# 1. KONFIGURASI PARAMETER
# ==========================================
PARAMS_FILE = "stereo_params.npz"
VIDEO_TEST_PATH = "test_sbs.mp4"
BG_TRAIN_FRAMES = 45

# Rentang HSV khusus untuk OBJEK PUTIH CERAH (Saturasi rendah, Value/terang tinggi)
LOWER_HSV = np.array([0, 0, 205])
UPPER_HSV = np.array([179, 45, 255])

# ==========================================
# 2. MUAT HASIL KALIBRASI & INISIALISASI STEREO
# ==========================================
params = np.load(PARAMS_FILE)
map1_x, map1_y = params["map1_x"], params["map1_y"]
map2_x, map2_y = params["map2_x"], params["map2_y"]
P1, P2 = params["P1"], params["P2"]

focal_length = P1[0, 0]
baseline_cm = abs(P2[0, 3] / P2[0, 0])

# numDisparities dinaikkan ke 16*8 (128) agar objek yang diulurkan dekat ke kamera tetap terukur
stereo = cv2.StereoSGBM_create(
    minDisparity=0,
    numDisparities=16 * 8,
    blockSize=5,
    P1=8 * 3 * 5**2,
    P2=32 * 3 * 5**2,
    disp12MaxDiff=1,
    uniquenessRatio=5,
    speckleWindowSize=50,
    speckleRange=32,
)

cap = cv2.VideoCapture(VIDEO_TEST_PATH)
if not cap.isOpened():
  raise RuntimeError(f"Gagal membuka video pengujian: {VIDEO_TEST_PATH}")

bg_subtractor = cv2.createBackgroundSubtractorMOG2(
    history=100, varThreshold=45, detectShadows=False
)

kernel_open = np.ones((5, 5), np.uint8)
kernel_close_vert = np.ones((21, 7), np.uint8)
kernel_close_obj = np.ones((9, 9), np.uint8)

frame_count = 0

# ==========================================
# 3. PROSES PENGUKURAN PER FRAME
# ==========================================
while cap.isOpened():
  ret, frame = cap.read()
  if not ret:
    break
  frame_count += 1

  mid = frame.shape[1] // 2
  rect_l = cv2.remap(frame[:, :mid], map1_x, map1_y, cv2.INTER_LINEAR)
  rect_r = cv2.remap(frame[:, mid:], map2_x, map2_y, cv2.INTER_LINEAR)

  gray_l = cv2.cvtColor(rect_l, cv2.COLOR_BGR2GRAY)
  gray_r = cv2.cvtColor(rect_r, cv2.COLOR_BGR2GRAY)

  if frame_count <= BG_TRAIN_FRAMES:
    bg_subtractor.apply(rect_l, learningRate=-1)
    cv2.putText(
        rect_l,
        f"Mengunci Background ({frame_count}/{BG_TRAIN_FRAMES})...",
        (20, 40),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7,
        (0, 255, 255),
        2,
    )
    cv2.imshow("Hasil Pengukuran", rect_l)
    if cv2.waitKey(20) & 0xFF == ord("q"):
      break
    continue

  fg_mask = bg_subtractor.apply(rect_l, learningRate=0)

  h_img, w_img = fg_mask.shape
  fg_mask[:, : int(w_img * 0.30)] = 0
  fg_mask[:, int(w_img * 0.68) :] = 0
  fg_mask[int(h_img * 0.88) :, :] = 0

  fg_mask = cv2.morphologyEx(fg_mask, cv2.MORPH_OPEN, kernel_open)
  fg_mask = cv2.morphologyEx(fg_mask, cv2.MORPH_CLOSE, kernel_close_vert)

  disparity = stereo.compute(gray_l, gray_r).astype(np.float32) / 16.0

  # --- A. Deteksi & Pengukuran Subjek ---
  row_counts = np.count_nonzero(fg_mask, axis=1)
  col_counts = np.count_nonzero(fg_mask, axis=0)

  valid_rows = np.where(row_counts > 15)[0]
  valid_cols = np.where(col_counts > 15)[0]

  if len(valid_rows) > 20 and len(valid_cols) > 15:
    y1, y2 = int(valid_rows[0]), int(valid_rows[-1])
    x1, x2 = int(valid_cols[0]), int(valid_cols[-1])
    w, h = x2 - x1, y2 - y1

    roi_disp = disparity[y1:y2, x1:x2]
    valid_disp = roi_disp[roi_disp > 0.2]

    if len(valid_disp) > 0:
      d_median = np.median(valid_disp)
      Z_person = (focal_length * baseline_cm) / d_median
      tinggi_cm = (h * Z_person) / focal_length

      cv2.rectangle(rect_l, (x1, y1), (x2, y2), (255, 0, 0), 2)
      cv2.putText(
          rect_l,
          f"Tinggi: {tinggi_cm:.1f} cm (Z={Z_person:.1f} cm)",
          (x1, max(y1 - 10, 25)),
          cv2.FONT_HERSHEY_SIMPLEX,
          0.6,
          (255, 0, 0),
          2,
      )

    # --- B. Deteksi & Pengukuran Objek Putih di Tangan ---
    # Area pencarian diperluas hingga 90% tinggi kotak agar posisi tangan saat diulurkan tetap masuk
    roi_y1 = y1 + int(h * 0.15)
    roi_y2 = y1 + int(h * 0.90)
    roi_x1 = max(0, x1)
    roi_x2 = min(w_img, x2)

    if roi_y2 > roi_y1 and roi_x2 > roi_x1:
      person_roi = rect_l[roi_y1:roi_y2, roi_x1:roi_x2]
      hsv_roi = cv2.cvtColor(person_roi, cv2.COLOR_BGR2HSV)

      obj_mask = cv2.inRange(hsv_roi, LOWER_HSV, UPPER_HSV)
      obj_mask = cv2.morphologyEx(obj_mask, cv2.MORPH_OPEN, kernel_open)
      obj_mask = cv2.morphologyEx(obj_mask, cv2.MORPH_CLOSE, kernel_close_obj)

      contours_obj, _ = cv2.findContours(
          obj_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
      )
      if contours_obj:
        # Filter kontur yang bentuknya padat/persegi (rasio aspek 0.5 - 2.0) agar kaus kaki/pantulan terabaikan
        kandidat_obj = []
        for c in contours_obj:
          area = cv2.contourArea(c)
          if 150 < area < (w * h * 0.35):
            _, _, cw, ch = cv2.boundingRect(c)
            aspect = cw / float(ch) if ch > 0 else 0
            if 0.4 <= aspect <= 2.2:
              kandidat_obj.append(c)

        if kandidat_obj:
          c_obj = max(kandidat_obj, key=cv2.contourArea)
          ox_rel, oy_rel, ow, oh = cv2.boundingRect(c_obj)
          ox = roi_x1 + ox_rel
          oy = roi_y1 + oy_rel

          roi_disp_obj = disparity[oy : oy + oh, ox : ox + ow]
          valid_disp_obj = roi_disp_obj[roi_disp_obj > 0.5]

          if len(valid_disp_obj) > 0:
            # Gunakan persentil 75 agar hanya mengambil jarak permukaan objek terdekat (bukan celah jari/celana)
            d_obj = np.percentile(valid_disp_obj, 75)
            Z_obj = (focal_length * baseline_cm) / d_obj
            lebar_obj_cm = (ow * Z_obj) / focal_length
            tinggi_obj_cm = (oh * Z_obj) / focal_length

            cv2.rectangle(rect_l, (ox, oy), (ox + ow, oy + oh), (0, 255, 0), 2)
            cv2.putText(
                rect_l,
                f"Objek: {lebar_obj_cm:.1f}x{tinggi_obj_cm:.1f} cm"
                f" (Z={Z_obj:.1f} cm)",
                (ox, max(oy - 10, 25)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (0, 255, 0),
                2,
            )

  cv2.imshow("Mask Objek", obj_mask if "obj_mask" in locals() else fg_mask)
  cv2.imshow("Hasil Pengukuran", rect_l)

  if cv2.waitKey(30) & 0xFF == ord("q"):
    break

cap.release()
cv2.destroyAllWindows()