import cv2
import numpy as np

# ==========================================
# 1. KONFIGURASI PARAMETER (WAJIB DISESUAIKAN)
# ==========================================
# Jumlah titik sudut DALAM (inner corners) pada papan chessboard (kolom, baris).
# Contoh: Papan catur 10x7 kotak memiliki 9x6 titik sudut dalam.
CHESSBOARD_SIZE = (9, 6)

# Ukuran fisik satu sisi kotak hitam/putih dalam SENTIMETER (misal: 2.5 cm)
SQUARE_SIZE_CM = 2.5

# Pengaturan Input Video Kalibrasi
IS_SIDE_BY_SIDE = True  # Ubah ke False jika kamera merekam 2 file video terpisah
VIDEO_SBS_PATH = "calib_sbs.mp4"  # Dipakai jika IS_SIDE_BY_SIDE = True
VIDEO_LEFT_PATH = "calib_left.mp4"  # Dipakai jika IS_SIDE_BY_SIDE = False
VIDEO_RIGHT_PATH = "calib_right.mp4"  # Dipakai jika IS_SIDE_BY_SIDE = False

FRAME_SKIP = 15  # Ambil 1 frame setiap 15 frame agar tidak terlalu banyak frame identik
MAX_PAIRS = 35  # Maksimal pasangan frame valid yang digunakan untuk kalibrasi
OUTPUT_FILE = "stereo_params.npz"

# ==========================================
# 2. PERSIAPAN TITIK OBJEK 3D (WORLD COORDINATES)
# ==========================================
objp = np.zeros((CHESSBOARD_SIZE[0] * CHESSBOARD_SIZE[1], 3), np.float32)
objp[:, :2] = (
    np.mgrid[0 : CHESSBOARD_SIZE[0], 0 : CHESSBOARD_SIZE[1]].T.reshape(-1, 2)
    * SQUARE_SIZE_CM
)

objpoints = []  # Titik 3D di dunia nyata
imgpoints_l = []  # Titik 2D di citra kamera kiri
imgpoints_r = []  # Titik 2D di citra kamera kanan

criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 0.001)

# ==========================================
# 3. EKSTRAKSI FRAME & DETEKSI CHESSBOARD
# ==========================================
if IS_SIDE_BY_SIDE:
  cap_sbs = cv2.VideoCapture(VIDEO_SBS_PATH)
else:
  cap_l = cv2.VideoCapture(VIDEO_LEFT_PATH)
  cap_r = cv2.VideoCapture(VIDEO_RIGHT_PATH)

frame_idx = 0
valid_pairs = 0
img_shape = None

print("Memulai pembacaan video kalibrasi...")

while valid_pairs < MAX_PAIRS:
  if IS_SIDE_BY_SIDE:
    ret, frame = cap_sbs.read()
    if not ret:
      break
    h, w, _ = frame.shape
    mid = w // 2
    frame_l = frame[:, :mid]
    frame_r = frame[:, mid:]
  else:
    ret_l, frame_l = cap_l.read()
    ret_r, frame_r = cap_r.read()
    if not ret_l or not ret_r:
      break

  frame_idx += 1
  if frame_idx % FRAME_SKIP != 0:
    continue

  gray_l = cv2.cvtColor(frame_l, cv2.COLOR_BGR2GRAY)
  gray_r = cv2.cvtColor(frame_r, cv2.COLOR_BGR2GRAY)
  img_shape = gray_l.shape[::-1]  # (width, height)

  # Deteksi sudut chessboard pada kedua kamera secara bersamaan
  ret_corners_l, corners_l = cv2.findChessboardCorners(
      gray_l, CHESSBOARD_SIZE, None
  )
  ret_corners_r, corners_r = cv2.findChessboardCorners(
      gray_r, CHESSBOARD_SIZE, None
  )

  # Hanya simpan jika chessboard terdeteksi sempurna di KEDUA kamera
  if ret_corners_l and ret_corners_r:
    corners_l_sub = cv2.cornerSubPix(
        gray_l, corners_l, (11, 11), (-1, -1), criteria
    )
    corners_r_sub = cv2.cornerSubPix(
        gray_r, corners_r, (11, 11), (-1, -1), criteria
    )

    objpoints.append(objp)
    imgpoints_l.append(corners_l_sub)
    imgpoints_r.append(corners_r_sub)
    valid_pairs += 1
    print(f"Pasangan valid ditemukan: {valid_pairs}/{MAX_PAIRS}")

    # Tampilkan visualisasi deteksi (opsional, tekan 'q' untuk berhenti lebih awal)
    vis_l = cv2.drawChessboardCorners(
        frame_l.copy(), CHESSBOARD_SIZE, corners_l_sub, ret_corners_l
    )
    vis_r = cv2.drawChessboardCorners(
        frame_r.copy(), CHESSBOARD_SIZE, corners_r_sub, ret_corners_r
    )
    preview = cv2.resize(np.hstack((vis_l, vis_r)), (1280, 480))
    cv2.imshow("Deteksi Chessboard (Kiri | Kanan)", preview)
    if cv2.waitKey(100) & 0xFF == ord("q"):
      break

if IS_SIDE_BY_SIDE:
  cap_sbs.release()
else:
  cap_l.release()
  cap_r.release()
cv2.destroyAllWindows()

if valid_pairs < 10:
  raise RuntimeError(
      f"Pasangan frame valid terlalu sedikit ({valid_pairs}). Periksa"
      " CHESSBOARD_SIZE atau pencahayaan video."
  )

# ==========================================
# 4. KALIBRASI MASING-MASING KAMERA (MONO)
# ==========================================
print("\nMenghitung parameter intrinsik kamera kiri...")
ret_l, K1, D1, rvecs_l, tvecs_l = cv2.calibrateCamera(
    objpoints, imgpoints_l, img_shape, None, None
)

print("Menghitung parameter intrinsik kamera kanan...")
ret_r, K2, D2, rvecs_r, tvecs_r = cv2.calibrateCamera(
    objpoints, imgpoints_r, img_shape, None, None
)

print(f"Reprojection Error Kamera Kiri : {ret_l:.4f} piksel")
print(f"Reprojection Error Kamera Kanan: {ret_r:.4f} piksel")

# ==========================================
# 5. KALIBRASI STEREO & RECTIFICATION
# ==========================================
print("\nMenghitung parameter ekstrinsik stereo (R, T)...")
stereo_criteria = (
    cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER,
    100,
    1e-5,
)
ret_stereo, K1, D1, K2, D2, R, T, E, F = cv2.stereoCalibrate(
    objpoints,
    imgpoints_l,
    imgpoints_r,
    K1,
    D1,
    K2,
    D2,
    img_shape,
    criteria=stereo_criteria,
    flags=cv2.CALIB_FIX_INTRINSIC,
)

print(f"Stereo Reprojection Error: {ret_stereo:.4f} piksel")
baseline_cm = abs(T[0][0])
print(f"Estimasi Baseline (B)    : {baseline_cm:.2f} cm")

# Hitung matriks Rectification dan Proyeksi (R1, R2, P1, P2, Q)
R1, R2, P1, P2, Q, roi1, roi2 = cv2.stereoRectify(
    K1, D1, K2, D2, img_shape, R, T, alpha=0
)

# Buat peta undistort & rectify untuk dipakai langsung pada tahap berikutnya
map1_x, map1_y = cv2.initUndistortRectifyMap(
    K1, D1, R1, P1, img_shape, cv2.CV_32FC1
)
map2_x, map2_y = cv2.initUndistortRectifyMap(
    K2, D2, R2, P2, img_shape, cv2.CV_32FC1
)

# ==========================================
# 6. SIMPAN HASIL KALIBRASI
# ==========================================
np.savez(
    OUTPUT_FILE,
    K1=K1,
    D1=D1,
    K2=K2,
    D2=D2,
    R=R,
    T=T,
    E=E,
    F=F,
    R1=R1,
    R2=R2,
    P1=P1,
    P2=P2,
    Q=Q,
    map1_x=map1_x,
    map1_y=map1_y,
    map2_x=map2_x,
    map2_y=map2_y,
    img_shape=np.array(img_shape),
)
print(f"\nSelesai! Semua parameter kalibrasi disimpan ke '{OUTPUT_FILE}'.")