import cv2
import numpy as np

# Lensa kiri dan kanan pada index 0 dan 1
IDX_KIRI = 1
IDX_KANAN = 0 
OUTPUT_NAME = "test_sbs.mp4"  # Ganti menjadi "test_sbs.mp4" untuk video pengujian

cap_l = cv2.VideoCapture(IDX_KIRI)
cap_r = cv2.VideoCapture(IDX_KANAN)

if not cap_l.isOpened() or not cap_r.isOpened():
  raise RuntimeError(
      "Salah satu lensa (index 0 atau 1) gagal dibuka. Pastikan tidak ada"
      " aplikasi kamera lain yang sedang aktif."
  )

ret_l, frame_l = cap_l.read()
ret_r, frame_r = cap_r.read()

if not ret_l or not ret_r:
  raise RuntimeError("Kamera terbuka, tetapi gagal membaca frame.")

h, w, _ = frame_l.shape
fourcc = cv2.VideoWriter_fourcc(*"mp4v")
out = cv2.VideoWriter(OUTPUT_NAME, fourcc, 30.0, (w * 2, h))

print(
    f"Resolusi gabungan: {w*2}x{h}. Tekan 's' untuk mulai rekam, 'q' untuk"
    " berhenti."
)
recording = False

while True:
  ret_l, frame_l = cap_l.read()
  ret_r, frame_r = cap_r.read()

  if not ret_l or not ret_r:
    print("Aliran gambar dari salah satu lensa terputus.")
    break

  # Gabungkan gambar kiri dan kanan secara berdampingan
  combined = np.hstack((frame_l, frame_r))
  display = combined.copy()

  if recording:
    out.write(combined)
    cv2.putText(
        display,
        "REC",
        (20, 40),
        cv2.FONT_HERSHEY_SIMPLEX,
        1,
        (0, 0, 255),
        2,
    )
  else:
    cv2.putText(
        display,
        "STANDBY (Tekan S)",
        (20, 40),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.8,
        (0, 255, 0),
        2,
    )

  cv2.imshow("Stereo Camera Recorder (Kiri | Kanan)", display)
  key = cv2.waitKey(1) & 0xFF
  if key == ord("s"):
    recording = True
    print("Perekaman dimulai...")
  elif key == ord("q"):
    break

cap_l.release()
cap_r.release()
out.release()
cv2.destroyAllWindows()
print(f"Video tersimpan ke {OUTPUT_NAME}")