"""
Script cek kamera (Tahap T0 - Persiapan).
Membuka webcam lokal, menampilkan feed di jendela OpenCV, tekan Q atau Esc untuk keluar.
"""

import sys
import cv2


def main() -> int:
    cam_index = int(sys.argv[1]) if len(sys.argv) > 1 else 0
    cap = cv2.VideoCapture(cam_index, cv2.CAP_DSHOW)
    if not cap.isOpened():
        cap = cv2.VideoCapture(cam_index)

    if not cap.isOpened():
        print(f"[ERROR] Gagal membuka kamera indeks {cam_index}.")
        print("Pastikan webcam tidak sedang dipakai aplikasi lain dan izin kamera aktif.")
        return 1

    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = cap.get(cv2.CAP_PROP_FPS)
    print(f"[OK] Kamera {cam_index} terbuka ({w}x{h} @ {fps:.1f} FPS). Tekan Q / Esc untuk keluar.")

    window_name = "Cek Kamera - Tekan Q untuk Keluar"
    cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)

    try:
        while True:
            ok, frame = cap.read()
            if not ok or frame is None:
                print("[ERROR] Gagal membaca frame dari kamera.")
                break

            frame = cv2.flip(frame, 1)
            cv2.putText(
                frame,
                f"Kamera {cam_index} OK ({frame.shape[1]}x{frame.shape[0]}) | Tekan [Q] Keluar",
                (16, 36),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (0, 255, 170),
                2,
                cv2.LINE_AA,
            )
            cv2.imshow(window_name, frame)
            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), ord("Q"), 27):
                break
    finally:
        cap.release()
        cv2.destroyAllWindows()

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
