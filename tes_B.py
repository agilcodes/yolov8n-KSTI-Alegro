import cv2, time

def tes(backend, nama):
    cap = cv2.VideoCapture(1, backend) if backend else cv2.VideoCapture(1)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
    for _ in range(10):
        cap.read()
    N = 100
    t = time.time()
    for _ in range(N):
        cap.read()
    print(f"{nama}: {N/(time.time()-t):.1f} FPS")
    cap.release()

tes(None, "Default")
tes(cv2.CAP_DSHOW, "DSHOW")
tes(cv2.CAP_MSMF, "MSMF")