import cv2
from ultralytics import YOLO
import time
import datetime
import os

model = YOLO('yolov8n.pt')

cap = cv2.VideoCapture(0)
if not cap.isOpened():
    print('Camera not found')
    exit()

video_path = 'video_path'
if not video_path:
    os.makedirs(video_path)

image_path = 'image_path'
if not image_path:
    os.makedirs(image_path)


classes = ['person', 'phone', 'car']
frame_width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
frame_height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
frame_fps = float(cap.get(cv2.CAP_PROP_FPS))

if frame_fps == 0:
    frame_fps = 30.0

fourcc = cv2.VideoWriter_fourcc(*'mp4v')
date = datetime.datetime.now().strftime('%d-%m-%Y_%H:%M:%S')
video_name = f'{video_path}/test_v_{date}.mp4'
out = cv2.VideoWriter(video_name, fourcc, frame_fps, (frame_width, frame_height))

while True:
    fps_start = time.time()
    ret, frame = cap.read()
    if not ret:
        print('Frame not found')
        break

    result = model(frame, stream=True, conf=0.6)

    for i in result:
        for n in i.boxes:
            cls = int(n.cls[0])
            label = model.names[cls]
            conf = float(n.conf[0])

            if label in classes:
                continue

            x, y, w, h = map(int, n.xyxy[0])
            cv2.rectangle(frame, (x, y), (w, h), (255, 0, 0), 2)
            cv2.putText(frame, f'{label}, {conf * 100}', (x, y-10), 2,
                        cv2.FONT_HERSHEY_SIMPLEX, (0, 255, 0), 1, cv2.LINE_AA)

            cv2.putText(frame, 'Motion WEB', (10, 80),  2,
                        cv2.FONT_HERSHEY_SIMPLEX, (0, 255, 0), 1, cv2.LINE_AA)

            cv2.putText(frame, f'{date}', (10, 20), 2,
                        cv2.FONT_HERSHEY_SIMPLEX, (255, 255, 255), 1, cv2.LINE_AA)


            fps_end = time.time()
            fps = 1 / (fps_start - fps_end)
            cv2.putText(frame, f'{fps}', (10, 30), 2, cv2.FONT_HERSHEY_SIMPLEX, (0, 0, 0), 1, cv2.LINE_AA)




    cv2.imshow('Aktan', frame)
    # out.write(frame)

    key = cv2.waitKey(1) & 0xFF
    if key == ord('q'):
        break
    elif key == ord('v'):
        print('запись')
        out.write(frame)
    elif key == ord('s'):
        print('Снимок экрана')
        image_name = f'media_{date}.jpg'
        cv2.imwrite(f'{image_path}/{image_path}', frame)
    else:
        exit()

cap.release()
out.release()
cv2.destroyAllWindows()


