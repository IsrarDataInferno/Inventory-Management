# shelf_counter.py
# Uses the trained YOLOv8 model to count products in a photo or a video.

import time

import cv2
import imageio.v2 as imageio
import numpy as np

# YOLO resizes the picture first. A close-up needs a small size, a full shelf needs a big size
# (these sizes gave the smallest count error on the validation photos)
VIEWS = {"Full shelf": 1280, "Part of a shelf (about 10 to 20 items)": 640, "Close-up (a few items)": 320}
MAX_FRAMES = 40     # a long video is sampled, so it never takes too long on a laptop


def count_frame(model, frame, confidence, image_size=1280):
    # Ask YOLO to find the products in ONE picture
    result = model.predict(frame, conf=confidence, imgsz=image_size,
                           agnostic_nms=True, verbose=False)[0]
    # Turn class numbers (0, 1, 2...) into product names, then count each name
    found = [model.names[int(number)] for number in result.boxes.cls]
    counts = {name: found.count(name) for name in model.names.values()}
    # result.plot() returns the same picture with boxes and labels drawn on it
    return counts, result.plot(line_width=2)


def smooth(list_of_counts):
    # Temporal smoothing: the middle value (median) ignores one-frame mistakes
    names = list_of_counts[0].keys()
    return {name: int(np.median([counts[name] for counts in list_of_counts]) + 0.5)
            for name in names}


def count_video(model, video_path, confidence, save_path=None, show=None, image_size=1280):
    video = cv2.VideoCapture(video_path)
    total_frames = int(video.get(cv2.CAP_PROP_FRAME_COUNT))
    step = max(3, total_frames // MAX_FRAMES)   # use every 3rd frame, or fewer if long
    writer = imageio.get_writer(save_path, fps=6, macro_block_size=2) if save_path else None

    all_counts, model_seconds, position = [], 0, 0
    while True:
        ok, frame = video.read()
        if not ok:              # no more frames: the video has ended
            break
        if position % step == 0:
            start = time.time()
            counts, picture = count_frame(model, frame, confidence, image_size)
            model_seconds += time.time() - start
            all_counts.append(counts)

            # Make the picture 960 pixels wide and change BGR colours to RGB
            height = int(picture.shape[0] * 960 / picture.shape[1]) // 2 * 2
            picture = cv2.cvtColor(cv2.resize(picture, (960, height)), cv2.COLOR_BGR2RGB)
            if writer:
                writer.append_data(picture)
            if show:            # the dashboard uses this to show live progress
                show(picture, smooth(all_counts[-5:]))
        position += 1

    video.release()
    if writer:
        writer.close()
    if not all_counts:
        raise ValueError("The video could not be read. Please record it again as MP4.")
    return smooth(all_counts), len(all_counts) / model_seconds
