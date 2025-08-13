# import os
# import torch
# from PIL import Image
# from transformers import (
#     AutoProcessor,
#     RTDetrForObjectDetection,
#     VitPoseForPoseEstimation,
#     TimesformerForVideoClassification, 
#     AutoImageProcessor
# )
# from dotenv import load_dotenv
# from huggingface_hub import login
# import cv2

# # Load variables from .env file into environment
# load_dotenv()

# # Get the token from env vars
# HUGGINGFACE_TOKEN = os.getenv("HF_TOKEN")
# if not HUGGINGFACE_TOKEN:
#     raise ValueError("HF_TOKEN not found. Please set it in your .env file.")

# # Login to Hugging Face Hub
# login(HUGGINGFACE_TOKEN)

# device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# # === 1. Load Pose Estimation model (ViTPose + RT-DETR detector) ===
# person_processor = AutoProcessor.from_pretrained("PekingU/rtdetr_r50vd_coco_o365", use_auth_token=True)
# person_detector = RTDetrForObjectDetection.from_pretrained("PekingU/rtdetr_r50vd_coco_o365", use_auth_token=True).to(device)

# pose_processor = AutoProcessor.from_pretrained("usyd-community/vitpose-base-simple", token=HUGGINGFACE_TOKEN)
# pose_model = VitPoseForPoseEstimation.from_pretrained("usyd-community/vitpose-base-simple", token=HUGGINGFACE_TOKEN).to(device)

# # === 2. Load SOTA Action Recognition model (Video Swin Transformer) ===
# from torch import nn

# # Video Swin Transformer (pretrained on Kinetics-400)
# # Note: Hugging Face hosts it as a feature extractor, so we'll wrap it for classification
# # video_processor = AutoImageProcessor.from_pretrained(
# #     "MCG-NJU/videomae-base-finetuned-kinetics", token=HUGGINGFACE_TOKEN
# # )
# # video_model = SwinModel.from_pretrained(
# #     "MCG-NJU/videomae-base-finetuned-kinetics", token=HUGGINGFACE_TOKEN
# # ).to(device)

# video_processor = AutoImageProcessor.from_pretrained(
#     "facebook/timesformer-base-finetuned-k400", token=HUGGINGFACE_TOKEN
# )

# video_model = TimesformerForVideoClassification.from_pretrained(
#     "facebook/timesformer-base-finetuned-k400", token=HUGGINGFACE_TOKEN
# ).to(device)

# # Custom classifier head for Kinetics-400 (adjust num_labels if needed)
# num_labels = 400  # Kinetics-400 classes
# classifier_head = nn.Linear(video_model.config.hidden_size, num_labels).to(device)

# video_model.eval()
# classifier_head.eval()

# # === 3. Helper: get pose keypoints from a single image ===
# def get_pose_keypoints(image: Image.Image):
#     inputs = person_processor(images=image, return_tensors="pt").to(device)
#     outputs = person_detector(**inputs)
#     results = person_processor.post_process_object_detection(
#         outputs,
#         target_sizes=torch.tensor([(image.height, image.width)]),
#         threshold=0.3
#     )

#     boxes = results[0]["boxes"][results[0]["labels"] == 0].cpu()
#     keypoints_list = []

#     for b in boxes:
#         x1, y1, x2, y2 = b.tolist()
#         w = x2 - x1
#         h = y2 - y1
#         xywh_box = [x1, y1, w, h]

#         pose_inputs = pose_processor(
#             images=[image],
#             boxes=[[xywh_box]],
#             return_tensors="pt"
#         ).to(device)

#         with torch.no_grad():
#             pose_outputs = pose_model(**pose_inputs)

#         processed_poses = pose_processor.post_process_pose_estimation(
#             pose_outputs,
#             boxes=[[xywh_box]],
#             target_sizes=[(image.height, image.width)]
#         )

#         print("processed_poses", processed_poses)   # For, testing

#         for person in processed_poses[0]:
#             keypoints_list.append(person['keypoints'])

#     return keypoints_list

# def recognize_action_from_video_frames(frames: list[Image.Image]):
#     video_inputs = video_processor(frames, return_tensors="pt").to(device)  
#     with torch.no_grad():
#         outputs = video_model(**video_inputs)
#         logits = outputs.logits
#         predicted_class = logits.argmax(-1).item()
#     return predicted_class

# # === 5. Get video frames ===
# def get_video_frames(video_path: str):
#     video = cv2.VideoCapture(video_path)
#     frames = []
#     while True:
#         ret, frame = video.read()
#         if not ret:
#             break
#         frames.append(Image.fromarray(frame))
#     video.release()
#     return frames

# def sample_n_frames(frames, n=8):
#     if len(frames) < n:
#         raise ValueError(f"Not enough frames to sample {n} frames, got {len(frames)}")
#     interval = len(frames) / n
#     sampled_frames = [frames[int(i * interval)] for i in range(n)]
#     return sampled_frames


# # === Example Usage ===
# if __name__ == "__main__":
#     img = Image.open("input/sample_image.jpg")
#     poses = get_pose_keypoints(img)
#     print("Detected poses:", poses)

#     # print(video_model.config.num_frames)  # For, testing
#     # print("Available class labels:", video_model.config.id2label)

#     # video_path = "input/sample_video_2.mp4"
#     # frames = get_video_frames(video_path)
#     # frames = sample_n_frames(frames, n=8)  # sample 8 frames uniformly
#     # predicted_class = recognize_action_from_video_frames(frames)
#     # print("Predicted action class:", predicted_class)
#     # print("Predicted class label:", video_model.config.id2label[predicted_class])



import av
import torch
import numpy as np
from transformers import AutoImageProcessor, TimesformerForVideoClassification

def read_video_pyav(container, indices):
    """
    Decode the video with PyAV decoder.
    Args:
        container (`av.container.input.InputContainer`): PyAV container.
        indices (`list[int]`): List of frame indices to decode.
    Returns:
        np.ndarray: Decoded frames (num_frames, height, width, 3).
    """
    frames = []
    container.seek(0)
    start_index = indices[0]
    end_index = indices[-1]
    for i, frame in enumerate(container.decode(video=0)):
        if i > end_index:
            break
        if i >= start_index and i in indices:
            frames.append(frame)
    return np.stack([x.to_ndarray(format="rgb24") for x in frames])

def sample_frame_indices(clip_len, frame_sample_rate, seg_len):
    """
    Sample frame indices from the video.
    Args:
        clip_len (int): Number of frames to sample.
        frame_sample_rate (int): Sample every n-th frame.
        seg_len (int): Maximum allowed frame index.
    Returns:
        np.ndarray: Sampled frame indices.
    """
    converted_len = int(clip_len * frame_sample_rate)
    if seg_len < converted_len:
        raise ValueError(f"Video too short ({seg_len} frames) for requested sample length ({converted_len} frames).")
    end_idx = np.random.randint(converted_len, seg_len)
    start_idx = end_idx - converted_len
    indices = np.linspace(start_idx, end_idx, num=clip_len)
    indices = np.clip(indices, start_idx, end_idx - 1).astype(np.int64)
    return indices

def main(video_path):
    # Load video container with PyAV
    container = av.open(video_path)
    total_frames = container.streams.video[0].frames

    # TimeSformer model expects 8 frames per clip (default)
    clip_len = 8
    frame_sample_rate = 1  # Use every frame (can be increased to sample less frequently)

    # Sample frame indices to form the input clip
    indices = sample_frame_indices(clip_len=clip_len, frame_sample_rate=frame_sample_rate, seg_len=total_frames)

    # Decode sampled frames
    video_frames = read_video_pyav(container, indices)

    # Load pretrained processor and model
    image_processor = AutoImageProcessor.from_pretrained("MCG-NJU/videomae-base-finetuned-kinetics")
    model = TimesformerForVideoClassification.from_pretrained("facebook/timesformer-base-finetuned-k400")

    # Preprocess video frames and prepare batch tensor
    inputs = image_processor(list(video_frames), return_tensors="pt")

    # Inference
    model.eval()
    with torch.no_grad():
        outputs = model(**inputs)
        logits = outputs.logits

    # Get predicted label
    predicted_label_idx = logits.argmax(-1).item()
    predicted_label = model.config.id2label[predicted_label_idx]

    print(f"Predicted action: {predicted_label}")

if __name__ == "__main__":
    # Replace 'your_video.mp4' with your local video file path
    video_file_path = "input/sample_video_2.mp4"
    main(video_file_path)
