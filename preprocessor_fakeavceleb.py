import os
import sys

# Set matplotlib backend BEFORE importing matplotlib
import matplotlib
matplotlib.use('Agg')  # Use non-interactive backend

import cv2
import numpy as np
import librosa
import librosa.display
import matplotlib.pyplot as plt
from moviepy import VideoFileClip
from facenet_pytorch import MTCNN
from PIL import Image
import torch
from pathlib import Path
from tqdm import tqdm

# Fix OpenCV Qt conflict
os.environ["QT_QPA_PLATFORM"] = "offscreen"

class VideoPreprocessor:
    def __init__(self, input_dir, output_dir, sampling_mode='interval', num_frames=15, interval_seconds=1):
        """
        Initialize the preprocessor.
        
        Args:
            input_dir: Path to the FakeAVCeleb dataset
            output_dir: Path to output the processed data
            sampling_mode: 'linear' for uniform sampling of num_frames, 'interval' for sampling at fixed time intervals
            num_frames: Number of frames to sample per video (used when sampling_mode='linear')
            interval_seconds: Interval in seconds between sampled frames (used when sampling_mode='interval')
        """
        self.input_dir = Path(input_dir)
        self.output_dir = Path(output_dir)
        self.sampling_mode = sampling_mode
        self.num_frames = num_frames
        self.interval_seconds = interval_seconds
        
        # Define the category folders in FakeAVCeleb
        self.categories = [
            'FakeVideo-FakeAudio',
            'FakeVideo-RealAudio', 
            'RealVideo-FakeAudio',
            'RealVideo-RealAudio'
        ]
        
        # Initialize MTCNN for face detection
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.mtcnn = MTCNN(
            image_size=224,
            margin=40,
            min_face_size=20,
            thresholds=[0.6, 0.7, 0.7],
            factor=0.709,
            post_process=True,
            device=self.device,
            keep_all=True
        )
        print(f"Using device: {self.device}")
        
    def create_folder_structure(self, video_path, category):
        """
        Create the folder structure for a video, preserving Category/Ethnicity/Gender only.
        
        Structure:
        output_dir/
        ├── FakeVideo-FakeAudio/
        │   └── African/
        │       └── men/
        │           └── video_name/
        │               ├── Frames/
        │               └── Audio/
        ...
        
        Args:
            video_path: Full path to the video file
            category: Main category (e.g., 'FakeVideo-FakeAudio')
        """
        # Extract ethnicity and gender from path
        # Path structure: .../Category/Ethnicity/Gender/ID/video.mp4
        parts = video_path.parts
        
        # Find the category index in path
        try:
            cat_idx = parts.index(category)
            ethnicity = parts[cat_idx + 1]
            gender = parts[cat_idx + 2]
            # Skip the ID folder (parts[cat_idx + 3])
        except (ValueError, IndexError):
            # Fallback: use parent directories
            ethnicity = video_path.parent.parent.parent.name
            gender = video_path.parent.parent.name
        
        video_name = video_path.stem
        
        # Create output path: Category/Ethnicity/Gender/VideoName
        video_folder = self.output_dir / category / ethnicity / gender / video_name
        frames_folder = video_folder / "Frames"
        audio_folder = video_folder / "Audio"
        
        frames_folder.mkdir(parents=True, exist_ok=True)
        audio_folder.mkdir(parents=True, exist_ok=True)
        
        return frames_folder, audio_folder
    
    def sample_frame_indices_linear(self, total_frames, num_samples):
        """
        Sample frame indices uniformly across the video.
        """
        if total_frames <= num_samples:
            return list(range(total_frames))
        
        indices = np.linspace(0, total_frames - 1, num_samples, dtype=int)
        return indices.tolist()
    
    def sample_frame_indices_interval(self, total_frames, fps, interval_seconds):
        """
        Sample frame indices at fixed time intervals.
        """
        if fps <= 0:
            fps = 30
        
        indices = []
        frames_per_interval = fps * interval_seconds
        frame_idx = 0
        while frame_idx < total_frames:
            indices.append(int(frame_idx))
            frame_idx += frames_per_interval
        
        return indices
    
    def sample_frame_indices(self, total_frames, fps):
        """
        Sample frame indices based on the configured sampling mode.
        """
        if self.sampling_mode == 'linear':
            return self.sample_frame_indices_linear(total_frames, self.num_frames)
        elif self.sampling_mode == 'interval':
            return self.sample_frame_indices_interval(total_frames, fps, self.interval_seconds)
        else:
            raise ValueError(f"Unknown sampling mode: {self.sampling_mode}. Use 'linear' or 'interval'.")
    
    def extract_faces_from_video(self, video_path, frames_folder, fps):
        """
        Extract faces from sampled frames using MTCNN.
        """
        cap = cv2.VideoCapture(str(video_path))
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        
        if total_frames == 0:
            print(f"Warning: Could not read frames from {video_path}")
            cap.release()
            return 0
        
        sample_indices = self.sample_frame_indices(total_frames, fps)
        
        saved_count = 0
        for idx in sample_indices:
            cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
            ret, frame = cap.read()
            
            if not ret:
                continue
            
            frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            
            timestamp_sec = idx / fps
            timestamp_str = f"{timestamp_sec:.3f}".replace(".", "_")
            
            try:
                boxes, probs = self.mtcnn.detect(frame_rgb)
                
                if boxes is not None and len(boxes) > 0:
                    best_idx = np.argmax(probs)
                    box = boxes[best_idx]
                    
                    x1, y1, x2, y2 = [int(b) for b in box]
                    
                    padding = 20
                    h, w = frame_rgb.shape[:2]
                    x1 = max(0, x1 - padding)
                    y1 = max(0, y1 - padding)
                    x2 = min(w, x2 + padding)
                    y2 = min(h, y2 + padding)
                    
                    face = frame_rgb[y1:y2, x1:x2]
                    
                    if face.size > 0:
                        face_resized = cv2.resize(face, (224, 224))
                        filename = f"frame_{idx:06d}_time_{timestamp_str}s.png"
                        face_pil = Image.fromarray(face_resized)
                        face_pil.save(frames_folder / filename)
                        saved_count += 1
                else:
                    frame_resized = cv2.resize(frame_rgb, (224, 224))
                    filename = f"frame_{idx:06d}_time_{timestamp_str}s_noface.png"
                    frame_pil = Image.fromarray(frame_resized)
                    frame_pil.save(frames_folder / filename)
                    saved_count += 1
                    
            except Exception as e:
                print(f"Error detecting face at frame {idx}: {e}")
                continue
        
        cap.release()
        return saved_count
    
    def extract_mel_spectrogram(self, video_path, audio_folder):
        """
        Extract audio from video and generate mel spectrogram.
        """
        temp_audio_path = None
        try:
            video = VideoFileClip(str(video_path))
            
            if video.audio is None:
                print(f"Warning: No audio track in {video_path}")
                video.close()
                return False
            
            temp_audio_path = audio_folder / "temp_audio.wav"
            
            old_stdout = sys.stdout
            old_stderr = sys.stderr
            sys.stdout = open(os.devnull, 'w')
            sys.stderr = open(os.devnull, 'w')
            
            try:
                video.audio.write_audiofile(str(temp_audio_path), fps=22050)
            finally:
                sys.stdout.close()
                sys.stderr.close()
                sys.stdout = old_stdout
                sys.stderr = old_stderr
            
            video.close()
            
            y, sr = librosa.load(str(temp_audio_path), sr=22050)
            
            mel_spec = librosa.feature.melspectrogram(
                y=y, 
                sr=sr, 
                n_mels=128,
                fmax=8000,
                n_fft=2048,
                hop_length=512
            )
            
            mel_spec_db = librosa.power_to_db(mel_spec, ref=np.max)
            
            fig, ax = plt.subplots(figsize=(12, 4))
            img = librosa.display.specshow(
                mel_spec_db, 
                x_axis='time', 
                y_axis='mel',
                sr=sr,
                fmax=8000,
                ax=ax,
                cmap='magma'
            )
            fig.colorbar(img, ax=ax, format='%+2.0f dB')
            ax.set(title='Mel Spectrogram')
            plt.tight_layout()
            
            spectrogram_path = audio_folder / "mel_spectrogram.png"
            plt.savefig(spectrogram_path, dpi=150, bbox_inches='tight')
            plt.close(fig)
            
            if temp_audio_path and temp_audio_path.exists():
                temp_audio_path.unlink()
            
            return True
            
        except Exception as e:
            print(f"Error extracting audio from {video_path}: {e}")
            if temp_audio_path and temp_audio_path.exists():
                temp_audio_path.unlink()
            return False
    
    def process_video(self, video_path, category):
        """
        Process a single video: extract faces and mel spectrogram.
        """
        frames_folder, audio_folder = self.create_folder_structure(video_path, category)
        
        cap = cv2.VideoCapture(str(video_path))
        fps = cap.get(cv2.CAP_PROP_FPS)
        if fps == 0:
            fps = 30
        cap.release()
        
        num_faces = self.extract_faces_from_video(video_path, frames_folder, fps)
        audio_success = self.extract_mel_spectrogram(video_path, audio_folder)
        
        return num_faces, audio_success
    
    def find_all_videos(self, directory):
        """
        Recursively find all video files in a directory and its subdirectories.
        """
        video_extensions = {'.mp4', '.avi', '.mov', '.mkv', '.webm', '.flv'}
        video_files = []
        
        for root, dirs, files in os.walk(directory):
            for file in files:
                if Path(file).suffix.lower() in video_extensions:
                    video_files.append(Path(root) / file)
        
        return video_files
    
    def process_dataset(self):
        """
        Process the entire FakeAVCeleb dataset.
        """
        print("Scanning FakeAVCeleb dataset structure...")
        
        total_videos = 0
        for category in self.categories:
            category_path = self.input_dir / category
            
            if not category_path.exists():
                print(f"Warning: {category_path} does not exist. Skipping...")
                continue
            
            video_files = self.find_all_videos(category_path)
            
            if not video_files:
                print(f"Warning: No video files found in {category_path}")
                continue
            
            total_videos += len(video_files)
            print(f"\nProcessing {len(video_files)} videos in '{category}'...")
            
            for video_path in tqdm(video_files, desc=f"Processing {category}"):
                try:
                    num_faces, audio_success = self.process_video(video_path, category)
                    
                    status = f"Faces: {num_faces}, Audio: {'✓' if audio_success else '✗'}"
                    tqdm.write(f"  {video_path.name}: {status}")
                    
                except Exception as e:
                    print(f"Error processing {video_path}: {e}")
                    continue
        
        print(f"\nDataset preprocessing complete! Processed {total_videos} videos.")
    
    def print_directory_structure(self):
        """
        Print the directory structure of the input folder for debugging.
        """
        print("\n" + "="*60)
        print("FAKEAVCELEB DATASET STRUCTURE")
        print("="*60)
        
        for category in self.categories:
            category_path = self.input_dir / category
            if not category_path.exists():
                print(f"\n❌ {category}/ (NOT FOUND)")
                continue
                
            print(f"\n📁 {category}/")
            
            for ethnicity in sorted(category_path.iterdir()):
                if ethnicity.is_dir():
                    print(f"   📁 {ethnicity.name}/")
                    
                    for gender in sorted(ethnicity.iterdir()):
                        if gender.is_dir():
                            person_ids = [d for d in gender.iterdir() if d.is_dir()]
                            video_count = len(self.find_all_videos(gender))
                            print(f"      📁 {gender.name}/ ({len(person_ids)} persons, {video_count} videos)")
        
        print("\n" + "="*60)
        print("\nOUTPUT STRUCTURE (ID folders eliminated):")
        print("="*60)
        print("output_dir/")
        print("├── FakeVideo-FakeAudio/")
        print("│   └── African/")
        print("│       └── men/")
        print("│           └── video_name/")
        print("│               ├── Frames/")
        print("│               └── Audio/")
        print("...")
        print("="*60)


def main():
    # Configuration for FakeAVCeleb dataset
    INPUT_DIR = "/home/sajjad/Downloads/DeepFakePaper/FakeAVCeleb_v1.2"
    OUTPUT_DIR = "/home/sajjad/Downloads/DeepFakePaper/processed_FakeAVCeleb_v2"
    
    # Sampling configuration
    SAMPLING_MODE = 'interval'
    NUM_FRAMES = 15
    INTERVAL_SECONDS = 2
    
    preprocessor = VideoPreprocessor(
        input_dir=INPUT_DIR,
        output_dir=OUTPUT_DIR,
        sampling_mode=SAMPLING_MODE,
        num_frames=NUM_FRAMES,
        interval_seconds=INTERVAL_SECONDS
    )
    
    preprocessor.print_directory_structure()
    preprocessor.process_dataset()


if __name__ == "__main__":
    main()