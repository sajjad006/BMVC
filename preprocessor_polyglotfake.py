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
            input_dir: Path to the dataset containing 'Real' and 'Fake' folders with videos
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
        
    def create_folder_structure(self, video_name, category):
        """
        Create the folder structure for a video.
        
        Structure:
        output_dir/
        ├── Real/
        │   └── video_name/
        │       ├── Frames/
        │       └── Audio/
        └── Fake/
            └── video_name/
                ├── Frames/
                └── Audio/
        """
        video_folder = self.output_dir / category / video_name
        frames_folder = video_folder / "Frames"
        audio_folder = video_folder / "Audio"
        
        frames_folder.mkdir(parents=True, exist_ok=True)
        audio_folder.mkdir(parents=True, exist_ok=True)
        
        return frames_folder, audio_folder
    
    def sample_frame_indices_linear(self, total_frames, num_samples):
        """
        Sample frame indices uniformly across the video.
        
        Args:
            total_frames: Total number of frames in the video
            num_samples: Number of frames to sample
            
        Returns:
            List of frame indices to sample
        """
        if total_frames <= num_samples:
            return list(range(total_frames))
        
        # Uniform sampling across the video
        indices = np.linspace(0, total_frames - 1, num_samples, dtype=int)
        return indices.tolist()
    
    def sample_frame_indices_interval(self, total_frames, fps, interval_seconds):
        """
        Sample frame indices at fixed time intervals.
        
        Args:
            total_frames: Total number of frames in the video
            fps: Frames per second of the video
            interval_seconds: Interval in seconds between sampled frames
            
        Returns:
            List of frame indices to sample
        """
        if fps <= 0:
            fps = 30  # Default FPS
        
        # Calculate frame indices at specified intervals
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
        
        Args:
            total_frames: Total number of frames in the video
            fps: Frames per second of the video
            
        Returns:
            List of frame indices to sample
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
        
        Args:
            video_path: Path to the video file
            frames_folder: Folder to save extracted face images
            fps: Frames per second of the video
        """
        cap = cv2.VideoCapture(str(video_path))
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        
        if total_frames == 0:
            print(f"Warning: Could not read frames from {video_path}")
            cap.release()
            return 0
        
        # Get frame indices to sample based on sampling mode
        sample_indices = self.sample_frame_indices(total_frames, fps)
        
        saved_count = 0
        for idx in sample_indices:
            cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
            ret, frame = cap.read()
            
            if not ret:
                continue
            
            # Convert BGR to RGB
            frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            
            # Calculate timestamp
            timestamp_sec = idx / fps
            timestamp_str = f"{timestamp_sec:.3f}".replace(".", "_")
            
            # Detect faces using MTCNN
            try:
                boxes, probs = self.mtcnn.detect(frame_rgb)
                
                if boxes is not None and len(boxes) > 0:
                    # Get the face with highest probability
                    best_idx = np.argmax(probs)
                    box = boxes[best_idx]
                    
                    # Extract face region with some padding
                    x1, y1, x2, y2 = [int(b) for b in box]
                    
                    # Add padding
                    padding = 20
                    h, w = frame_rgb.shape[:2]
                    x1 = max(0, x1 - padding)
                    y1 = max(0, y1 - padding)
                    x2 = min(w, x2 + padding)
                    y2 = min(h, y2 + padding)
                    
                    face = frame_rgb[y1:y2, x1:x2]
                    
                    if face.size > 0:
                        # Resize face to standard size
                        face_resized = cv2.resize(face, (224, 224))
                        
                        # Save the face image
                        filename = f"frame_{idx:06d}_time_{timestamp_str}s.png"
                        face_pil = Image.fromarray(face_resized)
                        face_pil.save(frames_folder / filename)
                        saved_count += 1
                else:
                    # If no face detected, save the entire frame (resized)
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
        
        Args:
            video_path: Path to the video file
            audio_folder: Folder to save the mel spectrogram image
        """
        temp_audio_path = None
        try:
            # Extract audio using moviepy
            video = VideoFileClip(str(video_path))
            
            if video.audio is None:
                print(f"Warning: No audio track in {video_path}")
                video.close()
                return False
            
            # Save temporary audio file
            temp_audio_path = audio_folder / "temp_audio.wav"
            
            # Suppress moviepy output by redirecting stdout/stderr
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
            
            # Load audio with librosa
            y, sr = librosa.load(str(temp_audio_path), sr=22050)
            
            # Generate mel spectrogram
            mel_spec = librosa.feature.melspectrogram(
                y=y, 
                sr=sr, 
                n_mels=128,
                fmax=8000,
                n_fft=2048,
                hop_length=512
            )
            
            # Convert to log scale (dB)
            mel_spec_db = librosa.power_to_db(mel_spec, ref=np.max)
            
            # Create and save the mel spectrogram image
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
            
            # Save the spectrogram
            spectrogram_path = audio_folder / "mel_spectrogram.png"
            plt.savefig(spectrogram_path, dpi=150, bbox_inches='tight')
            plt.close(fig)
            
            # Remove temporary audio file
            if temp_audio_path and temp_audio_path.exists():
                temp_audio_path.unlink()
            
            return True
            
        except Exception as e:
            print(f"Error extracting audio from {video_path}: {e}")
            # Clean up temp file if it exists
            if temp_audio_path and temp_audio_path.exists():
                temp_audio_path.unlink()
            return False
    
    def process_video(self, video_path, category):
        """
        Process a single video: extract faces and mel spectrogram.
        
        Args:
            video_path: Path to the video file
            category: 'Real' or 'Fake'
        """
        video_name = video_path.stem  # Get filename without extension
        
        # Create folder structure
        frames_folder, audio_folder = self.create_folder_structure(video_name, category)
        
        # Get video FPS
        cap = cv2.VideoCapture(str(video_path))
        fps = cap.get(cv2.CAP_PROP_FPS)
        if fps == 0:
            fps = 30  # Default FPS
        cap.release()
        
        # Extract faces from video
        num_faces = self.extract_faces_from_video(video_path, frames_folder, fps)
        
        # Extract mel spectrogram
        audio_success = self.extract_mel_spectrogram(video_path, audio_folder)
        
        return num_faces, audio_success
    
    def find_all_videos(self, directory):
        """
        Recursively find all video files in a directory and its subdirectories.
        
        Args:
            directory: Path to search for videos
            
        Returns:
            List of video file paths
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
        Process the entire dataset, handling nested subdirectories.
        """
        categories = ['real', 'fake']
        
        # Print directory structure for debugging
        print("Scanning input directory structure...")
        for category in categories:
            category_path = self.input_dir / category
            if category_path.exists():
                print(f"\nFound '{category}' folder at: {category_path}")
                # List immediate subdirectories
                subdirs = [d for d in category_path.iterdir() if d.is_dir()]
                if subdirs:
                    print(f"  Subdirectories: {[d.name for d in subdirs[:10]]}...")
        
        for category in categories:
            category_path = self.input_dir / category
            
            if not category_path.exists():
                # Try different case variations
                for variant in [category, category.capitalize(), category.upper()]:
                    alt_path = self.input_dir / variant
                    if alt_path.exists():
                        category_path = alt_path
                        break
                else:
                    print(f"Warning: {category_path} does not exist. Skipping...")
                    continue
            
            # Find all video files recursively
            video_files = self.find_all_videos(category_path)
            
            if not video_files:
                print(f"Warning: No video files found in {category_path}")
                continue
            
            # Map output category to proper case (Real/Fake)
            output_category = category.capitalize()
            
            print(f"\nProcessing {len(video_files)} videos in '{category}' folder...")
            
            for video_path in tqdm(video_files, desc=f"Processing {category}"):
                try:
                    num_faces, audio_success = self.process_video(video_path, output_category)
                    
                    status = f"Faces: {num_faces}, Audio: {'✓' if audio_success else '✗'}"
                    tqdm.write(f"  {video_path.name}: {status}")
                    
                except Exception as e:
                    print(f"Error processing {video_path}: {e}")
                    continue
        
        print("\nDataset preprocessing complete!")
    
    def print_directory_structure(self):
        """
        Print the directory structure of the input folder for debugging.
        """
        print("\n" + "="*60)
        print("INPUT DIRECTORY STRUCTURE")
        print("="*60)
        
        for item in self.input_dir.iterdir():
            print(f"\n📁 {item.name}/")
            if item.is_dir():
                for sub_item in list(item.iterdir())[:10]:
                    if sub_item.is_dir():
                        print(f"   📁 {sub_item.name}/")
                        # Show a few files in subdirectory
                        files = list(sub_item.iterdir())[:3]
                        for f in files:
                            print(f"      📄 {f.name}")
                        if len(list(sub_item.iterdir())) > 3:
                            print(f"      ... and {len(list(sub_item.iterdir())) - 3} more files")
                    else:
                        print(f"   📄 {sub_item.name}")
                if len(list(item.iterdir())) > 10:
                    print(f"   ... and {len(list(item.iterdir())) - 10} more items")
        
        print("\n" + "="*60)


def main():
    # Configuration
    INPUT_DIR = "/home/sajjad/Downloads/DeepFakePaper/PolyGlotFake"  # Adjust this path
    OUTPUT_DIR = "/home/sajjad/Downloads/DeepFakePaper/processed_datasetv2"  # Adjust this path
    
    # Sampling configuration
    # Choose sampling_mode: 'linear' or 'interval'
    # - 'linear': Uniformly samples num_frames across the video
    # - 'interval': Samples one frame every interval_seconds
    SAMPLING_MODE = 'interval'  # Use 'linear' for uniform sampling, 'interval' for time-based
    NUM_FRAMES = 15  # Number of frames to sample (used when sampling_mode='linear')
    INTERVAL_SECONDS = 2  # Interval in seconds between frames (used when sampling_mode='interval')
    
    # Create preprocessor
    preprocessor = VideoPreprocessor(
        input_dir=INPUT_DIR,
        output_dir=OUTPUT_DIR,
        sampling_mode=SAMPLING_MODE,
        num_frames=NUM_FRAMES,
        interval_seconds=INTERVAL_SECONDS
    )
    
    # Print directory structure first to understand the layout
    preprocessor.print_directory_structure()
    
    # Process dataset
    preprocessor.process_dataset()


if __name__ == "__main__":
    main()