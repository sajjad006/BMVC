import os
import pandas as pd
from moviepy import VideoFileClip
from pathlib import Path

def get_video_duration(video_path):
    """Get duration of a video file in seconds."""
    try:
        with VideoFileClip(str(video_path)) as clip:
            return clip.duration
    except Exception as e:
        print(f"Error processing {video_path}: {e}")
        return None

def analyze_videos(root_folder):
    """Analyze all videos in a folder and its subfolders."""
    video_extensions = {'.mp4', '.avi', '.mov', '.mkv', '.wmv', '.flv', '.webm'}
    
    video_data = []
    root_path = Path(root_folder)
    
    # Recursively find all video files
    for video_path in root_path.rglob('*'):
        if video_path.suffix.lower() in video_extensions:
            print(f"Processing: {video_path}")
            duration = get_video_duration(video_path)
            if duration is not None:
                video_data.append({
                    'filename': video_path.name,
                    'filepath': str(video_path),
                    'subfolder': str(video_path.parent.relative_to(root_path)),
                    'duration_seconds': duration,
                    'duration_formatted': f"{int(duration // 60)}:{int(duration % 60):02d}"
                })
    
    return pd.DataFrame(video_data)

def main():
    # Path to PolyGlotFake folder
    polyglotfake_folder = "/home/sajjad/Downloads/DeepFakePaper/PolyGlotFake"
    
    # Check if folder exists
    if not os.path.exists(polyglotfake_folder):
        print(f"Folder not found: {polyglotfake_folder}")
        return
    
    print("Scanning for videos...")
    df = analyze_videos(polyglotfake_folder)
    
    if df.empty:
        print("No videos found!")
        return
    
    # Display the DataFrame
    print("\n" + "="*60)
    print("VIDEO DURATION ANALYSIS")
    print("="*60)
    
    print(f"\nTotal videos found: {len(df)}")
    
    # Calculate statistics
    avg_duration = df['duration_seconds'].mean()
    min_duration = df['duration_seconds'].min()
    max_duration = df['duration_seconds'].max()
    total_duration = df['duration_seconds'].sum()
    
    print(f"\n--- Duration Statistics (in seconds) ---")
    print(f"Average duration: {avg_duration:.2f}s ({int(avg_duration // 60)}:{int(avg_duration % 60):02d})")
    print(f"Minimum duration: {min_duration:.2f}s ({int(min_duration // 60)}:{int(min_duration % 60):02d})")
    print(f"Maximum duration: {max_duration:.2f}s ({int(max_duration // 60)}:{int(max_duration % 60):02d})")
    print(f"Total duration:   {total_duration:.2f}s ({int(total_duration // 3600)}h {int((total_duration % 3600) // 60)}m)")
    
    # Show videos with min and max duration
    min_video = df.loc[df['duration_seconds'].idxmin()]
    max_video = df.loc[df['duration_seconds'].idxmax()]
    
    print(f"\nShortest video: {min_video['filename']} ({min_video['duration_formatted']})")
    print(f"Longest video:  {max_video['filename']} ({max_video['duration_formatted']})")
    
    # Statistics by subfolder
    print(f"\n--- Statistics by Subfolder ---")
    subfolder_stats = df.groupby('subfolder')['duration_seconds'].agg(['count', 'mean', 'min', 'max'])
    print(subfolder_stats.to_string())
    
    # Save DataFrame to CSV
    output_csv = "/home/sajjad/Downloads/DeepFakePaper/video_duration_analysis.csv"
    df.to_csv(output_csv, index=False)
    print(f"\nDataFrame saved to: {output_csv}")
    
    # Display full DataFrame
    print(f"\n--- Full DataFrame ---")
    print(df.to_string())
    
    return df

if __name__ == "__main__":
    df = main()