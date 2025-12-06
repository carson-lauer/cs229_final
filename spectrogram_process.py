import librosa
import numpy as np
from scipy.ndimage import gaussian_filter
import torch
from pathlib import Path

input_dir = Path("coastal_data_2/")
output_dir = Path("coastal_data_2_processed/")

sr_target = 44000
segment_length = 1
num_segments = 60 # 60 seconds -> 60 segments

for wav_file in input_dir.glob("*.WAV"):
    y, sr = librosa.load(wav_file, sr=sr_target)
    total_len = len(y)
    seg_samples = segment_length * sr

    i = 0
    for start in range(num_segments):
        start = i * seg_samples
        end = start + seg_samples
        y_seg = y[start:end]

        S = librosa.feature.melspectrogram(
            y=y_seg, sr=sr, n_fft=2048, hop_length=512, n_mels=128
        )
        S_dB = librosa.power_to_db(S, ref=np.max)
        s_dB = gaussian_filter(S_dB, sigma=1.0)

        # Normalize
        S_norm = (S_dB - S_dB.min()) / (S_dB.max() - S_dB.min())
        tensor = torch.tensor(S_norm, dtype=torch.float32)

        # Save with segment index
        out_name = f"{wav_file.stem}_seg{i:02d}.pt"
        torch.save(tensor, output_dir / out_name)
        i += 1

    print(f"Processed {wav_file.stem}: {num_segments} segments")

