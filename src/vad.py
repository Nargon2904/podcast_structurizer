import torch
import librosa
from typing import List, Dict

class VoiceActivityDetector:
    """Обертка над Silero-VAD для детекции речевых сегментов"""
    
    def __init__(self):
        self.model, self.utils = torch.hub.load(
            repo_or_dir='snakers4/silero-vad', 
            model='silero_vad',
            trust_repo=True
        )
        self.get_speech_timestamps = self.utils[0]
    
    def detect(self, audio_path: str) -> List[Dict]:
        """
        Детектирует речевые сегменты в аудиофайле
        
        Returns:
            List[Dict]: [{'start': float, 'end': float}, ...]
        """
        # Загрузка аудио
        audio, sample_rate = librosa.load(audio_path, sr=16000)
        wav = torch.from_numpy(audio).unsqueeze(0)
        
        # Детекция речи
        speech_timestamps = self.get_speech_timestamps(
            wav, self.model, sampling_rate=16000
        )
        
        # Приведение к нужному формату
        segments = []
        for ts in speech_timestamps:
            segments.append({
                'start': ts['start'] / 16000,
                'end': ts['end'] / 16000
            })
        
        return segments