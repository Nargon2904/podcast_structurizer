import librosa
from typing import List, Dict
import os

class SpeakerDiarizer:
    """Обертка для диаризации спикеров с отложенной загрузкой"""
    
    def __init__(self, token: str = None, enabled: bool = True):
        """
        Args:
            token: Hugging Face токен
            enabled: Если False, диаризация пропускается (всегда один спикер)
        """
        self.token = token or os.getenv("HF_TOKEN")
        self.pipeline = None
        self._initialized = False
        self.enabled = enabled
    
    def _init_pyannote(self):
        """Ленивая инициализация pyannote — только при первом использовании"""
        if self._initialized or not self.enabled:
            return
        
        try:
            from pyannote.audio import Pipeline
            self.pipeline = Pipeline.from_pretrained(
                "pyannote/speaker-diarization-community-1",
                token=self.token
            )
            self._initialized = True
            print("   Используется pyannote.audio")
        except Exception as e:
            print(f"   pyannote не загрузился: {e}")
            self._initialized = False
    
    def diarize(self, audio_path: str, num_speakers: int = 2) -> List[Dict]:
        """
        Определяет, кто и когда говорит.
        Если диаризация отключена или не удалась, возвращает один сегмент.
        """
        # Если диаризация отключена — сразу возвращаем один сегмент
        if not self.enabled:
            duration = librosa.get_duration(path=audio_path)
            return [{
                'start': 0,
                'end': duration,
                'speaker': 'SPEAKER_00'
            }]
        
        # Пытаемся использовать pyannote
        self._init_pyannote()
        
        segments = []
        if self._initialized and self.pipeline:
            try:
                segments = self._diarize_pyannote(audio_path, num_speakers)
            except Exception as e:
                print(f"   Ошибка pyannote: {e}")
                segments = []
        
        # Если не удалось — создаем заглушку
        if len(segments) == 0:
            print("   Используется единый сегмент (диаризация не удалась)")
            duration = librosa.get_duration(path=audio_path)
            segments = [{
                'start': 0,
                'end': duration,
                'speaker': 'SPEAKER_00'
            }]
        
        return segments
    
    def _diarize_pyannote(self, audio_path: str, num_speakers: int) -> List[Dict]:
        """Внутренний метод для pyannote"""
        import torch
        
        audio, sample_rate = librosa.load(audio_path, sr=16000)
        waveform = torch.from_numpy(audio).unsqueeze(0)
        
        audio_dict = {
            'waveform': waveform,
            'sample_rate': sample_rate
        }
        
        output = self.pipeline(audio_dict, num_speakers=num_speakers)
        
        # Пробуем speaker_diarization
        annotation = output.speaker_diarization
        segments = self._extract_segments(annotation)
        
        # Если не нашли — пробуем exclusive
        if len(segments) == 0:
            annotation2 = output.exclusive_speaker_diarization
            segments = self._extract_segments(annotation2)
        
        return segments
    
    def _extract_segments(self, annotation) -> List[Dict]:
        """Извлекает сегменты из Annotation"""
        segments = []
        for segment, track in annotation.itertracks():
            if segment.end - segment.start < 0.5:
                continue
            labels = annotation.get_labels(track)
            if labels:
                speaker = list(labels)[0]
                segments.append({
                    'start': segment.start,
                    'end': segment.end,
                    'speaker': str(speaker)
                })
        return segments