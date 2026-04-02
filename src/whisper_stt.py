import whisper
from typing import List, Dict

class SpeechToText:
    """Обертка над OpenAI Whisper для транскрибации"""
    
    def __init__(self, model_size: str = "base"):
        """
        Args:
            model_size: tiny, base, small, medium, large
        """
        self.model = whisper.load_model(model_size)
    
    def transcribe(self, audio_path: str, language: str = "ru") -> List[Dict]:
        """
        Транскрибирует аудиофайл
        
        Returns:
            List[Dict]: [{'start': float, 'end': float, 'text': str}, ...]
        """
        result = self.model.transcribe(audio_path, language=language)
        
        segments = []
        for seg in result["segments"]:
            segments.append({
                'start': seg['start'],
                'end': seg['end'],
                'text': seg['text'].strip()
            })
        
        return segments