from src.vad import VoiceActivityDetector
from src.whisper_stt import SpeechToText
from src.diarization import SpeakerDiarizer
from src.classifier import TopicClassifier
from typing import Dict
import os

class PodcastPipeline:
    """Основной пайплайн обработки подкаста"""

    def __init__(self, diarization_enabled: bool = False, merge_segments: bool = True):
        self.vad = VoiceActivityDetector()
        self.stt = SpeechToText(model_size="base")
        self.diarizer = SpeakerDiarizer(enabled=diarization_enabled)
        self.classifier = TopicClassifier()
        self.merge_segments = merge_segments
    
    def process(self, audio_path: str) -> Dict:
        """
        Полный цикл обработки аудиофайла
        """
        print("1/4: Детекция речевых сегментов (VAD)...")
        segments = self.vad.detect(audio_path)
        print(f"   Найдено {len(segments)} речевых сегментов")
        
        print("2/4: Транскрибация речи (Whisper)...")
        transcript = self.stt.transcribe(audio_path)
        print(f"   Распознано {len(transcript)} текстовых блоков")

        # Опциональное объединение сегментов
        if self.merge_segments:
            original_count = len(transcript)
            transcript = self._merge_segments_smart(transcript, max_duration=60)
            print(f"   Объединено {original_count} -> {len(transcript)} сегментов")
        
        print("3/4: Диаризация спикеров (pyannote)...")
        speakers = self.diarizer.diarize(audio_path)
        print(f"   Выделено {len(speakers)} сегментов со спикерами")
        
        print("4/4: Классификация тем (ruBERT)...")
        # Классифицируем КАЖДЫЙ сегмент транскрипции
        for i, seg in enumerate(transcript):
            topics = self.classifier.classify(seg['text'])
            seg['topic'] = topics.get('topic', 'другое')
            seg['topic_confidence'] = topics.get('confidence', 0.0)
            seg['topic_method'] = topics.get('method', 'unknown')
            # Убираем обращение к 'logits', которого может не быть
        print(f"   Классифицировано {len(transcript)} сегментов")
        
        # Формирование результата
        result = {
            'source_file': os.path.basename(audio_path),
            'vad_segments': segments,
            'transcript': transcript,
            'speaker_segments': speakers,
            'combined_segments': self._combine_results(transcript, speakers)
        }
        
        return result
    
    def _merge_segments_smart(self, transcript, max_duration=60):
        """Умное объединение сегментов"""
        if not transcript:
            return []
        
        merged = []
        current = transcript[0].copy()
        current['topic'] = self.classifier.classify(current['text'])['topic']
        
        for seg in transcript[1:]:
            seg_topic = self.classifier.classify(seg['text'])['topic']
            new_duration = (seg['end'] - current['start'])
            
            same_topic = (seg_topic == current['topic'])
            too_short = (seg['end'] - seg['start']) < 15
            within_limit = new_duration <= max_duration
            
            if (same_topic or too_short) and within_limit:
                current['end'] = seg['end']
                current['text'] += " " + seg['text']
            else:
                merged.append(current)
                current = seg.copy()
                current['topic'] = seg_topic
        
        merged.append(current)
        return merged
    
    def _combine_results(self, transcript, speakers):
        """Объединяет транскрипцию и диаризацию"""
        combined = []
        for seg in transcript:
            # Находим спикера для этого временного отрезка
            speaker = "unknown"
            for sp in speakers:
                # Проверяем пересечение отрезков
                if max(sp['start'], seg['start']) < min(sp['end'], seg['end']):
                    speaker = sp['speaker']
                    break
            combined.append({
                'start': seg['start'],
                'end': seg['end'],
                'text': seg['text'],
                'speaker': speaker
            })
        return combined


# Тестовый запуск
if __name__ == "__main__":
    # diarization_enabled=True — если нужно включать
    pipeline = PodcastPipeline(diarization_enabled=False)
    result = pipeline.process("test5.mp3")
    
    print("\n" + "="*50)
    print("РЕЗУЛЬТАТ ОБРАБОТКИ:")
    print("="*50)
    
    for i, seg in enumerate(result['combined_segments']):
        speaker_info = f"[{seg['speaker']}]" if seg['speaker'] != "unknown" else ""
        print(f"{i+1:2d}. [{seg['start']:4.1f}s - {seg['end']:4.1f}s] {speaker_info:12} {seg['text'][:70]}...")
    
    # Вывод информации о классификации
    print("\n" + "="*50)
    print("КЛАССИФИКАЦИЯ ТЕМ:")
    print("="*50)
    for i, seg in enumerate(result['transcript']):
        topic = seg.get('topic', 'не определена')
        method = seg.get('topic_method', 'unknown')
        confidence = seg.get('topic_confidence', 0.0)
        print(f"Сегмент {i+1}: {topic} (метод: {method}, уверенность: {confidence:.2f})")