"""
Face Privacy Detector - Módulo de Detecção
Capstone Project - Processamento Digital de Imagens
Centro Universitário Dom Helder
"""

from .face_detector import FacePrivacyDetector
from .webcam_detector import WebcamFaceDetector
from .yolo_detector import YOLOFaceDetector

__all__ = [
    'FacePrivacyDetector',
    'WebcamFaceDetector', 
    'YOLOFaceDetector',
]

__version__ = '1.0.0'
__author__ = 'Seu Nome'
__description__ = 'Detecção de rostos com desfoque para privacidade'
