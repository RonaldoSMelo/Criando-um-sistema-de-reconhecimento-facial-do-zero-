import cv2
import numpy as np
import torch
from transformers import AutoImageProcessor, AutoModelForObjectDetection
from PIL import Image
import tensorflow as tf

class FaceDetector:
    """
    Detector de faces usando modelos pré-treinados do Hugging Face
    """
    
    def __init__(self, model_name="facebook/detr-resnet-50"):
        """
        Inicializa o detector de faces
        
        Args:
            model_name (str): Nome do modelo do Hugging Face para detecção
        """
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        
        # Carrega o modelo de detecção do Hugging Face
        print(f"Carregando modelo de detecção: {model_name}")
        self.processor = AutoImageProcessor.from_pretrained(model_name)
        self.model = AutoModelForObjectDetection.from_pretrained(model_name)
        self.model.to(self.device)
        self.model.eval()
        
        # Mapeamento de classes para faces (adaptado para detecção de pessoas)
        self.face_class_id = 1  # Classe para pessoa/face
        
    def detect_faces(self, image):
        """
        Detecta faces na imagem
        
        Args:
            image: Imagem OpenCV (BGR) ou PIL Image
            
        Returns:
            list: Lista de bounding boxes das faces detectadas
        """
        # Converte para PIL Image se necessário
        if isinstance(image, np.ndarray):
            # Converte BGR para RGB
            image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
            pil_image = Image.fromarray(image_rgb)
        else:
            pil_image = image
            
        # Prepara a imagem para o modelo
        inputs = self.processor(images=pil_image, return_tensors="pt")
        inputs = {k: v.to(self.device) for k, v in inputs.items()}
        
        # Inferência
        with torch.no_grad():
            outputs = self.model(**inputs)
        
        # Processa as predições
        target_sizes = torch.tensor([pil_image.size[::-1]]).to(self.device)
        results = self.processor.post_process_object_detection(
            outputs, target_sizes=target_sizes, threshold=0.5
        )[0]
        
        faces = []
        for score, label, box in zip(results["scores"], results["labels"], results["boxes"]):
            # Filtra apenas detecções de pessoas/faces
            if label == self.face_class_id and score > 0.7:
                x1, y1, x2, y2 = box.cpu().numpy()
                faces.append({
                    'bbox': [int(x1), int(y1), int(x2), int(y2)],
                    'confidence': float(score)
                })
        
        return faces
    
    def detect_faces_opencv(self, image):
        """
        Método alternativo usando OpenCV para detecção de faces
        Útil como fallback ou para comparação
        """
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        
        # Carrega o classificador Haar cascade para faces
        face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')
        
        faces = face_cascade.detectMultiScale(
            gray,
            scaleFactor=1.1,
            minNeighbors=5,
            minSize=(30, 30)
        )
        
        results = []
        for (x, y, w, h) in faces:
            results.append({
                'bbox': [x, y, x + w, y + h],
                'confidence': 0.9  # Confiança padrão para OpenCV
            })
        
        return results
    
    def draw_faces(self, image, faces):
        """
        Desenha bounding boxes das faces detectadas na imagem
        
        Args:
            image: Imagem OpenCV
            faces: Lista de faces detectadas
            
        Returns:
            numpy.ndarray: Imagem com bounding boxes desenhados
        """
        result_image = image.copy()
        
        for face in faces:
            x1, y1, x2, y2 = face['bbox']
            confidence = face['confidence']
            
            # Desenha o retângulo
            cv2.rectangle(result_image, (x1, y1), (x2, y2), (0, 255, 0), 2)
            
            # Adiciona texto com confiança
            text = f"Face: {confidence:.2f}"
            cv2.putText(result_image, text, (x1, y1-10), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)
        
        return result_image
