import cv2
import numpy as np
import torch
from transformers import AutoImageProcessor, AutoModel
from PIL import Image
import tensorflow as tf
from sklearn.metrics.pairwise import cosine_similarity
import pickle
import os

class FaceRecognizer:
    """
    Sistema de reconhecimento facial usando modelos do Hugging Face
    """
    
    def __init__(self, model_name="google/vit-base-patch16-224"):
        """
        Inicializa o reconhecedor de faces
        
        Args:
            model_name (str): Nome do modelo do Hugging Face para extração de features
        """
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        
        # Carrega o modelo de extração de features do Hugging Face
        print(f"Carregando modelo de reconhecimento: {model_name}")
        self.processor = AutoImageProcessor.from_pretrained(model_name)
        self.model = AutoModel.from_pretrained(model_name)
        self.model.to(self.device)
        self.model.eval()
        
        # Banco de dados de faces conhecidas
        self.known_faces = {}
        self.face_embeddings = {}
        self.similarity_threshold = 0.85
        
        # Carrega faces conhecidas se existirem
        self.load_known_faces()
    
    def extract_face_embedding(self, face_image):
        """
        Extrai embedding de uma face
        
        Args:
            face_image: Imagem da face (PIL Image ou numpy array)
            
        Returns:
            numpy.ndarray: Embedding da face
        """
        # Converte para PIL Image se necessário
        if isinstance(face_image, np.ndarray):
            if len(face_image.shape) == 3:
                face_image = cv2.cvtColor(face_image, cv2.COLOR_BGR2RGB)
            pil_image = Image.fromarray(face_image)
        else:
            pil_image = face_image
        
        # Redimensiona para o tamanho esperado pelo modelo
        pil_image = pil_image.resize((224, 224))
        
        # Prepara a imagem para o modelo
        inputs = self.processor(images=pil_image, return_tensors="pt")
        inputs = {k: v.to(self.device) for k, v in inputs.items()}
        
        # Extrai features
        with torch.no_grad():
            outputs = self.model(**inputs)
            
        # Usa o último hidden state como embedding
        embedding = outputs.last_hidden_state.mean(dim=1).cpu().numpy().flatten()
        
        # Normaliza o embedding
        embedding = embedding / np.linalg.norm(embedding)
        
        return embedding
    
    def add_face(self, name, face_image):
        """
        Adiciona uma nova face ao banco de dados
        
        Args:
            name (str): Nome da pessoa
            face_image: Imagem da face
        """
        try:
            embedding = self.extract_face_embedding(face_image)
            
            if name not in self.known_faces:
                self.known_faces[name] = []
                self.face_embeddings[name] = []
            
            self.known_faces[name].append(face_image)
            self.face_embeddings[name].append(embedding)
            
            print(f"Face de {name} adicionada com sucesso!")
            
            # Salva o banco de dados
            self.save_known_faces()
            
        except Exception as e:
            print(f"Erro ao adicionar face: {e}")
    
    def recognize_face(self, face_image):
        """
        Reconhece uma face
        
        Args:
            face_image: Imagem da face a ser reconhecida
            
        Returns:
            tuple: (nome, confiança) ou (None, 0) se não reconhecida
        """
        if not self.known_faces:
            return None, 0
        
        try:
            # Extrai embedding da face
            query_embedding = self.extract_face_embedding(face_image)
            
            best_match = None
            best_similarity = 0
            
            # Compara com todas as faces conhecidas
            for name, embeddings in self.face_embeddings.items():
                for embedding in embeddings:
                    similarity = cosine_similarity(
                        [query_embedding], [embedding]
                    )[0][0]
                    
                    if similarity > best_similarity:
                        best_similarity = similarity
                        best_match = name
            
            # Retorna resultado se acima do threshold
            if best_similarity >= self.similarity_threshold:
                return best_match, best_similarity
            else:
                return None, best_similarity
                
        except Exception as e:
            print(f"Erro no reconhecimento: {e}")
            return None, 0
    
    def save_known_faces(self):
        """Salva o banco de dados de faces"""
        try:
            data = {
                'known_faces': self.known_faces,
                'face_embeddings': self.face_embeddings
            }
            
            with open('models/face_database.pkl', 'wb') as f:
                pickle.dump(data, f)
                
        except Exception as e:
            print(f"Erro ao salvar banco de dados: {e}")
    
    def load_known_faces(self):
        """Carrega o banco de dados de faces"""
        try:
            if os.path.exists('models/face_database.pkl'):
                with open('models/face_database.pkl', 'rb') as f:
                    data = pickle.load(f)
                
                self.known_faces = data.get('known_faces', {})
                self.face_embeddings = data.get('face_embeddings', {})
                
                print(f"Banco de dados carregado: {len(self.known_faces)} pessoas conhecidas")
                
        except Exception as e:
            print(f"Erro ao carregar banco de dados: {e}")
    
    def get_known_faces_count(self):
        """Retorna o número de pessoas conhecidas"""
        return len(self.known_faces)
    
    def remove_face(self, name):
        """Remove uma pessoa do banco de dados"""
        if name in self.known_faces:
            del self.known_faces[name]
            del self.face_embeddings[name]
            self.save_known_faces()
            print(f"{name} removido do banco de dados")
        else:
            print(f"{name} não encontrado no banco de dados")
    
    def list_known_faces(self):
        """Lista todas as pessoas conhecidas"""
        return list(self.known_faces.keys())
