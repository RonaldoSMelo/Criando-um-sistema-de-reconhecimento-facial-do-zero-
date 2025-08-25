#!/usr/bin/env python3
"""
Script de demonstração do sistema de reconhecimento facial
"""

import cv2
import numpy as np
import time
from face_detector import FaceDetector
from face_recognizer import FaceRecognizer
from utils import create_sample_faces, create_face_database_summary

def demo_detection_only():
    """
    Demonstra apenas a detecção de faces
    """
    print("=== DEMO: Detecção de Faces ===")
    
    # Inicializa detector
    detector = FaceDetector()
    
    # Inicia câmera
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("Erro: Não foi possível abrir a câmera")
        return
    
    print("Câmera iniciada! Pressione 'q' para sair")
    print("Pressione 'h' para alternar entre métodos de detecção")
    
    use_huggingface = True
    
    while True:
        ret, frame = cap.read()
        if not ret:
            continue
        
        # Detecta faces
        if use_huggingface:
            faces = detector.detect_faces(frame)
            method_text = "Hugging Face"
        else:
            faces = detector.detect_faces_opencv(frame)
            method_text = "OpenCV"
        
        # Desenha resultados
        result_frame = detector.draw_faces(frame, faces)
        
        # Adiciona informações na tela
        cv2.putText(result_frame, f"Metodo: {method_text}", (10, 30), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        cv2.putText(result_frame, f"Faces detectadas: {len(faces)}", (10, 60), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        
        cv2.imshow('Demo - Detecção de Faces', result_frame)
        
        key = cv2.waitKey(1) & 0xFF
        if key == ord('q'):
            break
        elif key == ord('h'):
            use_huggingface = not use_huggingface
            print(f"Método alterado para: {method_text}")
    
    cap.release()
    cv2.destroyAllWindows()

def demo_recognition():
    """
    Demonstra o reconhecimento facial completo
    """
    print("=== DEMO: Reconhecimento Facial ===")
    
    # Verifica se há faces conhecidas
    recognizer = FaceRecognizer()
    if recognizer.get_known_faces_count() == 0:
        print("Nenhuma face conhecida no sistema!")
        print("Execute primeiro o treinamento de faces")
        return
    
    # Inicializa detector
    detector = FaceDetector()
    
    # Inicia câmera
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("Erro: Não foi possível abrir a câmera")
        return
    
    print("Câmera iniciada! Pressione 'q' para sair")
    print(f"Pessoas conhecidas: {recognizer.get_known_faces_count()}")
    
    while True:
        ret, frame = cap.read()
        if not ret:
            continue
        
        # Detecta faces
        faces = detector.detect_faces(frame)
        
        # Processa cada face
        for face in faces:
            x1, y1, x2, y2 = face['bbox']
            
            # Extrai região da face
            face_region = frame[y1:y2, x1:x2]
            
            if face_region.size > 0:
                # Reconhece a face
                name, confidence = recognizer.recognize_face(face_region)
                
                # Define cor e texto
                if name:
                    color = (0, 255, 0)  # Verde
                    text = f"{name} ({confidence:.2f})"
                else:
                    color = (0, 0, 255)  # Vermelho
                    text = f"Desconhecido ({confidence:.2f})"
                
                # Desenha bounding box
                cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
                cv2.putText(frame, text, (x1, y1-10), 
                           cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)
        
        # Adiciona informações na tela
        cv2.putText(frame, f"Faces detectadas: {len(faces)}", (10, 30), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        
        cv2.imshow('Demo - Reconhecimento Facial', frame)
        
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break
    
    cap.release()
    cv2.destroyAllWindows()

def demo_face_analysis():
    """
    Demonstra análise detalhada de faces
    """
    print("=== DEMO: Análise de Faces ===")
    
    # Inicializa componentes
    detector = FaceDetector()
    recognizer = FaceRecognizer()
    
    # Inicia câmera
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("Erro: Não foi possível abrir a câmera")
        return
    
    print("Câmera iniciada! Pressione 'q' para sair")
    print("Pressione 'a' para analisar frame atual")
    
    while True:
        ret, frame = cap.read()
        if not ret:
            continue
        
        # Mostra frame original
        cv2.imshow('Frame Original', frame)
        
        key = cv2.waitKey(1) & 0xFF
        if key == ord('q'):
            break
        elif key == ord('a'):
            # Analisa frame atual
            print("\n--- Análise do Frame ---")
            
            # Detecta faces
            faces = detector.detect_faces(frame)
            print(f"Faces detectadas: {len(faces)}")
            
            for i, face in enumerate(faces):
                print(f"\nFace {i+1}:")
                print(f"  Bounding Box: {face['bbox']}")
                print(f"  Confiança: {face['confidence']:.3f}")
                
                # Extrai região da face
                x1, y1, x2, y2 = face['bbox']
                face_region = frame[y1:y2, x1:x2]
                
                if face_region.size > 0:
                    # Reconhece face
                    name, confidence = recognizer.recognize_face(face_region)
                    
                    if name:
                        print(f"  ✓ Reconhecida como: {name}")
                        print(f"  ✓ Confiança: {confidence:.3f}")
                    else:
                        print(f"  ✗ Não reconhecida")
                        print(f"  ✗ Melhor similaridade: {confidence:.3f}")
                    
                    # Mostra face extraída
                    cv2.imshow(f'Face {i+1}', face_region)
                else:
                    print(f"  ✗ Região de face inválida")
            
            print("--- Fim da Análise ---\n")
    
    cap.release()
    cv2.destroyAllWindows()

def main():
    """
    Menu principal da demonstração
    """
    print("=== SISTEMA DE RECONHECIMENTO FACIAL ===")
    print("Demonstrações disponíveis:")
    print("1. Detecção de faces apenas")
    print("2. Reconhecimento facial completo")
    print("3. Análise detalhada de faces")
    print("4. Criar estrutura de diretórios de exemplo")
    print("5. Mostrar resumo do banco de dados")
    print("6. Sair")
    
    while True:
        try:
            choice = input("\nEscolha uma opção (1-6): ").strip()
            
            if choice == '1':
                demo_detection_only()
            elif choice == '2':
                demo_recognition()
            elif choice == '3':
                demo_face_analysis()
            elif choice == '4':
                create_sample_faces()
            elif choice == '5':
                create_face_database_summary()
            elif choice == '6':
                print("Saindo...")
                break
            else:
                print("Opção inválida! Escolha de 1 a 6.")
                
        except KeyboardInterrupt:
            print("\nInterrompido pelo usuário")
            break
        except Exception as e:
            print(f"Erro: {e}")

if __name__ == "__main__":
    main()
