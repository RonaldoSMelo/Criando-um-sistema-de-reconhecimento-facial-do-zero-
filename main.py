import cv2
import numpy as np
import time
from face_detector import FaceDetector
from face_recognizer import FaceRecognizer
import argparse

class FacialRecognitionSystem:
    """
    Sistema completo de reconhecimento facial integrando detecção e reconhecimento
    """
    
    def __init__(self, use_huggingface_detection=True):
        """
        Inicializa o sistema de reconhecimento facial
        
        Args:
            use_huggingface_detection (bool): Se deve usar detecção do Hugging Face
        """
        print("Inicializando sistema de reconhecimento facial...")
        
        # Inicializa detector e reconhecedor
        self.face_detector = FaceDetector()
        self.face_recognizer = FaceRecognizer()
        
        self.use_huggingface_detection = use_huggingface_detection
        
        # Configurações da câmera
        self.cap = None
        self.frame_width = 640
        self.frame_height = 480
        
        # Estatísticas
        self.fps_counter = 0
        self.fps_start_time = time.time()
        self.fps = 0
        
        print("Sistema inicializado com sucesso!")
        print(f"Pessoas conhecidas: {self.face_recognizer.get_known_faces_count()}")
    
    def start_camera(self, camera_id=0):
        """
        Inicia a câmera
        
        Args:
            camera_id (int): ID da câmera
        """
        self.cap = cv2.VideoCapture(camera_id)
        
        if not self.cap.isOpened():
            print("Erro: Não foi possível abrir a câmera")
            return False
        
        # Configura resolução
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.frame_width)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.frame_height)
        
        print("Câmera iniciada com sucesso!")
        return True
    
    def process_frame(self, frame):
        """
        Processa um frame para detecção e reconhecimento
        
        Args:
            frame: Frame da câmera
            
        Returns:
            numpy.ndarray: Frame processado com resultados
        """
        # Detecta faces
        if self.use_huggingface_detection:
            faces = self.face_detector.detect_faces(frame)
        else:
            faces = self.face_detector.detect_faces_opencv(frame)
        
        # Processa cada face detectada
        for face in faces:
            x1, y1, x2, y2 = face['bbox']
            
            # Extrai a região da face
            face_region = frame[y1:y2, x1:x2]
            
            if face_region.size > 0:
                # Reconhece a face
                name, confidence = self.face_recognizer.recognize_face(face_region)
                
                # Define cor e texto baseado no reconhecimento
                if name:
                    color = (0, 255, 0)  # Verde para face reconhecida
                    text = f"{name} ({confidence:.2f})"
                else:
                    color = (0, 0, 255)  # Vermelho para face não reconhecida
                    text = f"Desconhecido ({confidence:.2f})"
                
                # Desenha bounding box
                cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
                
                # Adiciona texto
                cv2.putText(frame, text, (x1, y1-10), 
                           cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)
        
        return frame
    
    def add_face_interactive(self):
        """
        Interface interativa para adicionar novas faces
        """
        print("\n=== Adicionar Nova Face ===")
        name = input("Digite o nome da pessoa: ").strip()
        
        if not name:
            print("Nome inválido!")
            return
        
        print(f"Posicione a face de {name} na câmera e pressione 'a' para capturar")
        print("Pressione 'q' para cancelar")
        
        while True:
            ret, frame = self.cap.read()
            if not ret:
                continue
            
            # Mostra frame com instruções
            cv2.putText(frame, f"Posicione a face de {name}", (10, 30), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
            cv2.putText(frame, "Pressione 'a' para capturar, 'q' para cancelar", (10, 60), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 2)
            
            cv2.imshow('Adicionar Face', frame)
            
            key = cv2.waitKey(1) & 0xFF
            
            if key == ord('a'):
                # Detecta faces no frame
                if self.use_huggingface_detection:
                    faces = self.face_detector.detect_faces(frame)
                else:
                    faces = self.face_detector.detect_faces_opencv(frame)
                
                if faces:
                    # Usa a primeira face detectada
                    x1, y1, x2, y2 = faces[0]['bbox']
                    face_region = frame[y1:y2, x1:x2]
                    
                    # Adiciona ao banco de dados
                    self.face_recognizer.add_face(name, face_region)
                    print(f"Face de {name} adicionada com sucesso!")
                    break
                else:
                    print("Nenhuma face detectada! Tente novamente.")
            
            elif key == ord('q'):
                print("Operação cancelada!")
                break
        
        cv2.destroyWindow('Adicionar Face')
    
    def run(self):
        """
        Executa o sistema principal de reconhecimento facial
        """
        if not self.start_camera():
            return
        
        print("\n=== Sistema de Reconhecimento Facial ===")
        print("Controles:")
        print("  'a' - Adicionar nova face")
        print("  'd' - Listar faces conhecidas")
        print("  'r' - Remover face")
        print("  'q' - Sair")
        print("  'h' - Alternar entre detecção Hugging Face/OpenCV")
        
        while True:
            ret, frame = self.cap.read()
            if not ret:
                print("Erro ao ler frame da câmera")
                break
            
            # Processa o frame
            processed_frame = self.process_frame(frame)
            
            # Adiciona informações na tela
            self.add_overlay_info(processed_frame)
            
            # Mostra o frame
            cv2.imshow('Reconhecimento Facial', processed_frame)
            
            # Processa teclas
            key = cv2.waitKey(1) & 0xFF
            
            if key == ord('q'):
                break
            elif key == ord('a'):
                self.add_face_interactive()
            elif key == ord('d'):
                self.list_known_faces()
            elif key == ord('r'):
                self.remove_face_interactive()
            elif key == ord('h'):
                self.toggle_detection_method()
        
        self.cleanup()
    
    def add_overlay_info(self, frame):
        """
        Adiciona informações sobrepostas no frame
        
        Args:
            frame: Frame para adicionar informações
        """
        # Calcula FPS
        self.fps_counter += 1
        if time.time() - self.fps_start_time >= 1.0:
            self.fps = self.fps_counter
            self.fps_counter = 0
            self.fps_start_time = time.time()
        
        # Adiciona informações na tela
        cv2.putText(frame, f"FPS: {self.fps}", (10, 30), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        
        method = "Hugging Face" if self.use_huggingface_detection else "OpenCV"
        cv2.putText(frame, f"Detecção: {method}", (10, 60), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        
        known_count = self.face_recognizer.get_known_faces_count()
        cv2.putText(frame, f"Pessoas conhecidas: {known_count}", (10, 90), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
    
    def list_known_faces(self):
        """Lista todas as faces conhecidas"""
        faces = self.face_recognizer.list_known_faces()
        if faces:
            print("\n=== Pessoas Conhecidas ===")
            for i, name in enumerate(faces, 1):
                print(f"{i}. {name}")
        else:
            print("\nNenhuma pessoa conhecida no banco de dados.")
    
    def remove_face_interactive(self):
        """Interface interativa para remover faces"""
        faces = self.face_recognizer.list_known_faces()
        
        if not faces:
            print("Nenhuma pessoa conhecida para remover!")
            return
        
        print("\n=== Remover Face ===")
        for i, name in enumerate(faces, 1):
            print(f"{i}. {name}")
        
        try:
            choice = int(input("Escolha o número da pessoa a remover: ")) - 1
            if 0 <= choice < len(faces):
                name = faces[choice]
                confirm = input(f"Tem certeza que deseja remover {name}? (s/n): ").lower()
                if confirm == 's':
                    self.face_recognizer.remove_face(name)
            else:
                print("Escolha inválida!")
        except ValueError:
            print("Entrada inválida!")
    
    def toggle_detection_method(self):
        """Alterna entre métodos de detecção"""
        self.use_huggingface_detection = not self.use_huggingface_detection
        method = "Hugging Face" if self.use_huggingface_detection else "OpenCV"
        print(f"Método de detecção alterado para: {method}")
    
    def cleanup(self):
        """Limpa recursos"""
        if self.cap:
            self.cap.release()
        cv2.destroyAllWindows()
        print("\nSistema encerrado.")

def main():
    """Função principal"""
    parser = argparse.ArgumentParser(description='Sistema de Reconhecimento Facial')
    parser.add_argument('--no-huggingface', action='store_true', 
                       help='Usar apenas OpenCV para detecção')
    
    args = parser.parse_args()
    
    # Cria e executa o sistema
    system = FacialRecognitionSystem(use_huggingface_detection=not args.no_huggingface)
    
    try:
        system.run()
    except KeyboardInterrupt:
        print("\nInterrompido pelo usuário")
        system.cleanup()
    except Exception as e:
        print(f"Erro: {e}")
        system.cleanup()

if __name__ == "__main__":
    main()
