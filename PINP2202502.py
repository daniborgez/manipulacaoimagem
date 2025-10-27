import cv2
import numpy as np

# --- Constantes e Máscaras Definidas no Projeto ---

# Máscaras para Sobel (Baseado nas opções fornecidas, usaremos uma combinação)
# Estas são as máscaras para derivadas Gx e Gy.
# Para detecção de bordas, o Sobel geralmente combina os resultados de Gx e Gy.
SOBEL_X = np.array([
    [1, 2, 1],
    [0, 0, 0],
    [-1, -2, -1]
], dtype=np.float32)

SOBEL_Y = np.array([
    [-1, 0, 1],
    [-2, 0, 2],
    [-1, 0, 1],
], dtype=np.float32)

# Máscara para Blur (Média 3x3)
BLUR_MASK = np.ones((3, 3), np.float32) / 9.0

# Máscara de Sharpening (Exemplo comum, usando 9 no centro)
SHARPENING_MASK = np.array([
    [ 0, -1,  0],
    [-1,  5, -1],
    [ 0, -1,  0]
], dtype=np.float32)


# --- Funções de Processamento ---

def limitar_pixel(imagem):
    """Limita o valor de cada pixel entre 0 e 255 e garante o tipo uint8."""
    # Usa np.clip para limitar os valores
    imagem_clip = np.clip(imagem, 0, 255)
    # Converte de volta para o tipo de dado inteiro de 8 bits (0-255)
    return imagem_clip.astype(np.uint8)

def converter_para_tons_de_cinza(imagem_colorida):
    """Converte a imagem colorida (BGR) para tons de cinza."""
    # OpenCV lê imagens em formato BGR.
    # cv2.cvtColor é a forma mais recomendada e otimizada.
    return cv2.cvtColor(imagem_colorida, cv2.COLOR_BGR2GRAY)

def aplicar_blur(imagem_cinza):
    """Aplica o filtro blur (média) usando a máscara definida."""
    # cv2.filter2D aplica a convolução com o kernel (máscara)
    # O -1 no segundo argumento indica que a profundidade do canal de saída será a mesma da entrada.
    return cv2.filter2D(imagem_cinza, -1, BLUR_MASK)

def aplicar_sobel_bordas(imagem_cinza):
    """Aplica o filtro de detecção de bordas usando máscaras Sobel."""
    
    # 1. Aplica a convolução com as máscaras Gx e Gy
    grad_x = cv2.filter2D(imagem_cinza, cv2.CV_32F, SOBEL_X)
    grad_y = cv2.filter2D(imagem_cinza, cv2.CV_32F, SOBEL_Y)
    
    # 2. Combina os gradientes (Magnitude euclidiana ou Magnitude L1)
    # Usando Magnitude L1 para simplicidade, como sugerido: somar os resultados.
    # Se for para "clareamento", pode ser a soma absoluta ou a magnitude. Vamos somar os valores absolutos:
    abs_grad_x = np.abs(grad_x)
    abs_grad_y = np.abs(grad_y)
    
    # Combinação L1 (Soma das magnitudes)
    bordas_float = abs_grad_x + abs_grad_y
    
    # 3. Limita e converte para o formato final
    return limitar_pixel(bordas_float)

def aplicar_unsharp(imagem_original_cinza, imagem_blur):
    """Aplica o filtro unsharp: Imagem Original - Imagem Blur."""
    # Certifica-se que a imagem original está em float para a subtração
    original_float = imagem_original_cinza.astype(np.float32)
    
    # Unsharp Masking = Original - Blur
    unsharp = original_float - imagem_blur
    
    # Limita e retorna
    return limitar_pixel(unsharp)

def aplicar_sharpening(imagem_unsharp, imagem_original_cinza):
    """Aplica o filtro sharpening: Imagem Unsharp + Imagem Original."""
    
    # Sharpening = Unsharp + Original (Usando a regra fornecida)
    sharpened = imagem_unsharp.astype(np.float32) + imagem_original_cinza.astype(np.float32)
    
    # Limita e retorna
    return limitar_pixel(sharpened)

def aplicar_custom_sharpening(imagem_cinza):
    """Aplica um filtro de nitidez direto (usando a máscara SHARPENING_MASK)."""
    # Este é um filtro de nitidez comum, diferente do calculado via 'unsharp'
    return cv2.filter2D(imagem_cinza, -1, SHARPENING_MASK)


# --- Função Principal de Execução ---

def processar_imagem(caminho_entrada, caminho_saida_prefixo):
    # 1. Carregar a imagem (lê como BGR)
    img_original_colorida = cv2.imread(caminho_entrada)
    
    if img_original_colorida is None:
        print(f"ERRO: Não foi possível carregar a imagem em '{caminho_entrada}'. Verifique o caminho.")
        return

    # 2. Converter para tons de cinza (para filtros que operam em 1 canal)
    img_cinza = converter_para_tons_de_cinza(img_original_colorida)
    
    # Para os filtros unsharp e sharpening, precisamos da imagem blurizada E da imagem cinza original
    img_blur = aplicar_blur(img_cinza)
    
    # --- Aplicação dos 5+ Filtros ---
    
    # Filtro 1: Tons de Cinza
    cv2.imwrite(f"{caminho_saida_prefixo}_Cinza.jpg", img_cinza)
    print(f"Filtro 1 (Tons de Cinza) salvo.")
    
    # Filtro 2: Blur
    img_final_blur = limitar_pixel(img_blur) # A saída do filter2D já está em float32, precisa limitar
    cv2.imwrite(f"{caminho_saida_prefixo}_Blur.jpg", img_final_blur)
    print(f"Filtro 2 (Blur) salvo.")
    
    # Filtro 3: Bordas (Sobel Combinado)
    img_bordas = aplicar_sobel_bordas(img_cinza)
    cv2.imwrite(f"{caminho_saida_prefixo}_Bordas_Sobel.jpg", img_bordas)
    print(f"Filtro 3 (Bordas Sobel) salvo.")
    
    # Filtro 4: Unsharp Masking
    img_unsharp = aplicar_unsharp(img_cinza, img_blur)
    cv2.imwrite(f"{caminho_saida_prefixo}_Unsharp.jpg", img_unsharp)
    print(f"Filtro 4 (Unsharp) salvo.")
    
    # Filtro 5: Sharpening (via Unsharp + Original)
    img_sharpened_1 = aplicar_sharpening(img_unsharp, img_cinza)
    cv2.imwrite(f"{caminho_saida_prefixo}_Sharpening_Metodo1.jpg", img_sharpened_1)
    print(f"Filtro 5 (Sharpening via Unsharp) salvo.")

    # Filtro 6: Sharpening (Direto com máscara, para ter mais um)
    img_sharpened_2 = aplicar_custom_sharpening(img_cinza)
    cv2.imwrite(f"{caminho_saida_prefixo}_Sharpening_Metodo2.jpg", img_sharpened_2)
    print(f"Filtro 6 (Sharpening Direto) salvo.")
    
    # Opcional: Mostrar as imagens (apenas para testes em ambiente desktop)
    # cv2.imshow("Original Colorida", img_original_colorida)
    # cv2.imshow("Bordas Sobel", img_bordas)
    # cv2.waitKey(0)
    # cv2.destroyAllWindows()

# --- EXECUÇÃO ---
if __name__ == "__main__":
    NOME_ARQUIVO_ENTRADA = 'paisagem.jpg' # MUDAR AQUI
    PREFIXO_SAIDA = 'resultado_filtro' 
    
    # Certifique-se de que 'sua_imagem_de_entrada.jpg' está na mesma pasta que o script!
    processar_imagem(NOME_ARQUIVO_ENTRADA, PREFIXO_SAIDA)