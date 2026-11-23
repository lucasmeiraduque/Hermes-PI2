# 2. Requisitos do hardware

## Controlador

- **Raspberry Pi 5 — controlador principal (1 unidade).**
  - **Função:** executar o processamento principal, interpretar as leituras, processar imagens da câmera, comunicar-se com o aplicativo móvel e tomar decisões de navegação.
  - **Processador:** Broadcom BCM2712, quad-core Arm Cortex-A76 de 64 bits, a 2,4 GHz.
  - **Alimentação:** 5 Vcc, 5 A, por USB-C. A alimentação dos motores deve ser separada da alimentação da Raspberry Pi.

- **ESP32-D — controlador auxiliar/ponte de I/O (1 unidade).**
  - **Função:** concentrar a leitura do HC-SR04 e da célula de carga, além de gerar os sinais de controle dos drivers dos motores.

## Sensores

- **Raspberry Pi Camera Module (1 unidade).**
  - **Função:** capturar imagens para a Raspberry Pi, como indicado no diagrama.
  - **Interface:** MIPI CSI, conectada diretamente ao conector de câmera da Raspberry Pi 5.
  - **Requisito de compatibilidade:** deve ser compatível com Raspberry Pi 5 e entregar resolução adequada para navegação.

- **Sensor ultrassônico HC-SR04.**
  - **Função:** medir a distância até objetos para evitar colisões durante a navegação.
  - **Faixa nominal:** 2 cm a 400 cm.
  - **Interface:** pinos digitais `TRIG` e `ECHO`.
  - **Alimentação:** 5 Vcc.

- **Módulo GPS (1 unidade: modelo a definir).**
  - **Função:** fornecer posição geográfica e direção ao controlador principal.
  - **Interface requerida:** UART?
  - **Pendência:** definir modelo, constelações suportadas, precisão e tipo de antena.

- **Célula de carga (Capacidade pendente de confirmação).**
  - **Função:** medir a massa da carga transportada.
  - **Capacidade:** definir conforme a carga máxima.
  - **Pendência:** Definição da celula baseada na capacidade do compartimento de carga, modelo final no robo ainda não definido.

## Atuadores

- **Motores de passo NEMA 17 (4 unidades).**
  - **Função:** realizar a movimentação do equipamento.
  - **Tipo requerido:** motor de passo bipolar de quatro fios, compatível com o driver A4988.
  - **Interface de controle:** sinais `STEP` e `DIR` provenientes do ESP32 por meio do driver.
 

- **Drivers A4988 (4 unidades).**
  - **Função:** fornecer corrente controlada aos motores NEMA 17 a partir dos sinais de passo e direção do ESP32.

