# Hermes-PI2

## Visão geral

- Robô autônomo para transporte de pequenos objetos, controlado por uma Raspberry Pi 5, que utiliza visão computacional e GPS para navegação. Possuirá integração com um aplicativo móvel, permitindo solicitar entregas e acompanhar seu andamento.

## Projeto de hardware
- [Descrição do projeto de hardware](projeto_de_hardware/Descricao-projeto-hardware.md)

- [Requisitos de hardware](projeto_de_hardware/Requisitos-hardware.md)

- Diagrama em blocos do projeto de hardware:
![Diagrama em blocos do projeto de hardware](projeto_de_hardware/Diagrama-em-blocos_v1.png)

- Diagrama esquemático:
![Diagrama esquemático](projeto_de_hardware/Diagrama-esquematico_v1.png)

## Projeto de software

- [Primeira integração de navegação e visão](projeto_de_software/README.md):
  planejamento por grafo, segmentação de calçada/faixa/rampa e reprodução
  offline com GPS e fotos ou vídeos. Esta etapa registra decisões e não aciona
  os motores.
