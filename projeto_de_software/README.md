# Primeira integração de navegação e visão

Protótipo offline da rota no campus com o segmentador de superfícies treinado
com fotos do local. A saída é uma decisão registrada em JSON Lines; `GUIAR`
representa uma sugestão visual de trajetória, **não aciona motores**.

## Conteúdo

- `hermes_nav/`, `dados/hermes_grafo.json` e `rota.py`: planejador A*/Dijkstra,
  coordenadas GPS, bloqueio de arestas e replanejamento, trazidos do Hermes-Nav.
- `models/surface_yolo11s_joao_balanced.pt`: YOLO11s-seg de quatro classes,
  trazido de `feat/modelo-superficies-joao` do repositório de visão.
  SHA-256: `85ca619887f835eedf7d85dacf5a3fc512efee881cc861545a7c562a8bc89d2d`.
- `models/hermes_obstaculos.pt` e `models/yolo11m-seg.pt`: pesos do Hermes e
  COCO para objetos agrupados como obstáculo, oriundos do commit `c89b1ef` de
  `hermes-visao-comp`. SHA-256, respectivamente:
  `8407c04876fdf91f2eafd17bee8a64f6ec657efec065dedbf2af18898b3d2902` e
  `eb9a06f63e2206c35d68d839b08c362429ebecf933ad54c1ad68b2fd001c17cf`.
- `hermes_obstaculos.py`: detecta objetos do Hermes e do COCO, agrupando pessoas,
  veículos e as demais classes selecionadas em obstáculos. Registra fonte,
  classe original, confiança, caixa e, quando disponível, contorno.
- `hermes_visao.py`: inferência de quadros BGR em memória, máscara 0=desconhecido,
  1=calçada, 2=via, 3=faixa, 4=rampa. Instâncias sobrepostas são atribuídas à
  de maior confiança. A sugestão horizontal (`alvo_x`, 0–1) busca uma região
  transitável conectada à parte inferior do quadro e com boa distância visual
  das bordas.
- `coordenador.py`: associa o GPS à aresta atual, compara posição e quadro pelo
  horário, acompanha nós da rota e decide `GUIAR`, `PARAR`, `CONFIRMAR_NO`,
  `REPLANEJAR` ou `CONCLUIDO`.
- `replay.py`: executa uma foto ou quadros de vídeo amostrados nos instantes de
  um CSV GPS, imprimindo uma decisão por quadro.
- `preview.py`: mostra um vídeo local em velocidade normal com máscaras
  coloridas atualizadas em paralelo; abre pausado para inspecionar o primeiro
  quadro. Usa GPS simulado informado na linha de comando.
- `rota_preview.py`: replay visual de uma rota completa. Recebe origem e
  destino, procura vídeos no formato `origem-destino.mp4`, mostra o grafo no
  canto da tela, instrui o giro para o próximo vértice e confirma cada chegada.
  Arestas sem vídeo aguardam `distância / velocidade` e mostram que o robô está
  em movimento sem vídeo.

## Regras da primeira versão

As 41 arestas do grafo representam passagens transitáveis; o tipo individual
de cada aresta ainda não foi registrado. Até esse levantamento, o planejador
carrega `sidewalk`, `crosswalk` e `ramp` como superfícies permitidas para cada
aresta. `road` e área desconhecida nunca entram na sugestão visual.

A tolerância inicial de 15 m do código original foi alterada para **1,5 m**.
O coordenador usa também 1,5 m para considerar a chegada ao próximo nó, com
duas amostras GPS consecutivas e precisão informada de até 1,5 m. Para associar
a posição à aresta da rota, usa margem = `1,5 m + precisão GPS informada + 1 m`
de reserva provisória para erro do mapa. Se a precisão informada exceder 8 m,
ou a posição cair fora dessa margem, a decisão é `PARAR`. Os parâmetros são
provisórios e precisam ser medidos no campus com o receptor escolhido.

O nó 1 e o nó 23 ficam separados por aproximadamente 0,98 m. Arestas de até
3 m exigem `confirmar_no(id)` antes de avançar, pois a janela de 1,5 m dos nós
pode se sobrepor. Nós de faixa e nós que têm `referencia` também exigem
confirmação. No grafo
atual, nenhuma referência visual foi preenchida. Três observações externas
consecutivas de bloqueio param o trecho e tentam replanejar. As detecções de
obstáculos são exibidas e registradas, mas **ainda não alimentam automaticamente**
a entrada `bloqueio`, a decisão do coordenador ou a linha de centralidade.

Não há calibração câmera–solo ou estimativa de largura livre em metros. Por
isso, `alvo_x` não é comando de direção e não certifica espaço para o robô.
Não há controle de motores, avaliação de distância ou risco dos obstáculos,
detecção de tráfego na faixa nem validação suficiente da classe rampa. O
resultado é para análise offline e não deve iniciar travessia autônoma.

## Executar no computador

Na pasta `projeto_de_software`:

```powershell
py -3.12 -m venv .venv312
.\.venv312\Scripts\python.exe -m pip install -r requirements.txt
.\.venv312\Scripts\python.exe -m unittest discover -s tests -v
.\.venv312\Scripts\python.exe rota.py 1 28
.\.venv312\Scripts\python.exe replay.py --image C:\caminho\foto.jpg `
  --lat -19.85845688 --lon -43.91843626 --precisao 1 --destino 28 --device cpu
```

Por padrão, `preview.py`, `rota_preview.py`, `replay.py` e `ao_vivo.py` usam
João + obstáculos; acrescente `--somente-superficies` para comparar com o João
original. É uma combinação de três checkpoints, não um checkpoint treinado de
cinco classes. A máscara João não é alterada por obstáculos: eles são exibidos
por cima. As classes de obstáculo são uma lista fechada e a supressão de caixas
com IoU ≥ 0,65 pode ocultar objetos sobrepostos. A ausência de detecção não
comprova caminho livre. A combinação aumenta o consumo de memória e pode
atualizar as detecções mais lentamente que o vídeo.

Vídeo com posição amostrada nos mesmos instantes (CSV com colunas
`timestamp_s,lat,lon,precisao_m`):

```powershell
.\.venv312\Scripts\python.exe replay.py --video C:\caminho\percurso.mp4 `
  --gps-csv C:\caminho\gps.csv --destino 28 --device cpu `
  --output results\decisoes.jsonl
```

Na máquina com CUDA, `--device 0` usa a GPU se o PyTorch instalado a suportar.
O teste em vídeo desta entrega usou uma posição GPS fictícia em um único
instante para conferir leitura, inferência e saída; não é uma avaliação de
localização do percurso. O desempenho na Raspberry Pi 5 ainda será medido.

Para inspecionar visualmente um vídeo no computador:

```powershell
.\.venv312\Scripts\python.exe preview.py --video C:\caminho\percurso.mp4 `
  --lat -19.85845688 --lon -43.91843626 --precisao 1 `
  --destino 28 --device 0
```

Teclas: **espaço** reproduz/pausa, **A/D** volta/avança cinco segundos,
**Q** fecha. A barra superior identifica o GPS simulado. Se a inferência
atrasar mais de 0,75 s do vídeo, as máscaras antigas são ocultadas. As cores
são verde (calçada), azul (via), amarelo (faixa) e roxo (rampa). O áudio não é
reproduzido nesse visualizador.

### Replay por arestas

Os vídeos podem ficar em qualquer pasta, desde que o nome seja exatamente a
aresta, por exemplo `1-2.mp4`, `2-3.mp4` e `10-11.mp4`. Para reproduzir a rota
do nó 1 ao nó 11:

```powershell
.\.venv312\Scripts\python.exe rota_preview.py `
  --origem 1 --destino 11 `
  --videos-dir "C:\caminho\para\teste local\luis" `
  --device 0
```

O mapa mostra a rota em verde, o nó atual em amarelo e o próximo em laranja.
A tecla **espaço** pausa/continua e **Q** encerra. `--velocidade-mps` controla
apenas a espera dos trechos sem vídeo (padrão: 1 m/s). A reprodução respeita o
FPS do arquivo; a inferência é assíncrona para não travar o vídeo.

### Câmera externa e GPS real

Esta branch adiciona uma entrada ao vivo. Instale `pyserial` pelo
`requirements.txt`, conecte uma câmera USB e um GPS com saída NMEA (GGA/RMC),
e confira a porta serial no sistema operacional. Exemplo no Windows:

```powershell
.\.venv312\Scripts\python.exe ao_vivo.py `
  --camera 0 `
  --gps-port COM3 `
  --gps-baudrate 9600 `
  --origem 1 --destino 11 `
  --device 0 `
  --output results\ao_vivo.jsonl
```

`--camera` aceita `0`, `1`, um caminho de vídeo ou uma URL RTSP. `--width` e
`--height` podem solicitar a resolução da câmera. Sem fix, ou com fix antigo
ou impreciso, o coordenador mantém a decisão de segurança (`PARAR`) e a
interface informa o motivo. A tecla **C** confirma manualmente um vértice
quando a decisão for `CONFIRMAR_NO`; **Q** encerra.

O programa usa `time.monotonic()` para sincronizar quadro, inferência e fix
GPS. O arquivo JSONL registra posição, precisão, aresta e decisão para
auditoria. Nenhuma decisão é enviada a motores ou atuadores nesta branch.

## Próximas medições de campo

Classificar cada aresta por superfície real, preencher referências visuais e
revisar o grafo em campo. Coletar GPS sincronizado aos vídeos e medir erro,
atraso da câmera, taxa de inferência no Pi e largura real das passagens. A
calibração da câmera, avaliação de obstáculos e uma camada de segurança devem
preceder qualquer conexão com os motores.
