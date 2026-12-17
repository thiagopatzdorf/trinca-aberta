# Trinca Aberta

<!-- resumo -->
Detecção e medida de trincas por câmera, de código aberto: a câmera (CFTV, celular, drone) manda a foto, o modelo
aberto (RF-DETR-Seg, Apache 2.0, rodando em ONNX sem PyTorch) marca a trinca pixel a pixel, as regras medem
comprimento e largura, e a série de cada câmera avisa quando a trinca cresce. API REST, MCP e página de demonstração.

**No ar desde 17/12/2026:** https://trinca.genesisinnovation.io (página, `POST /api/analisar`, MCP em `/mcp`,
OpenAPI em `/openapi.json`). Modelo nano da release v0.1.0 do espelho público `thiagopatzdorf/trinca-aberta`, conferido
por sha256 na partida. Medido de fora no dia: 5 de 6 fotos do teste com trinca achada, ~3 s por foto com 2 núcleos.
Pod no namespace `sistemas` com volume de 1 Gi (a cota `padrao` estava em 34/35 Gi).

Espelho público do app `apps/sistemas/trinca-aberta` do monorepo da Genesis. Código e pesos sob Apache 2.0 (`LICENSE`). O modelo pronto (ONNX do nano, com a prova de paridade e as métricas) está na aba **Releases**: aponte `TRINCA_MODELO_URL` para o arquivo e `TRINCA_MODELO_SHA256` para o hash publicado lá.

## Peças

| peça | o que faz |
|---|---|
| `trinca/medida.py` | regras puras: máscara → comprimento (esqueleto, diagonal vale √2), largura média, classe pela abertura em mm; `comparar` decide o alerta (≥ 10% **e** ≥ 8 px, trinca nova, mudança de classe) |
| `trinca/onnx_modelo.py` | o modelo em onnxruntime + numpy, reproduzindo o `predict()` do rfdetr 1.13 (bilinear de meio pixel sem antialias, ImageNet, sigmoide por classe, máscara em logit redimensionada e cortada em 0) |
| `app.py` | serviço: cada operação uma vez em `OPS` → REST, MCP e `/openapi.json`; `analisar_foto` é aberta (30 fotos/h por IP), o resto pede chave |
| `banco.py` | SQLite em `DATA_DIR`: chaves (só o hash), câmeras por conta, leituras com miniatura de 640 px e máscara |
| `pagina.html` | a página: envie uma foto, veja a trinca marcada e medida |
| `treino/` | `rodar.sh` (prepara a GPU da Vast e treina os tamanhos pedidos), `treinar.py` (treina e mede no teste), `exportar.py` (ONNX + prova de paridade com o PyTorch) |

## Rodar

    pip install -r requirements.txt
    DATA_DIR=./data TRINCA_MODELO=<modelo.onnx> python3 app.py         # http://localhost:8080
    python3 app.py chave criar obra-x --escopo escrita --saida chave.txt  # a chave vai para o arquivo, nunca para a tela
    python3 -m pytest -q tests                                          # 27 testes, modelo falso: não precisa do ONNX

Operação nova = uma entrada em `OPS` (vira REST, MCP e OpenAPI; `test_mcp_lista_as_mesmas_operacoes_do_openapi_e_chama` cobra).

## Na sua GPU da Vast, sem intermediário

Muitas câmeras ou foto grande pedem GPU. A Trinca sobe numa GPU alugada na Vast **com a chave da Vast do próprio
cliente**: ele paga a Vast direto, ao preço dela, e nós não ficamos no meio.

    export VAST_API_KEY=...                       # a chave da SUA conta da Vast (não é impressa)
    python3 app.py vast ofertas --cameras 10      # as GPUs mais baratas que servem, com US$/dia e US$/câmera/dia
    python3 app.py vast subir --chave-saida trinca.chave [--teto-hora 0.10]
    python3 app.py vast estado <instância>        # endereço http://ip:porta quando a porta abrir
    python3 app.py vast apagar <instância>        # devolve a máquina; a cobrança para

A máquina roda uma imagem pública da NVIDIA (`trinca/vast.py`, `IMAGEM`), baixa este código do repo público numa tag e o
modelo da release conferido pelo sha256, e liga a GPU com `TRINCA_DISPOSITIVO=gpu`: se a placa não aparecer, o `/health`
mostra o erro em vez de rodar calado na CPU pelo preço da GPU.
A chave das câmeras nasce na máquina do cliente, num arquivo 0600; para a Vast vai só o sha256 dela (`TRINCA_CHAVE_HASH`).
O filtro de GPU (8 GB, CUDA 13, Turing ou mais nova, porta direta, confiabilidade ≥ 0,98) fica em `FILTRO`.

Medido em 17/12/2026, com este comando e a conta da Vast da casa no papel de cliente:
- GTX 1080 com imagem CUDA 12.6: subiu, mas caiu calada na CPU (`libcublasLt.so.13`); daí o CUDA 13, o filtro Turing+ e o `gpu`.
- Uma RTX 3060 na Polônia travou baixando a imagem por 15 min: apagada, e a seguinte subiu. Oferta que some entre a
  busca e o aluguel passa para a próxima.
- RTX 3060 em Quebec, US$ 0,0556/h (US$ 1,33/dia): `running` em ~1 min, modelo na GPU (`CUDAExecutionProvider`) ~1 min
  depois. Nas mesmas 8 fotos do teste, ida e volta de São Paulo: 0,32 a 0,34 s por foto na GPU (a 1ª, 12,9 s, aquece o
  CUDA) contra 1,4 a 2,0 s no pod de CPU do cluster, com as mesmas detecções. Instância apagada ao fim.

## Câmera em 3 chamadas

    POST /api/cameras                {"nome": "Garagem, pilar 3", "mm_por_px": 0.2, "webhook": "https://..."}
    POST /api/cameras/<id>/fotos     {"foto": "<base64>"}        → medida, alerta, motivos
    GET  /api/cameras/<id>/serie                                  → a série, da mais antiga à mais nova

`mm_por_px` vem de um marcador de tamanho conhecido na parede; sem ele a medida fica em px e o alerta é por
crescimento relativo. O webhook só aceita `https://` e nunca chama IP privado (conferido na hora do envio).

## Treino e números

Base: crack-seg (Roboflow "crack-bphdr", University 2022; 3.717 treino, 200 validação, 112 teste; marcada Public
Domain Mark 1.0 na página da Ultralytics; zip com sha256 em `treino/data.yaml`). A página da Roboflow recusou a
leitura automática (403): a licença foi conferida só pela Ultralytics.

    bash treino/rodar.sh /root/trab "nano:40 small:40 medium:40 large:35:4 xlarge:30:4"
    python treino/exportar.py --dados /root/trab/dados --saida /root/trab/saida --tamanho small

Fichas das máquinas em `apps/factory/config/vast-fichas/trinca-*.json`. Os resultados medidos ficam na tabela
abaixo, gerada do `metricas.json` de cada tamanho.

<!-- medidas -->
Rodada de 2026-12-11, base crack-seg, 112 imagens de teste, medida por pixel no limiar 0,5. Fonte: `treino/resultados/2026-12-11/`.

| tamanho | épocas | F1 | IoU | precisão | revocação | imagens/s GPU | imagens/s CPU (4 threads) | peso |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| nano | 40 | 0,762 | 0,616 | 0,781 | 0,745 | 54,2 (A100-SXM4) | 1,75 | 133 MB |
| small | 40 | 0,759 | 0,611 | 0,782 | 0,736 | 59,6 (A100-SXM4) | 1,33 | 134 MB |
| medium | 40 | 0,763 | 0,617 | 0,797 | 0,733 | 46,8 (A100-PCIE) | 1,69 | 142 MB |
| large | 35 | 0,767 | 0,623 | 0,791 | 0,745 | 28,2 (A100-PCIE) | 1,32 | 143 MB |
| xlarge | 30 | 0,767 | 0,622 | 0,769 | 0,764 | 43,9 (A100-PCIE) | 0,72 | 152 MB |

ONNX do nano (o que o serviço roda, sem PyTorch): IoU médio contra o modelo original 0,991 nas mesmas imagens, 2 abaixo de 0,95 (mínimo 0,554), 1,97 imagens/s em CPU com 4 threads, 123 MB.
<!-- /medidas -->

Leitura: os cinco tamanhos empatam dentro do ruído de 112 imagens. O teto desta base está na marcação, não no
modelo, e por isso o serviço roda o **nano**, o mais rápido em CPU. A velocidade em GPU não serve para comparar os
tamanhos entre si, porque cada um rodou numa máquina diferente da Vast. Para melhorar de verdade, o caminho é mais
dado marcado (fotos reais de clientes, com licença), e não um modelo maior.

## Limites

- Não substitui laudo nem ART: é a régua do engenheiro.
- Junta de dilatação, fio, sombra e mancha podem passar por trinca: a base de teste não tem um conjunto de "parece
  e não é"; montar esse conjunto é a próxima melhora medida.
- A base tem fotos de 416 px, quase todas de perto. Foto de CFTV de longe é outro domínio: medir com fotos reais
  do primeiro cliente antes de prometer número.
