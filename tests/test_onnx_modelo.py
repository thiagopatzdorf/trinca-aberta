import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from trinca.onnx_modelo import preparar, redimensionar, uniao_das_mascaras  # noqa: E402


def test_redimensionar_ampliando_reproduz_o_bilinear_de_meio_pixel_do_pytorch():
    # F.interpolate([[0, 10]], size=4, mode="bilinear", align_corners=False) = [0, 2.5, 7.5, 10]
    a = np.array([[[0.0, 10.0]]], dtype=np.float32)
    assert np.allclose(redimensionar(a, 1, 4)[0, 0], [0.0, 2.5, 7.5, 10.0])


def test_redimensionar_reduzindo_nao_suaviza_como_o_pil():
    # sem antialias, reduzir 4 -> 2 pega a média dos dois do meio de cada metade: [0,0,10,10] -> [0,10]
    a = np.array([[[0.0, 0.0, 10.0, 10.0]]], dtype=np.float32)
    assert np.allclose(redimensionar(a, 1, 2)[0, 0], [0.0, 10.0])


def test_preparar_normaliza_pelo_imagenet_no_formato_nchw():
    from PIL import Image

    x = preparar(Image.new("RGB", (10, 6), (124, 116, 104)), 8, 8)
    assert x.shape == (1, 3, 8, 8) and x.dtype == np.float32
    assert np.allclose(x[0, :, 0, 0], [(124 / 255 - 0.485) / 0.229, (116 / 255 - 0.456) / 0.224, (104 / 255 - 0.406) / 0.225], atol=1e-5)


def test_so_entra_na_uniao_a_consulta_acima_do_limiar():
    logits = np.array([[3.0], [-3.0]], dtype=np.float32)  # notas ~0,95 e ~0,05
    mascaras = np.full((2, 4, 4), -1.0, dtype=np.float32)
    mascaras[0, 0, 0] = 5.0
    mascaras[1, 3, 3] = 5.0
    uniao, notas = uniao_das_mascaras(logits, mascaras, 4, 4, 0.5)
    assert uniao[0, 0] and not uniao[3, 3]
    assert len(notas) == 1 and notas[0] > 0.9
