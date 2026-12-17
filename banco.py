"""Armazém da Trinca Aberta: chaves, câmeras e a série de leituras de cada câmera (SQLite em DATA_DIR).

A foto não fica inteira: guarda-se uma miniatura de até 640 px e a máscara, o bastante para o painel e para o
engenheiro conferir, e pouco o bastante para não virar acervo de imagem de CFTV (LGPD).
"""

from __future__ import annotations

import hashlib
import json
import secrets
import sqlite3
import threading
import time
from pathlib import Path


class Erro(Exception):
    def __init__(self, status: int, codigo: str, mensagem: str):
        super().__init__(mensagem)
        self.status, self.codigo, self.mensagem = status, codigo, mensagem


ESQUEMA = """
create table if not exists chaves (nome text primary key, hash text unique not null, escopo text not null, criada real not null, revogada real,
    conta text not null);
create table if not exists cameras (id integer primary key, dono text not null, nome text not null, mm_por_px real,
    webhook text, criada real not null);
create table if not exists leituras (id integer primary key, camera integer not null references cameras(id), quando real not null,
    area_px integer, comprimento_px real, largura_media_px real, comprimento_mm real, largura_media_mm real, classe text,
    alerta integer not null default 0, motivos text, miniatura text, mascara text);
create index if not exists leituras_camera on leituras(camera, quando);
"""


def _hash(chave: str) -> str:
    return hashlib.sha256(chave.encode()).hexdigest()


class Banco:
    def __init__(self, pasta: Path):
        self.pasta = Path(pasta)
        self.pasta.mkdir(parents=True, exist_ok=True)
        (self.pasta / "imagens").mkdir(exist_ok=True)
        self._trava = threading.Lock()
        self.db = sqlite3.connect(self.pasta / "trinca.db", check_same_thread=False)
        self.db.row_factory = sqlite3.Row
        self.db.executescript(ESQUEMA)

    def _q(self, sql: str, args: tuple = ()) -> list[sqlite3.Row]:
        with self._trava:
            linhas = self.db.execute(sql, args).fetchall()  # ler antes do commit: `returning` com cursor aberto trava o commit
            self.db.commit()
            return linhas

    # ------------------------------------------------------------ chaves
    def chave_criar(self, nome: str, escopo: str, conta: str | None = None) -> str:
        """A conta é dona das câmeras; várias chaves (uma de leitura para o painel, uma de escrita para a câmera) por conta."""
        if escopo not in ("leitura", "escrita"):
            raise Erro(422, "escopo", "escopo é leitura ou escrita")
        chave = "tra_" + secrets.token_urlsafe(32)
        self._q("insert into chaves (nome, hash, escopo, criada, conta) values (?,?,?,?,?)", (nome, _hash(chave), escopo, time.time(), conta or nome))
        return chave

    def chave_registrar_hash(self, nome: str, hash_: str, escopo: str, conta: str) -> None:
        """Chave criada fora (na máquina do cliente): aqui só entra o sha256. Repetir é no-op (a máquina reinicia)."""
        if escopo not in ("leitura", "escrita") or len(hash_) != 64 or any(c not in "0123456789abcdef" for c in hash_):
            raise Erro(422, "chave_hash", "hash é sha256 em hexadecimal minúsculo")
        self._q("insert or ignore into chaves (nome, hash, escopo, criada, conta) values (?,?,?,?,?)",
                (nome, hash_, escopo, time.time(), conta))

    def chave_revogar(self, nome: str) -> None:
        self._q("update chaves set revogada=? where nome=?", (time.time(), nome))

    def quem(self, chave: str | None) -> dict | None:
        if not chave:
            return None
        r = self._q("select conta, escopo from chaves where hash=? and revogada is null", (_hash(chave),))
        return {"nome": r[0]["conta"], "escopo": r[0]["escopo"]} if r else None

    # ------------------------------------------------------------ câmeras
    def camera_criar(self, dono: str, nome: str, mm_por_px: float | None, webhook: str | None) -> dict:
        if not nome or len(nome) > 120:
            raise Erro(422, "nome", "nome da câmera de 1 a 120 caracteres")
        if mm_por_px is not None and not (0 < float(mm_por_px) < 100):
            raise Erro(422, "escala", "mm_por_px deve ficar entre 0 e 100")
        if webhook and not webhook.startswith("https://"):
            raise Erro(422, "webhook", "webhook só https://")
        r = self._q("insert into cameras (dono, nome, mm_por_px, webhook, criada) values (?,?,?,?,?) returning id",
                    (dono, nome, mm_por_px, webhook, time.time()))
        return self.camera(dono, r[0]["id"])

    def camera(self, dono: str, cid) -> dict:
        try:
            cid = int(cid)
        except (TypeError, ValueError):
            raise Erro(422, "id", "id da câmera é um número") from None
        r = self._q("select id, nome, mm_por_px, webhook, criada from cameras where id=? and dono=?", (cid, dono))
        if not r:
            raise Erro(404, "camera", "câmera não existe nesta conta")  # mesma resposta para a de outra conta
        return dict(r[0])

    def cameras(self, dono: str) -> list[dict]:
        out = []
        for c in self._q("select id, nome, mm_por_px, criada from cameras where dono=? order by id", (dono,)):
            u = self.ultima(c["id"])
            out.append({**dict(c), "ultima": u})
        return out

    # ------------------------------------------------------------ leituras
    def ultima(self, cid: int) -> dict | None:
        r = self._q("select * from leituras where camera=? order by quando desc, id desc limit 1", (cid,))
        return self._leitura(r[0]) if r else None

    def gravar(self, cid: int, medida: dict, comparacao: dict | None, miniatura: bytes, mascara: bytes) -> dict:
        base = f"{cid}-{int(time.time() * 1000)}-{secrets.token_hex(3)}"
        (self.pasta / "imagens" / f"{base}.jpg").write_bytes(miniatura)
        (self.pasta / "imagens" / f"{base}.png").write_bytes(mascara)
        c = comparacao or {"alerta": False, "motivos": []}
        r = self._q(
            "insert into leituras (camera, quando, area_px, comprimento_px, largura_media_px, comprimento_mm, largura_media_mm, classe,"
            " alerta, motivos, miniatura, mascara) values (?,?,?,?,?,?,?,?,?,?,?,?) returning *",
            (cid, time.time(), medida["area_px"], medida["comprimento_px"], medida["largura_media_px"], medida.get("comprimento_mm"),
             medida.get("largura_media_mm"), medida.get("classe"), int(c["alerta"]), json.dumps(c["motivos"], ensure_ascii=False),
             f"{base}.jpg", f"{base}.png"))
        return self._leitura(r[0])

    def serie(self, cid: int, limite: int = 200) -> list[dict]:
        r = self._q("select * from leituras where camera=? order by quando desc, id desc limit ?", (cid, max(1, min(int(limite), 2000))))
        return [self._leitura(x) for x in reversed(r)]

    def imagem(self, nome: str) -> bytes:
        if "/" in nome or ".." in nome:
            raise Erro(404, "imagem", "não existe")
        p = self.pasta / "imagens" / nome
        if not p.is_file():
            raise Erro(404, "imagem", "não existe")
        return p.read_bytes()

    def dono_da_imagem(self, nome: str) -> str | None:
        r = self._q("select c.dono from leituras l join cameras c on c.id=l.camera where l.miniatura=? or l.mascara=?", (nome, nome))
        return r[0]["dono"] if r else None

    @staticmethod
    def _leitura(r: sqlite3.Row) -> dict:
        d = dict(r)
        d["motivos"] = json.loads(d["motivos"] or "[]")
        d["alerta"] = bool(d["alerta"])
        return d
