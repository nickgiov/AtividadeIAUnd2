"""
Jogo da Velha 4x4 com IA usando Alpha-Beta Pruning.

Métricas exibidas a cada jogada da IA:
  - Nós avaliados: quantos estados o algoritmo visitou
  - Tempo de execução: quanto tempo a IA levou para decidir
  - Melhor jogada encontrada: posição (linha, coluna) escolhida pela IA

Interface gráfica em Tkinter (biblioteca padrão do Python, sem dependências externas).
"""

import tkinter as tk
from tkinter import messagebox
import math
import time

# ============================================================
# CONFIGURAÇÕES DO JOGO
# ============================================================
TAMANHO = 4       # Tabuleiro 4x4
PARA_VENCER = 4     # Precisa alinhar 4 em linha/coluna/diagonal
VAZIO = '.'
PROFUNDIDADE_IA = 4  # Profundidade da busca alpha-beta

# Cores da interface
COR_FUNDO = "#2c3e50"
COR_TABULEIRO = "#34495e"
COR_X = "#e74c3c"
COR_O = "#3498db"
COR_TEXTO = "#ecf0f1"
COR_BOTAO = "#1abc9c"
COR_BOTAO_HOVER = "#16a085"


# ============================================================
# LÓGICA DO JOGO
# ============================================================
def criar_tabuleiro():
    return [[VAZIO] * TAMANHO for _ in range(TAMANHO)]


def jogadas_legais(tab):
    return [(i, j) for i in range(TAMANHO)
            for j in range(TAMANHO) if tab[i][j] == VAZIO]


def coletar_janelas(tab):
    """Retorna todas as janelas de PARA_VENCER coordenadas (linhas, colunas e diagonais)."""
    janelas = []
    n = TAMANHO
    k = PARA_VENCER
    for i in range(n):
        for j in range(n - k + 1):
            janelas.append([(i, j + d) for d in range(k)])
    for j in range(n):
        for i in range(n - k + 1):
            janelas.append([(i + d, j) for d in range(k)])
    for i in range(n - k + 1):
        for j in range(n - k + 1):
            janelas.append([(i + d, j + d) for d in range(k)])
    for i in range(n - k + 1):
        for j in range(k - 1, n):
            janelas.append([(i + d, j - d) for d in range(k)])
    return janelas


def vencedor(tab):
    """Retorna 'X', 'O' ou None."""
    for janela in coletar_janelas(tab):
        celulas = [tab[i][j] for (i, j) in janela]
        if celulas[0] != VAZIO and all(c == celulas[0] for c in celulas):
            return celulas[0]
    return None


def linha_vencedora(tab):
    """Retorna lista de coordenadas (i,j) da janela vencedora, ou None."""
    for janela in coletar_janelas(tab):
        celulas = [tab[i][j] for (i, j) in janela]
        if celulas[0] != VAZIO and all(c == celulas[0] for c in celulas):
            return janela
    return None


def terminal(tab):
    return vencedor(tab) is not None or not jogadas_legais(tab)


def oponente(j):
    return 'O' if j == 'X' else 'X'


# ============================================================
# HEURÍSTICA + ALPHA-BETA
# ============================================================
def avaliar(tab, jogador):
    """
    Heurística: para cada janela de PARA_VENCER células, conta peças do jogador vs oponente.
    Janelas mistas valem 0. Janelas com só um jogador valem n^2 a favor dele.
    """
    op = oponente(jogador)
    pontos = 0
    for janela in coletar_janelas(tab):
        celulas = [tab[i][j] for (i, j) in janela]
        meus = celulas.count(jogador)
        seus = celulas.count(op)
        if meus > 0 and seus == 0:
            pontos += meus ** 2
        elif seus > 0 and meus == 0:
            pontos -= seus ** 2
    return pontos


# Contador global de nós visitados pela última busca da IA
contador_nos = 0


def alphabeta(tab, profundidade, alpha, beta, maximizando, jogador_max):
    """Alpha-beta pruning. Atualiza o contador global de nós."""
    global contador_nos
    contador_nos += 1

    v = vencedor(tab)
    if v == jogador_max:
        return 10000 + profundidade  # vitória rápida vale mais
    if v == oponente(jogador_max):
        return -10000 - profundidade  # derrota adiada é "menos ruim"
    if not jogadas_legais(tab) or profundidade == 0:
        return avaliar(tab, jogador_max)

    jogador_atual = jogador_max if maximizando else oponente(jogador_max)
    jogadas = jogadas_legais(tab)

    # Ordenar por proximidade do centro melhora a poda
    centro = (TAMANHO - 1) / 2
    jogadas.sort(key=lambda p: abs(p[0] - centro) + abs(p[1] - centro))

    if maximizando:
        valor = -math.inf
        for (i, j) in jogadas:
            tab[i][j] = jogador_atual
            valor = max(valor, alphabeta(tab, profundidade - 1,
                                          alpha, beta, False, jogador_max))
            tab[i][j] = VAZIO
            alpha = max(alpha, valor)
            if alpha >= beta:
                break
        return valor
    else:
        valor = math.inf
        for (i, j) in jogadas:
            tab[i][j] = jogador_atual
            valor = min(valor, alphabeta(tab, profundidade - 1,
                                          alpha, beta, True, jogador_max))
            tab[i][j] = VAZIO
            beta = min(beta, valor)
            if alpha >= beta:
                break
        return valor


def melhor_jogada(tab, jogador, profundidade=PROFUNDIDADE_IA):
    """
    Decide a melhor jogada e retorna:
        (jogada, valor, nos_visitados, tempo_decorrido)
    """
    global contador_nos
    contador_nos = 0

    inicio = time.perf_counter()

    melhor_valor = -math.inf
    melhor = None

    jogadas = jogadas_legais(tab)
    centro = (TAMANHO - 1) / 2
    jogadas.sort(key=lambda p: abs(p[0] - centro) + abs(p[1] - centro))

    for (i, j) in jogadas:
        tab[i][j] = jogador
        valor = alphabeta(tab, profundidade - 1,
                          -math.inf, math.inf, False, jogador)
        tab[i][j] = VAZIO
        if valor > melhor_valor:
            melhor_valor = valor
            melhor = (i, j)

    tempo = time.perf_counter() - inicio
    return melhor, melhor_valor, contador_nos, tempo


# ============================================================
# INTERFACE GRÁFICA
# ============================================================
class JogoDaVelhaApp:
    def __init__(self, raiz):
        self.raiz = raiz
        self.raiz.title("Jogo da Velha 4x4 — Alpha-Beta Pruning")
        self.raiz.configure(bg=COR_FUNDO)
        self.raiz.resizable(True, True)

        self.tabuleiro = criar_tabuleiro()
        self.humano = 'X'
        self.ia = 'O'
        self.vez = self.humano
        self.jogo_ativo = True
        self.botoes = [[None] * TAMANHO for _ in range(TAMANHO)]

        self._construir_interface()
        self._atualizar_status("Sua vez (X). Clique em uma casa.")

    def _construir_interface(self):
        # Título
        titulo = tk.Label(
            self.raiz,
            text="Jogo da Velha 4x4",
            font=("Helvetica", 22, "bold"),
            bg=COR_FUNDO, fg=COR_TEXTO,
        )
        titulo.pack(pady=(15, 5))

        subtitulo = tk.Label(
            self.raiz,
            text=f"Você (X) vs IA (O) — Alpha-Beta, profundidade {PROFUNDIDADE_IA}",
            font=("Helvetica", 11),
            bg=COR_FUNDO, fg=COR_TEXTO,
        )
        subtitulo.pack(pady=(0, 10))

        # Tabuleiro
        frame_tab = tk.Frame(self.raiz, bg=COR_TABULEIRO, padx=8, pady=8)
        frame_tab.pack(padx=15)

        for i in range(TAMANHO):
            for j in range(TAMANHO):
                btn = tk.Button(
                    frame_tab,
                    text="",
                    font=("Helvetica", 28, "bold"),
                    width=3, height=1,
                    bg=COR_TABULEIRO, fg=COR_TEXTO,
                    activebackground="#4a6278",
                    relief="flat",
                    bd=0,
                    command=lambda i=i, j=j: self._clique_humano(i, j),
                )
                btn.grid(row=i, column=j, padx=3, pady=3)
                self.botoes[i][j] = btn

        # Status
        self.label_status = tk.Label(
            self.raiz,
            text="",
            font=("Helvetica", 12, "bold"),
            bg=COR_FUNDO, fg=COR_TEXTO,
        )
        self.label_status.pack(pady=(15, 5))

        # Painel de métricas
        frame_metricas = tk.LabelFrame(
            self.raiz,
            text=" Métricas da última jogada da IA ",
            font=("Helvetica", 10, "bold"),
            bg=COR_FUNDO, fg=COR_TEXTO,
            labelanchor="n",
            padx=15, pady=10,
        )
        frame_metricas.pack(padx=15, pady=10, fill="x")

        self.label_nos = tk.Label(
            frame_metricas,
            text="Nós avaliados: —",
            font=("Courier", 11),
            bg=COR_FUNDO, fg=COR_TEXTO, anchor="w",
        )
        self.label_nos.pack(fill="x")

        self.label_tempo = tk.Label(
            frame_metricas,
            text="Tempo de execução: —",
            font=("Courier", 11),
            bg=COR_FUNDO, fg=COR_TEXTO, anchor="w",
        )
        self.label_tempo.pack(fill="x")

        self.label_jogada = tk.Label(
            frame_metricas,
            text="Melhor jogada encontrada: —",
            font=("Courier", 11),
            bg=COR_FUNDO, fg=COR_TEXTO, anchor="w",
        )
        self.label_jogada.pack(fill="x")

        # Botão de reiniciar
        btn_reset = tk.Button(
            self.raiz,
            text="Reiniciar Partida",
            font=("Helvetica", 11, "bold"),
            bg=COR_BOTAO, fg=COR_TEXTO,
            activebackground=COR_BOTAO_HOVER,
            relief="flat", bd=0,
            padx=20, pady=8,
            command=self._reiniciar,
        )
        btn_reset.pack(pady=(0, 15))

    def _atualizar_status(self, texto):
        self.label_status.config(text=texto)

    def _atualizar_metricas(self, jogada, nos, tempo):
        self.label_nos.config(text=f"Nós avaliados:           {nos:,}".replace(",", "."))
        self.label_tempo.config(text=f"Tempo de execução:       {tempo*1000:.2f} ms")
        self.label_jogada.config(text=f"Melhor jogada encontrada: linha {jogada[0]}, coluna {jogada[1]}")

    def _pintar_celula(self, i, j, jogador):
        cor = COR_X if jogador == 'X' else COR_O
        self.botoes[i][j].config(text=jogador, fg=cor, disabledforeground=cor)
        self.botoes[i][j].config(state="disabled")

    def _destacar_vitoria(self, celulas):
        for (i, j) in celulas:
            self.botoes[i][j].config(bg="#27ae60")

    def _desabilitar_tudo(self):
        for i in range(TAMANHO):
            for j in range(TAMANHO):
                self.botoes[i][j].config(state="disabled")

    def _verificar_fim(self):
        v = vencedor(self.tabuleiro)
        if v is not None:
            self.jogo_ativo = False
            celulas = linha_vencedora(self.tabuleiro)
            if celulas:
                self._destacar_vitoria(celulas)
            self._desabilitar_tudo()
            if v == self.humano:
                self._atualizar_status("Você venceu! 🎉")
                messagebox.showinfo("Fim de jogo", "Você venceu!")
            else:
                self._atualizar_status("A IA venceu.")
                messagebox.showinfo("Fim de jogo", "A IA venceu.")
            return True
        if not jogadas_legais(self.tabuleiro):
            self.jogo_ativo = False
            self._desabilitar_tudo()
            self._atualizar_status("Empate.")
            messagebox.showinfo("Fim de jogo", "Empate.")
            return True
        return False

    def _clique_humano(self, i, j):
        if not self.jogo_ativo or self.vez != self.humano:
            return
        if self.tabuleiro[i][j] != VAZIO:
            return

        self.tabuleiro[i][j] = self.humano
        self._pintar_celula(i, j, self.humano)

        if self._verificar_fim():
            return

        self.vez = self.ia
        self._atualizar_status("IA pensando...")
        # Pequeno delay para a UI atualizar antes da IA bloquear o thread
        self.raiz.after(50, self._jogar_ia)

    def _jogar_ia(self):
        jogada, valor, nos, tempo = melhor_jogada(self.tabuleiro, self.ia)

        if jogada is None:
            self._verificar_fim()
            return

        i, j = jogada
        self.tabuleiro[i][j] = self.ia
        self._pintar_celula(i, j, self.ia)
        self._atualizar_metricas(jogada, nos, tempo)

        print(f"[IA] Jogada: ({i},{j}) | Valor: {valor} | "
              f"Nós: {nos} | Tempo: {tempo*1000:.2f} ms")

        if self._verificar_fim():
            return

        self.vez = self.humano
        self._atualizar_status("Sua vez (X).")

    def _reiniciar(self):
        self.tabuleiro = criar_tabuleiro()
        self.vez = self.humano
        self.jogo_ativo = True
        for i in range(TAMANHO):
            for j in range(TAMANHO):
                self.botoes[i][j].config(
                    text="", state="normal",
                    bg=COR_TABULEIRO, fg=COR_TEXTO,
                )
        self.label_nos.config(text="Nós avaliados: —")
        self.label_tempo.config(text="Tempo de execução: —")
        self.label_jogada.config(text="Melhor jogada encontrada: —")
        self._atualizar_status("Sua vez (X). Clique em uma casa.")


# ============================================================
# MAIN
# ============================================================
if __name__ == "__main__":
    raiz = tk.Tk()
    app = JogoDaVelhaApp(raiz)
    raiz.mainloop()